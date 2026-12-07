#!/usr/bin/env python3
"""Training spike for CatVTON: can we adapt the model on this hardware, and does it stay sane?

CatVTON's authors never released training code, so this rebuilds the training step from the paper and
from the inference code in catvton/upstream. It is a feasibility test, not the final training recipe.
It reports the trainable parameter count, time per step, peak GPU memory and the loss, and it runs the
real CatVTON inference on a few cases before and after training to check that the model still behaves.

What one training step does (our reconstruction; the exact loss region and weighting are assumptions):
  1. Encode the person image, the person image with the mask region blanked out, and the garment image
     with CatVTON's VAE.
  2. Stack person and garment latents along the height axis (concat_dim = -2, as in model/pipeline.py).
  3. Add noise at a random timestep to the stacked clean latents.
  4. The UNet input is [noisy latents, mask (zeros over the garment half), masked-person + garment
     latents], 9 channels, with cross-attention skipped (encoder_hidden_states=None).
  5. Loss: mean squared error between predicted and added noise. With probability --cfg-dropout the
     garment condition is zeroed, matching the unconditional branch used for guidance at inference.
Not implemented: DREAM (used in the paper's training).

Modes:
  lora       small low-rank adapters on the self-attention projections (attn1), our own LoRA, no peft needed.
             Starts identical to the released checkpoint (the up-projection is zero-initialised).
  self_attn  fine-tune all self-attention (attn1) weights, the paper's recipe (about 49.6M parameters).

Run it from the repo root in an environment that can run CatVTON (see catvton/README.md), on a GPU node:
    python catvton/train_spike.py --data-root /scratch/li.b2/viton_hd --steps 50 --out-dir ~/group3/spike

A quick smoke test (about two minutes plus model loading):
    python catvton/train_spike.py --data-root <ROOT> --steps 2 --sanity-n 1 --sanity-steps 5
"""
import argparse
import csv
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "upstream"))   # CatVTON's own modules (model/, utils.py)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

from lora import add_lora, save_weights   # catvton/lora.py, shared with infer_lora.py
from model.pipeline import CatVTONPipeline
from utils import (compute_vae_encodings, prepare_image, prepare_mask_image,
                   resize_and_crop, resize_and_padding)


# ---------------------------------------------------------------- data
def exclusion_set(csv_paths):
    """File stems (e.g. 12967_00) of every person and target garment in the given split CSVs.

    A training pair is a person with their own garment, so excluding a stem drops both that person and that
    garment. Used to keep the dev cases (people and target garments from the train split) out of training.
    """
    stems = set()
    for path in csv_paths or ():
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                for key in ("person_id", "target_id"):
                    sid = r.get(key, "")
                    if sid:
                        stems.add(sid.split("_", 1)[1] if sid.startswith(("train_", "test_")) else sid)
    return stems


class PairedSet(Dataset):
    """VITON-HD training pairs: each person with the garment they wear, and the dataset's agnostic mask.

    Training always uses the person's own garment (cloth/<person file>). The pair file's second column is
    an unpaired target; it is used only for the before/after sanity samples (raw()), which test transfer.
    Training on the unpaired target would ask the model to rebuild the person's original garment while
    showing it a different one, which teaches it to ignore the garment (seen in the first 50-step run).
    """

    def __init__(self, root, split, pairs_file, mask_dir, split_csv, max_pairs, height, width, exclude_csvs=()):
        root = Path(root)
        pairs = [ln.split() for ln in Path(pairs_file or root / f"{split}_pairs.txt").read_text().splitlines()
                 if ln.strip()]
        if split_csv:
            with open(split_csv, newline="", encoding="utf-8-sig") as f:
                keep = {Path(r["person_image"]).name for r in csv.DictReader(f)}
            pairs = [p for p in pairs if p[0] in keep]
        excluded = exclusion_set(exclude_csvs)
        if excluded:
            before = len(pairs)
            pairs = [p for p in pairs if Path(p[0]).stem not in excluded]
            print(f"Excluded {before - len(pairs)} training people listed in {', '.join(map(str, exclude_csvs))}")
        items, skipped = [], 0
        for person, cloth in pairs:
            stem = Path(person).stem
            mask = (Path(mask_dir) if mask_dir else root / split / "agnostic-mask") / f"{stem}_mask.png"
            paths = (root / split / "image" / person, root / split / "cloth" / person, mask,
                     root / split / "cloth" / cloth)
            if all(p.is_file() for p in paths):
                items.append(paths)
            else:
                skipped += 1
        if max_pairs:
            items = items[:max_pairs]
        if not items:
            raise SystemExit("No training pairs found. Check --data-root, --split and the pair file.")
        print(f"{len(items)} training pairs ({skipped} skipped for missing files)")
        self.items, self.size = items, (width, height)

    def __len__(self):
        return len(self.items)

    def raw(self, i, unpaired=True):
        """Person, garment, mask as PIL images. unpaired=True gives the pair file's target (for sanity samples)."""
        person, own, mask, target = self.items[i]
        cloth = target if unpaired else own
        return Image.open(person).convert("RGB"), Image.open(cloth).convert("RGB"), Image.open(mask).convert("L")

    def __getitem__(self, i):
        person, cloth, mask = self.raw(i, unpaired=False)
        person = resize_and_crop(person, self.size)
        mask = resize_and_crop(mask, self.size)
        cloth = resize_and_padding(cloth, self.size)
        return {"person": prepare_image(person)[0], "garment": prepare_image(cloth)[0],
                "mask": prepare_mask_image(mask)[0]}


# ---------------------------------------------------------------- one training step
def training_loss(pipe, batch, a):
    vae, unet, sched = pipe.vae, pipe.unet, pipe.noise_scheduler
    dev = "cuda"
    person, garment, mask = (batch[k].to(dev, dtype=torch.float32) for k in ("person", "garment", "mask"))
    b = person.shape[0]
    with torch.no_grad():
        person_lat = compute_vae_encodings(person, vae)
        masked_lat = compute_vae_encodings(person * (mask < 0.5), vae)
        garment_lat = compute_vae_encodings(garment, vae)
        mask_lat = F.interpolate(mask, size=person_lat.shape[-2:], mode="nearest")
    drop = (torch.rand(b, device=dev) < a.cfg_dropout).view(b, 1, 1, 1)
    cond_lat = torch.where(drop, torch.zeros_like(garment_lat), garment_lat)
    x0 = torch.cat([person_lat, garment_lat], dim=-2)
    masked_cat = torch.cat([masked_lat, cond_lat], dim=-2)
    mask_cat = torch.cat([mask_lat, torch.zeros_like(mask_lat)], dim=-2)
    noise = torch.randn_like(x0)
    t = torch.randint(0, sched.config.num_train_timesteps, (b,), device=dev).long()
    noisy = sched.add_noise(x0, noise, t)
    inp = torch.cat([noisy, mask_cat, masked_cat], dim=1)
    assert inp.shape[1] == 9, f"expected 9 input channels, got {inp.shape[1]}"
    with torch.autocast("cuda", dtype=torch.float16):
        pred = unet(inp, t, encoder_hidden_states=None, return_dict=False)[0]
    if a.loss_region == "person":
        half = pred.shape[-2] // 2
        pred, noise = pred[..., :half, :], noise[..., :half, :]
    return F.mse_loss(pred.float(), noise.float())


# ---------------------------------------------------------------- sanity sampling
@torch.no_grad()
def sample(pipe, cases, a):
    pipe.unet.eval()
    out = []
    for i, (person, garment, mask) in enumerate(cases):
        gen = torch.Generator(device="cuda").manual_seed(a.seed + i)
        with torch.autocast("cuda", dtype=torch.float16):
            res = pipe(image=person, condition_image=garment, mask=mask, num_inference_steps=a.sanity_steps,
                       guidance_scale=2.5, height=a.height, width=a.width, generator=gen)
        out.append(res[0])
    return out


def contact_sheet(cases, before, after, size, path):
    w, h = size
    sheet = Image.new("RGB", (3 * w, len(cases) * (h + 16)), "white")
    for i, ((person, _, _), b, af) in enumerate(zip(cases, before, after)):
        y = i * (h + 16)
        for j, (img, label) in enumerate([(person.resize((w, h)), "input"), (b, "before training"),
                                          (af, "after training")]):
            sheet.paste(img.convert("RGB").resize((w, h)), (j * w, y + 16))
            ImageDraw.Draw(sheet).text((j * w + 4, y + 2), label, fill=(0, 0, 0))
    sheet.save(path)


# ---------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--pairs-file", type=Path, help="default: <data-root>/<split>_pairs.txt")
    p.add_argument("--split-csv", type=Path, help="train only on the people listed in this split CSV")
    p.add_argument("--mask-dir", type=Path, help="folder of <person file stem>_mask.png (e.g. 00000_00_mask.png); "
                   "default: the dataset's agnostic masks")
    p.add_argument("--exclude-csv", type=Path, nargs="+", default=[],
                   help="split CSVs whose people and target garments are left out of training, e.g. splits/dev_unpaired.csv")
    p.add_argument("--max-pairs", type=int)
    p.add_argument("--mode", choices=["lora", "self_attn"], default="lora")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, help="LoRA alpha, default = rank")
    p.add_argument("--lr", type=float, help="default 1e-4 for lora, 1e-5 for self_attn")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--cfg-dropout", type=float, default=0.1)
    p.add_argument("--loss-region", choices=["all", "person"], default="all",
                   help="compute the loss over both halves of the stacked latent, or the person half only")
    p.add_argument("--grad-checkpointing", action="store_true", help="save memory at the cost of speed")
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--base-ckpt", default="booksforcharlie/stable-diffusion-inpainting")
    p.add_argument("--attn-ckpt", default="zhengchong/CatVTON")
    p.add_argument("--attn-version", default="vitonhd", choices=["vitonhd", "dresscode", "mix"])
    p.add_argument("--sanity-n", type=int, default=4, help="cases to run before and after training (0 to skip)")
    p.add_argument("--sanity-steps", type=int, default=30, help="inference steps for the sanity samples")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("train_spike_out"))
    return p.parse_args()


def main():
    a = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("This needs a GPU. Run it on a GPU node.")
    torch.manual_seed(a.seed)
    out = a.out_dir.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    pipe = CatVTONPipeline(base_ckpt=a.base_ckpt, attn_ckpt=a.attn_ckpt, attn_ckpt_version=a.attn_version,
                           weight_dtype=torch.float32, device="cuda", skip_safety_check=True)
    pipe.vae.requires_grad_(False)
    pipe.unet.requires_grad_(False)
    ds = PairedSet(a.data_root, a.split, a.pairs_file, a.mask_dir, a.split_csv, a.max_pairs, a.height, a.width,
                   a.exclude_csv)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers)
    fixed = next(iter(loader))

    cases = [ds.raw(i) for i in range(min(a.sanity_n, len(ds)))]
    before = sample(pipe, cases, a) if cases else []

    pipe.unet.train()
    torch.manual_seed(123)
    with torch.no_grad():
        base_loss = training_loss(pipe, fixed, a).item()
    if a.mode == "lora":
        n_blocks = add_lora(pipe.unet, a.rank, a.alpha or a.rank)
        print(f"Added LoRA (rank {a.rank}) to {n_blocks} self-attention blocks")
        torch.manual_seed(123)
        with torch.no_grad():
            lora_loss = training_loss(pipe, fixed, a).item()
        print(f"Loss on a fixed batch: base {base_loss:.5f}, with zero-initialised LoRA {lora_loss:.5f} "
              f"(these should match)")
        params = [p for n, p in pipe.unet.named_parameters() if "lora_" in n]
    else:
        params = []
        for n, p in pipe.unet.named_parameters():
            p.requires_grad = "attn1" in n
            if p.requires_grad:
                params.append(p)
    n_params = sum(p.numel() for p in params)
    if n_params == 0:
        raise SystemExit("No trainable parameters were found.")
    print(f"Trainable parameters: {n_params / 1e6:.2f}M")
    if a.grad_checkpointing:
        pipe.unet.enable_gradient_checkpointing()

    lr = a.lr or (1e-4 if a.mode == "lora" else 1e-5)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=a.weight_decay)
    scaler = torch.cuda.amp.GradScaler()
    torch.cuda.reset_peak_memory_stats()
    it, rows = iter(loader), []
    for step in range(a.steps):
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(a.grad_accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            loss = training_loss(pipe, batch, a) / a.grad_accum
            scaler.scale(loss).backward()
            total += loss.item()
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        dt, mem = time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30
        rows.append({"step": step, "loss": f"{total:.5f}", "grad_norm": f"{gnorm:.3f}",
                     "step_time_s": f"{dt:.2f}", "peak_mem_gb": f"{mem:.1f}"})
        print(f"step {step:4d}  loss {total:.5f}  grad_norm {gnorm:.3f}  {dt:.2f}s  peak {mem:.1f} GB")

    with open(out / "loss_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    save_weights(pipe.unet, a.mode, out / f"{a.mode}_spike.pt",
                 {"rank": a.rank, "alpha": a.alpha or a.rank, "lr": lr, "steps": a.steps,
                  "batch_size": a.batch_size, "grad_accum": a.grad_accum, "seed": a.seed,
                  "mask_dir": str(a.mask_dir or "default agnostic masks"),
                  "exclude_csv": [str(x) for x in a.exclude_csv], "training_pairs": len(ds)})

    diff = None
    if cases:
        after = sample(pipe, cases, a)
        contact_sheet(cases, before, after, (a.width, a.height), out / "sanity.png")
        diff = float(np.mean([np.abs(np.asarray(x, float) - np.asarray(y, float)).mean()
                              for x, y in zip(before, after)]))

    losses = [float(r["loss"]) for r in rows]
    times = [float(r["step_time_s"]) for r in rows[1:]] or [float(rows[0]["step_time_s"])]
    k = max(1, min(5, len(losses) // 2))
    print("\n=== Summary ===")
    print(f"mode {a.mode}, trainable {n_params / 1e6:.2f}M, batch {a.batch_size} x accum {a.grad_accum}, lr {lr}")
    print(f"loss: first {k} steps {np.mean(losses[:k]):.5f}, last {k} steps {np.mean(losses[-k:]):.5f}")
    print(f"time per step {np.mean(times):.2f}s, peak memory {max(float(r['peak_mem_gb']) for r in rows):.1f} GB")
    if diff is not None:
        print(f"sanity samples: mean absolute pixel change after training {diff:.2f} (0 to 255 scale); "
              f"see {out / 'sanity.png'}")
    print(f"files in {out}: loss_curve.csv, {a.mode}_spike.pt, {a.mode}_spike.json" + (", sanity.png" if cases else ""))


if __name__ == "__main__":
    main()
