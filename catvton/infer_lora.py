#!/usr/bin/env python3
"""CatVTON inference with fine-tuned weights from train_spike.py, otherwise identical to CatVTON's inference.py.

This does not copy CatVTON's inference loop. It imports CatVTON's own inference.py, wraps the pipeline
constructor so the fine-tuned weights are loaded right after the model is built, and then calls inference.py's
main() unchanged. Data loading, seed handling (one generator seeded once per run), batching, case order and
saving are therefore exactly those of the baseline runs. Without --lora nothing is changed at all, which is the
check that this script reproduces run_catvton_folders.sbatch outputs pixel for pixel.

Our options (everything else is passed to CatVTON's inference.py as is):
    --lora PATH       weights saved by train_spike.py (<mode>_spike.pt, with its .json next to it)
    --lora-alpha A    LoRA alpha, only if the .json is missing (default: from the .json, else the rank)
    --catvton DIR     CatVTON code folder to import inference.py from (default: catvton/upstream). Use the same
                      folder as the baseline runs, e.g. /courses/CS6180.202710/shared/final_proj/group3/catvton/CatVTON

Example (same settings as run_catvton_folders.sbatch):
    python catvton/infer_lora.py --lora <out>/lora_spike.pt --catvton $SHARED/CatVTON \
        --dataset_name vitonhd --data_root_path <input folder> --output_dir <output folder> \
        --base_model_path booksforcharlie/stable-diffusion-inpainting \
        --mixed_precision fp16 --batch_size 4 --dataloader_num_workers 4 --seed 555
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def split_args(argv):
    """Separate our options from the ones meant for CatVTON's inference.py."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--lora", type=Path)
    p.add_argument("--lora-alpha", type=float)
    p.add_argument("--catvton", type=Path, default=HERE / "upstream")
    ours, rest = p.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        print(__doc__)
    return ours, rest


def install_weight_loader(inference, lora_path, lora_alpha):
    """Make inference.CatVTONPipeline load the fine-tuned weights right after building the model."""
    from lora import load_weights

    original = inference.CatVTONPipeline

    def build(*args, **kwargs):
        pipe = original(*args, **kwargs)
        param = next(pipe.unet.parameters())
        device, dtype = param.device, param.dtype
        desc = load_weights(pipe.unet, lora_path, lora_alpha)
        # load_weights builds the adapters in float32 (as in training); put the UNet back in the run's dtype
        pipe.unet.to(device=device, dtype=dtype)
        print(f"Loaded fine-tuned weights: {desc}", flush=True)
        return pipe

    inference.CatVTONPipeline = build


def main():
    ours, rest = split_args(sys.argv[1:])
    catvton = ours.catvton.resolve()
    if not (catvton / "inference.py").is_file():
        raise SystemExit(f"No inference.py in {catvton}; pass --catvton <CatVTON code folder>")
    sys.path.insert(0, str(catvton))       # CatVTON's model/ and utils.py, as when running inference.py there
    sys.path.insert(1, str(HERE))          # lora.py
    import inference                       # CatVTON's inference.py

    if ours.lora:
        if not ours.lora.is_file():
            raise SystemExit(f"--lora file not found: {ours.lora}")
        install_weight_loader(inference, ours.lora, ours.lora_alpha)
    else:
        print("No --lora given: running CatVTON's inference.py unchanged", flush=True)
    sys.argv = [str(catvton / "inference.py")] + rest
    inference.main()


if __name__ == "__main__":
    main()
