# CatVTON (copy for this project)

CatVTON is the virtual try-on diffusion model from *CatVTON: Concatenation Is All You Need for Virtual Try-On with Diffusion Models* (Zheng Chong et al., ICLR 2025).

## Why the code is copied here

The authors removed the code from GitHub on 2026-11-12. Their repository, now named `Zheng-Chong/CatVTON-Page`, keeps only the project-page README.

`upstream/` is a snapshot of [ThanhPham1987/CatVTON](https://github.com/ThanhPham1987/CatVTON) at commit `5bad478` (2024-08-09). That fork was made from the original repository on 2024-08-10. It holds the original history up to that date, and the fork's owner never changed anything. The snapshot here is unmodified, except that compiled `__pycache__` files are left out.

The original repository kept changing until 2025-12-16. It added a FLUX-based version, a mask-free version and fixes to the web demo. The code that `inference.py` and `eval.py` run is the same in both versions, apart from the default base model in `inference.py`. The commands below set the base model explicitly.

## License

The code and weights are licensed CC BY-NC-SA 4.0 (see `upstream/LICENSE`). That means attribution is required, use must be non-commercial, and derivatives must use the same license.

## Model weights (not stored in this repo)

They are downloaded from Hugging Face on first use:

- `zhengchong/CatVTON`. For VITON-HD the code loads `vitonhd-16k-512/attention`.
- `booksforcharlie/stable-diffusion-inpainting` is the base model. The default `runwayml/stable-diffusion-inpainting` was taken down by runwayml and now redirects to `stable-diffusion-v1-5/stable-diffusion-inpainting`.
- `stabilityai/sd-vae-ft-mse` is the VAE.

## Running on Explorer

### Shared copy (no install)

wen.sit keeps a ready-to-use copy in `/home/wen.sit/catvton_shared`. From an OnDemand shell (Clusters → `>_` Shell Access):

    sbatch /home/wen.sit/catvton_shared/run_catvton.sbatch          # first 20 VITON-HD test pairs
    sbatch --time=HH:MM:SS /home/wen.sit/catvton_shared/run_catvton.sbatch N   # first N pairs

- Results go to `~/catvton_out/vitonhd_<N>/vitonhd-512/paired`.
- The log goes to `~/catvton-<job id>.log`. Its last line starts with `DONE`.
- The job uses the `courses-gpu` partition and the `cs6180.202710` account. If you are not in CS6180, add `--account=<your account>` right after `sbatch`.

The script is also in `explorer/run_catvton.sbatch`.

### Own install

The pinned packages (torch 2.1.2, diffusers 0.29.2, xformers 0.0.23.post1) need Python 3.9–3.11, so use Explorer's system Python 3.9. Install on a compute node, because the login nodes stop installs:

    srun -p short -c 2 --mem=8G --time=01:00:00 --pty bash
    /usr/bin/python3 -m venv ~/catvton-env && source ~/catvton-env/bin/activate
    export PYTHONNOUSERSITE=1
    pip install --upgrade pip && pip install --no-cache-dir -r catvton/upstream/requirements.txt

Then get a GPU node:

    srun -p courses-gpu --gres=gpu:v100-sxm2:1 -c 4 --mem=32G --time=02:00:00 --account=cs6180.202710 --pty bash

From `catvton/upstream`, with the environment active, run:

    python inference.py --dataset vitonhd --data_root_path <root> --output_dir <out> \
      --base_model_path booksforcharlie/stable-diffusion-inpainting \
      --mixed_precision fp16 --batch_size 4 --dataloader_num_workers 4 --eval_pair

Notes:

- `<root>` must contain `test_pairs_unpaired.txt`, plus `test/image/`, `test/cloth/` and `test/agnostic-mask/<name>_mask.png`, in the VITON-HD layout.
- V100 GPUs need `--mixed_precision fp16`. The default, `bf16`, needs newer GPUs.
- `--eval_pair` dresses each person in the garment with the same file name (the paired setting). Leave it out to use the garment listed in `test_pairs_unpaired.txt` (the unpaired setting).
- With the `vitonhd-16k-512` weights, outputs are 384×512 (width×height). They are saved to `<out>/vitonhd-512/paired`, or to `<out>/vitonhd-512/unpaired` without `--eval_pair`.
- Point `HF_HOME` at a folder with a few GB free for the weights. Explorer purges `/scratch` every month.
- `eval.py` also imports `clean-fid`, `torchmetrics` and `prettytable`, which `requirements.txt` doesn't list. They haven't been tested with this environment yet.
