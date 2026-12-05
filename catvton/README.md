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

Group 3 has a ready-to-use copy in the course folder, `/courses/CS6180.202710/shared/final_proj/group3/catvton`. Course folders are not purged during the term. From an OnDemand shell (Clusters → `>_` Shell Access):

    sbatch /courses/CS6180.202710/shared/final_proj/group3/catvton/run_catvton.sbatch          # first 20 VITON-HD test pairs
    sbatch --time=HH:MM:SS /courses/CS6180.202710/shared/final_proj/group3/catvton/run_catvton.sbatch N   # first N pairs

- The script reads the first N pairs of `test_pairs.txt` from the group's VITON-HD copy, `/courses/CS6180.202710/shared/final_proj/group3/viton_hd`, and runs the paired setting (`--eval_pair`). For the dev input folders (step 6 of the main README), use `run_catvton_folders.sbatch` below.
- Results go to `~/catvton_out/vitonhd_<N>/vitonhd-512/paired` in your own home folder.
- The log goes to `~/catvton-<job id>.log`. Its last line starts with `DONE`.
- The job uses the `courses-gpu` partition (one V100) and the `cs6180.202710` account. If you are not in CS6180, add `--account=<your account>` right after `sbatch`.
- 20 pairs took 1 min 43 s on a V100, including model loading.

The folder holds:

- `CatVTON/`: a clone of the fork at `5bad478`, the same code as `upstream/`.
- `env/`: a venv built from `upstream/requirements.txt` with Explorer's system Python 3.9, as in "Own install" below.
- `hf_cache/`: the model weights listed above. The script sets `HF_HUB_OFFLINE=1`, so it only reads them.
- `run_catvton.sbatch`: the same file as `explorer/run_catvton.sbatch`.
- `run_catvton_folders.sbatch`, `ab_sheet.py` and `schp_parse.py`: the same files as in `explorer/`.
- `SCHP/`: a link to the SCHP folder in `hf_cache`, which holds the LIP checkpoint (`exp-schp-201908261155-lip.pth`) that `schp_parse.py` uses.
- `inputs/`: the two dev input folders, `dev_baseline` and `dev_method_b`, unzipped from `group3/catvton_input`. Their `test/agnostic-mask/` folders hold the masks the dev runs used.

### Dev input folders: `run_catvton_folders.sbatch`

Runs CatVTON on input folders built by `make_catvton_inputs.py` (step 5 of the main README), in the unpaired setting:

    sbatch /courses/CS6180.202710/shared/final_proj/group3/catvton/run_catvton_folders.sbatch <input folder> <output folder> [<input folder> <output folder> ...]

- The folders run one after another in one job with the same settings: same weights, fp16, batch size 4, seed 555, and CatVTON's defaults for the rest (50 steps, guidance 2.5, 384×512, no repaint). With the same pair list in the same order, each case starts from the same noise in every folder.
- Results go to `<output folder>/vitonhd-512/unpaired/<case_id>.jpg`. A rerun into the same output folder overwrites them.
- The log goes to `~/catvton-folders-<job id>.log`. Its last line starts with `DONE` and counts the images per folder, for example `DONE: dev_baseline 40/40, dev_method_b 40/40 images`.
- The job asks for one hour on one V100. For many more cases, add `--time=HH:MM:SS` right after `sbatch`.

### Side-by-side sheets: `ab_sheet.py`

Makes one JPEG per 10 cases in `<group>/catvton_output/ab_sheets`. Each row is one case: the person, the target garment, the default mask over the person (magenta), the baseline result, the Method B mask and the Method B result. It needs only numpy and Pillow, but Explorer's login node stopped it (`Killed`), so run it as a short job:

    G=/courses/CS6180.202710/shared/final_proj/group3
    sbatch -p short -c 2 --mem=4G --time=00:20:00 --account=cs6180.202710 -J ab-sheets -o /home/%u/ab-sheets-%j.log \
      --wrap "unset PYTHONPATH PYTHONHOME; export PYTHONNOUSERSITE=1; $G/catvton/env/bin/python $G/catvton/ab_sheet.py --group $G && chmod -R a+rX $G/catvton_output/ab_sheets"

The log's last line starts with `SHEETS OK`. It says in how many cases the two masks differ and how much of the default mask's area the Method B mask covers on average.

### Human parsing: `schp_parse.py`

Writes SCHP parsing maps (LIP labels, same size as the input) for a folder of images, for example CatVTON outputs, with the SCHP code bundled in CatVTON. It replaces SCHP's compiled `inplace_abn` layer with plain PyTorch, so it needs no CUDA compiler and also runs on CPU nodes. Usage and the label list are in the script's docstring.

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
