"""Human parsing with SCHP (LIP labels) for a folder of images, using the SCHP code bundled with CatVTON.

Run it on a compute node inside the group's CatVTON environment:

    unset PYTHONPATH PYTHONHOME; export PYTHONNOUSERSITE=1
    source /courses/CS6180.202710/shared/final_proj/group3/catvton/env/bin/activate
    python /courses/CS6180.202710/shared/final_proj/group3/catvton/schp_parse.py \
        --input <folder of .jpg/.png images> --output <folder for parsing maps>

Each output is <image name>.png: a palette PNG of the same size as the input whose pixel values are
LIP label ids (np.array(Image.open(path)) gives them): 0 Background, 1 Hat, 2 Hair, 3 Glove,
4 Sunglasses, 5 Upper-clothes, 6 Dress, 7 Coat, 8 Socks, 9 Pants, 10 Jumpsuits, 11 Scarf, 12 Skirt,
13 Face, 14 Left-arm, 15 Right-arm, 16 Left-leg, 17 Right-leg, 18 Left-shoe, 19 Right-shoe.

CatVTON's SCHP code builds a C++/CUDA extension (inplace_abn) when it is imported, which needs a CUDA
toolkit on the node. This script replaces that layer with plain PyTorch doing the same eval-mode math
(batch norm with |weight| + eps as the scale, as in inplace_abn's CPU and CUDA kernels, then the
layer's activation), so no compiler is needed and it also runs on CPU nodes. Images are read with
OpenCV (BGR order), as in SCHP's own extractor.
"""
import argparse
import os
import sys
import types
from pathlib import Path

GROUP = Path("/courses/CS6180.202710/shared/final_proj/group3/catvton")
DEFAULT_CKPT = GROUP / "SCHP" / "exp-schp-201908261155-lip.pth"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def install_inplace_abn_replacement():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class InPlaceABNSync(nn.Module):
        """Eval-only stand-in for inplace_abn's InPlaceABNSync, with the same parameters and buffers."""

        def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, activation="leaky_relu", slope=0.01):
            super().__init__()
            self.num_features, self.eps, self.momentum = num_features, eps, momentum
            self.affine, self.activation, self.slope = affine, activation, slope
            if affine:
                self.weight = nn.Parameter(torch.ones(num_features))
                self.bias = nn.Parameter(torch.zeros(num_features))
            else:
                self.register_parameter("weight", None)
                self.register_parameter("bias", None)
            self.register_buffer("running_mean", torch.zeros(num_features))
            self.register_buffer("running_var", torch.ones(num_features))

        def forward(self, x):
            scale = self.weight.abs() + self.eps if self.affine else None
            x = F.batch_norm(x, self.running_mean, self.running_var, scale, self.bias, False, 0.0, self.eps)
            if self.activation == "leaky_relu":
                return F.leaky_relu(x, self.slope)
            if self.activation == "elu":
                return F.elu(x)
            if self.activation == "none":
                return x
            raise ValueError("unsupported activation: " + str(self.activation))

    replacement = types.ModuleType("model.SCHP.modules")
    replacement.InPlaceABNSync = InPlaceABNSync
    sys.modules["model.SCHP.modules"] = replacement


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True, help="folder of images (.jpg, .jpeg, .png)")
    p.add_argument("--output", type=Path, required=True, help="folder for the parsing maps")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT, help="SCHP LIP checkpoint (default: %(default)s)")
    p.add_argument("--catvton", type=Path, default=GROUP / "CatVTON", help="CatVTON code folder (default: %(default)s)")
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda if a GPU is visible)")
    p.add_argument("--limit", type=int, default=0, help="only the first N images in name order (0 = all)")
    a = p.parse_args()
    if "lip" not in a.checkpoint.name:
        sys.exit("This script expects the LIP checkpoint (exp-schp-201908261155-lip.pth).")

    import numpy as np
    import torch

    install_inplace_abn_replacement()
    sys.path.insert(0, str(a.catvton))
    from model.SCHP import SCHP

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    parser = SCHP(ckpt_path=str(a.checkpoint), device=device)

    files = sorted(f for f in a.input.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
    if a.limit > 0:
        files = files[: a.limit]
    if not files:
        sys.exit("No images found in " + str(a.input))
    a.output.mkdir(parents=True, exist_ok=True)
    print(f"SCHP LIP on {device}: {len(files)} images from {a.input}", flush=True)

    for i, f in enumerate(files, 1):
        with torch.no_grad():
            parsing = parser(str(f))
        parsing.save(a.output / (f.stem + ".png"))
        if i <= 3 or i == len(files):
            labels = np.array(parsing)
            ids, counts = np.unique(labels, return_counts=True)
            top = sorted(zip(counts.tolist(), ids.tolist()), reverse=True)[:6]
            share = ", ".join(f"{parser.label[k]} {100.0 * c / labels.size:.1f}%" for c, k in top)
            print(f"{f.name} {parsing.size[0]}x{parsing.size[1]}: {share}", flush=True)

    print(f"SCHP OK: {len(files)} parsing maps in {a.output}")


if __name__ == "__main__":
    main()
