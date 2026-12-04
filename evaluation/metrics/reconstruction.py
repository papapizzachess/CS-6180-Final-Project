import numpy as np
import torch
import lpips

from PIL import Image
from skimage.metrics import structural_similarity


def load_image(path, size=None):
    with Image.open(path) as image:
        image = image.convert("RGB")

        if size is not None:
            image = image.resize(
                size, Image.Resampling.BICUBIC
            )

        return np.asarray(
            image, dtype=np.float32
        ) / 255.0


def compute_ssim(reference, generated):
    if reference.shape != generated.shape:
        raise ValueError("Image dimensions do not match")

    return float(
        structural_similarity(
            reference,
            generated,
            channel_axis=-1,
            data_range=1.0
        )
    )


class LPIPSMetric:

    def __init__(self, device="cpu"):
        self.device = torch.device(device)

        self.model = lpips.LPIPS(
            net="alex"
        ).to(self.device).eval()

    def prepare_image(self, image):
        tensor = torch.from_numpy(image.copy()).float()
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        tensor = tensor * 2.0 - 1.0

        return tensor.to(self.device)

    @torch.inference_mode()
    def compute(self, reference, generated):
        if reference.shape != generated.shape:
            raise ValueError("Image dimensions do not match")

        ref = self.prepare_image(reference)
        gen = self.prepare_image(generated)

        return float(self.model(ref, gen).item())


def evaluate_reconstruction(
    reference_path,
    generated_path,
    lpips_metric
):
    generated = load_image(generated_path)

    height, width = generated.shape[:2]

    reference = load_image(
        reference_path,
        size=(width, height)
    )

    return {
        "ssim": compute_ssim(reference, generated),
        "lpips": lpips_metric.compute(
            reference, generated
        )
    }
