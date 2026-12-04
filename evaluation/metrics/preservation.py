import numpy as np

from PIL import Image
from .reconstruction import load_image


PRESERVE_IDS = [
    0,       # Background
    2,       # Hair
    4,       # Sunglasses
    13,      # Face
    9,       # Pants
    12,      # Skirt
    16, 17,  # Legs
    18, 19   # Shoes
]


def create_preservation_mask(parse_path, size=None):
    with Image.open(parse_path) as parse:

        if size is not None:
            parse = parse.resize(
                size,
                Image.Resampling.NEAREST
            )

        labels = np.array(parse)

    if labels.ndim != 2:
        raise ValueError(
            "Expected a semantic label map"
        )

    return np.isin(labels, PRESERVE_IDS)


def compute_masked_mae(reference, generated, mask):
    if reference.shape != generated.shape:
        raise ValueError("Image dimensions do not match")

    if mask.shape != reference.shape[:2]:
        raise ValueError("Mask dimensions do not match")

    if not mask.any():
        return float("nan")

    difference = np.abs(reference - generated)

    return float(difference[mask].mean())


def compute_mask_area_ratio(mask_path):
    with Image.open(mask_path) as image:
        mask = np.asarray(image.convert("L"))

    return float((mask > 127).mean())


def evaluate_preservation(
    reference_path,
    generated_path,
    parse_path
):
    generated = load_image(generated_path)

    height, width = generated.shape[:2]
    size = (width, height)

    reference = load_image(
        reference_path,
        size=size
    )

    mask = create_preservation_mask(
        parse_path,
        size=size
    )

    return {
        "preservation_mae": compute_masked_mae(
            reference, generated, mask
        ),
        "preservation_region_ratio": float(
            mask.mean()
        )
    }
