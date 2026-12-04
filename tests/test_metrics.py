import numpy as np
import pytest

from evaluation.metrics.reconstruction import (
    compute_ssim,
    LPIPSMetric
)

from evaluation.metrics.preservation import (
    compute_masked_mae,
    create_preservation_mask,
    compute_mask_area_ratio
)

from PIL import Image


@pytest.fixture
def image():
    rng = np.random.default_rng(42)

    return rng.random(
        (128, 128, 3)
    ).astype(np.float32)


@pytest.fixture(scope="module")
def lpips_metric():
    return LPIPSMetric(device="cpu")


def test_identical_ssim(image):
    assert np.isclose(
        compute_ssim(image, image), 1.0
    )


def test_noisy_ssim(image):
    rng = np.random.default_rng(42)

    noisy = np.clip(
        image + rng.normal(0, 0.2, image.shape),
        0, 1
    ).astype(np.float32)

    assert compute_ssim(image, noisy) < 1.0


def test_identical_lpips(image, lpips_metric):
    score = lpips_metric.compute(image, image)

    assert abs(score) < 1e-6


def test_noisy_lpips(image, lpips_metric):
    rng = np.random.default_rng(42)

    noisy = np.clip(
        image + rng.normal(0, 0.2, image.shape),
        0, 1
    ).astype(np.float32)

    assert lpips_metric.compute(image, noisy) > 0


def test_identical_preservation(image):
    mask = np.ones(image.shape[:2], dtype=bool)

    assert compute_masked_mae(
        image, image, mask
    ) == 0.0


def test_garment_only_change(image):
    mask = np.ones(image.shape[:2], dtype=bool)
    mask[40:90, 40:90] = False

    generated = image.copy()
    generated[40:90, 40:90] = 0

    assert compute_masked_mae(
        image, generated, mask
    ) == 0.0


def test_preserved_region_change(image):
    mask = np.ones(image.shape[:2], dtype=bool)

    generated = image.copy()
    generated[:30, :30] = 0

    assert compute_masked_mae(
        image, generated, mask
    ) > 0


def test_empty_mask(image):
    mask = np.zeros(image.shape[:2], dtype=bool)

    assert np.isnan(
        compute_masked_mae(image, image, mask)
    )


def test_known_mae():
    reference = np.ones((32, 32, 3), dtype=np.float32)
    generated = np.zeros_like(reference)
    mask = np.ones((32, 32), dtype=bool)

    assert compute_masked_mae(
        reference, generated, mask
    ) == 1.0


def test_preservation_labels(tmp_path):
    labels = np.array([
        [0, 5],
        [13, 14]
    ], dtype=np.uint8)

    path = tmp_path / "parse.png"
    Image.fromarray(labels).save(path)

    expected = np.array([
        [True, False],
        [True, False]
    ])

    assert np.array_equal(
        create_preservation_mask(path),
        expected
    )


def test_mask_area_ratio(tmp_path):
    mask = np.array([
        [255, 255],
        [0, 0]
    ], dtype=np.uint8)

    path = tmp_path / "mask.png"
    Image.fromarray(mask).save(path)

    assert compute_mask_area_ratio(path) == 0.5
