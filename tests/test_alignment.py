"""Tests for the masked blur and the pair measures in src/alignment.py.

Run from the project folder:  python -m pytest tests
"""

import cv2
import numpy as np

from src.alignment import _masked_blur, align_pair, orb_features, page_overlap


def make_page(seed=0, size=(600, 800)):
    """A synthetic page: a light gradient, a mild paper texture, and printed lines of text."""
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w]
    page = 200 + 30 * (xx / w) - 20 * (yy / h) + rng.normal(0, 3, size)
    page = np.clip(page, 0, 255).astype(np.uint8)
    for i, y in enumerate(range(60, h - 40, 45)):
        cv2.putText(page, f"TEST LINE {i} VALUE {10 * i + 7}", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 30, 2)
    return page


def test_masked_blur_ignores_pixels_outside_the_mask():
    rng = np.random.default_rng(1)
    img = rng.uniform(0, 255, (200, 300)).astype(np.float32)
    mask = np.zeros_like(img, dtype=bool)
    mask[40:160, 60:240] = True
    dark, bright = img.copy(), img.copy()
    dark[~mask], bright[~mask] = 0, 255
    for sigma in (1.5, 25):
        a, b = _masked_blur(dark, mask, sigma), _masked_blur(bright, mask, sigma)
        assert np.allclose(a[mask], b[mask], atol=1e-3)


def test_masked_blur_keeps_a_flat_area_flat_up_to_the_edge():
    img = np.full((200, 300), 180, np.float32)
    mask = np.zeros_like(img, dtype=bool)
    mask[50:150, 50:250] = True
    img[~mask] = 0
    blurred = _masked_blur(img, mask, 25)
    assert np.allclose(blurred[mask], 180, atol=1e-2)


def test_mask_touching_the_image_border_counts_the_outside_as_masked():
    rng = np.random.default_rng(2)
    img = rng.uniform(0, 255, (120, 160)).astype(np.float32)
    mask = np.zeros_like(img, dtype=bool)
    mask[:, :90] = True  # the mask touches the top, bottom and left image edges
    # Reference: the same image placed on a larger canvas, where everything around it is masked out.
    pad = 100
    big_img = np.pad(img, pad)
    big_mask = np.pad(mask, pad)
    for sigma in (1.5, 25):
        small = _masked_blur(img, mask, sigma)
        big = _masked_blur(big_img, big_mask, sigma)[pad:-pad, pad:-pad]
        assert np.allclose(small[mask], big[mask], atol=1e-3)
        flat = _masked_blur(np.full_like(img, 150), mask, sigma)
        assert np.allclose(flat[mask], 150, atol=1e-2)


def test_copy_with_different_crop_keeps_high_low_frequency_and_detail_correlation():
    page = make_page()
    h, w = page.shape
    # A copy of the same photo: shifted, slightly rotated, with a black border where the crop moved.
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 3, 1.0)
    M[:, 2] += (25, -15)
    copy = cv2.warpAffine(page, M, (w, h), borderValue=0)
    result, _ = align_pair(orb_features(copy), orb_features(page))
    assert result["aligned"] and result["valid_geometry"]
    assert result["corr_low_frequency"] > 0.99
    assert result["corr_detail"] > 0.8


def test_different_light_pattern_lowers_low_frequency_correlation():
    page = make_page()
    h, w = page.shape
    yy, xx = np.mgrid[0:h, 0:w]
    relit = np.clip(page.astype(np.float32) - 60 * (xx / w) + 40 * (yy / h), 0, 255).astype(np.uint8)
    result, _ = align_pair(orb_features(relit), orb_features(page))
    assert result["aligned"]
    assert result["corr_low_frequency"] < 0.3


def test_unrelated_images_return_a_result_without_failing():
    page = make_page(seed=3)
    noise = np.random.default_rng(4).integers(0, 256, page.shape, dtype=np.uint8)
    for a, b in [(page, noise), (noise, page), (page, np.full_like(page, 200))]:
        result, extra = align_pair(orb_features(a), orb_features(b))
        assert isinstance(result, dict)
        if not result["aligned"]:
            assert extra is None


def test_overlap_coefficient_stays_within_one_when_the_page_is_scaled_up():
    small, large = np.ones((100, 100), bool), np.ones((200, 200), bool)
    H = np.float64([[1.5, 0, 10], [0, 1.5, 10], [0, 0, 1]])     # the small page covers 150 x 150 pixels of the large one
    coefficient, ratio, shared, _ = page_overlap(small, large, H)
    assert coefficient == 1.0                                     # the smaller page lies wholly inside the larger one
    assert ratio == 146 * 146 / (200 * 200)                       # the page-area ratio shows the size difference
    assert shared.sum() == 146 * 146


def test_overlap_coefficient_measures_a_partial_overlap_in_one_coordinate_system():
    a, b = np.zeros((200, 200), bool), np.zeros((200, 200), bool)
    a[50:150, 50:150] = True
    b[50:150, 50:150] = True
    H = np.float64([[1, 0, 50], [0, 1, 0], [0, 0, 1]])          # page A moves 50 pixels to the right
    coefficient, _, shared, _ = page_overlap(a, b, H)
    assert shared.sum() == 96 * 46                                # shared strip 100 x 50, eroded by 2 pixels on each side
    assert abs(coefficient - 46 / 96) < 1e-9                      # over the eroded page B, the smaller of the two
