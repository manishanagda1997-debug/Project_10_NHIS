"""Tests for moving base boxes onto other images (src/transfer.py).

Run from the project folder:  python -m pytest tests
"""

import numpy as np
import pandas as pd

from src.transfer import fit_to_page, move_box, overlap_share, transfer_image, upright_box


def shift(dx, dy, scale=1.0):
    return np.float64([[scale, 0, dx], [0, scale, dy], [0, 0, 1]])


def record(field_id, box, cls="value", visibility="visible_complete"):
    x1, y1, x2, y2 = box if box else (np.nan,) * 4
    return {"annotation_id": f"base-{field_id}", "image": "base.jpg", "page_id": "P1", "field_id": field_id,
            "class_id": 3, "class_name": cls, "test_row_id": "", "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "raw_text": "76", "visibility_status": visibility, "transcription_status": "certain",
            "uncertainty_note": "", "box_status": "certain", "box_source": "manual"}


def test_corners_follow_the_homography():
    points = move_box(shift(10, -5, 2.0), (10, 20, 30, 25))
    assert np.allclose(points, [[30, 35], [70, 35], [70, 45], [30, 45]])


def test_box_is_clipped_to_the_image_with_exclusive_edges():
    box, full, clipped = upright_box(np.float32([[-5, 10], [20, 10], [20, 30], [-5, 30]]), width=100, height=80)
    assert box == (0, 10, 20, 30)
    assert full == 25 * 20 and clipped == 20 * 20


def test_box_shrinks_to_real_page_pixels():
    mask = np.ones((80, 100), dtype=bool)
    mask[:, :12] = False  # stretched fill on the left edge
    fitted, share = fit_to_page((5, 10, 40, 20), mask)
    assert fitted == (12, 10, 40, 20)
    assert 0.79 < share < 0.81
    assert fit_to_page((0, 10, 10, 20), mask)[0] is None


def test_transfer_flags_edge_cuts_outside_fields_and_keeps_not_present_fields():
    base = pd.DataFrame([
        record("P1-T01-value", (40, 30, 60, 40)),
        record("P1-T01-test_name", (2, 30, 30, 40), cls="test_name"),
        record("P1-T02-value", (5, 60, 15, 70)),
        record("P1-T01-unit", None, cls="unit", visibility="not_present"),
    ])
    mask = np.ones((80, 100), dtype=bool)
    mask[:, :20] = False  # left part of the target is padding
    moved = transfer_image(base, shift(-5, 0), "target.jpg", mask).set_index("field_id")
    assert moved.loc["P1-T01-value", "review_flags"] == ""
    assert (moved.loc["P1-T01-value", "x1"], moved.loc["P1-T01-value", "x2"]) == (35, 55)
    assert moved.loc["P1-T01-test_name", "review_flags"] == "edge"
    assert moved.loc["P1-T01-test_name", "x1"] == 20
    assert moved.loc["P1-T02-value", "visibility_status"] == "outside_image"
    assert moved.loc["P1-T01-unit", "visibility_status"] == "not_present"
    assert moved.loc["P1-T01-value", "annotation_id"] == "target-P1-T01-value"


def test_overlap_is_measured_on_the_smaller_box_and_base_overlaps_are_not_flagged():
    assert overlap_share((10, 10, 30, 20), (40, 10, 60, 20)) == 0
    assert overlap_share((0, 0, 10, 10), (5, 0, 25, 10)) == 0.5
    base = pd.DataFrame([record("P3-T01-test_name", (10, 10, 60, 22), cls="test_name"),
                         record("P3-T01-reference_range", (10, 20, 50, 40), cls="reference_range")])
    moved = transfer_image(base, shift(3, 4), "target.jpg", np.ones((80, 100), dtype=bool))
    assert list(moved["review_flags"]) == ["", ""]
