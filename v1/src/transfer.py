"""Moving the boxes of a base image onto the other images of the same page.

The homography from `align_pair(base, target)` maps base-image points into the target
image. A box is moved by mapping its four corners; the smallest upright box around them,
clipped to the image border and to the real page area, becomes the target box.
"""

import cv2
import numpy as np
import pandas as pd

# Same pair checks as the data audit.
VALIDITY = {"min_inlier_ratio": 0.2, "max_reproj_error": 3.0, "min_overlap_coefficient": 0.3}
MIN_VISIBLE_SHARE = 0.999   # share of a moved box on real page pixels for it to count as fully visible
OVERLAP_INCREASE = 0.10     # flag a box pair whose overlap grows by more than this share compared with the base image
SIZE_CHANGE = 0.25          # flag a box whose size differs from the expected size by more than this share


def transfer_is_valid(checks):
    """True when a base-to-target alignment passes every audit check."""
    return bool(
        checks["aligned"] and checks["valid_geometry"]
        and checks["inlier_ratio"] >= VALIDITY["min_inlier_ratio"]
        and checks["median_reproj_error"] <= VALIDITY["max_reproj_error"]
        and checks["overlap_coefficient"] >= VALIDITY["min_overlap_coefficient"]
    )


def move_box(H, box):
    """Map the four corners of a box (x1, y1, x2, y2) through H; return the corner points."""
    x1, y1, x2, y2 = box
    corners = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(corners, H).reshape(-1, 2)


def upright_box(points, width, height):
    """Smallest upright box around the points, clipped to the image.

    Returns (x1, y1, x2, y2) with exclusive right and bottom edges, the area of the
    unclipped box and the area of the clipped box.
    """
    x1, y1 = np.floor(points.min(axis=0)).astype(int)
    x2, y2 = np.ceil(points.max(axis=0)).astype(int)
    full_area = max(x2 - x1, 0) * max(y2 - y1, 0)
    cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
    clipped_area = max(cx2 - cx1, 0) * max(cy2 - cy1, 0)
    return (cx1, cy1, cx2, cy2), full_area, clipped_area


def fit_to_page(box, mask):
    """Shrink a box to the part that lies on real page pixels.

    Returns the shrunken box (or None when no page pixel is inside) and the share of the
    original box that lies on the page.
    """
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return None, 0.0
    inside = mask[y1:y2, x1:x2]
    share = float(inside.mean())
    rows, cols = np.flatnonzero(inside.any(axis=1)), np.flatnonzero(inside.any(axis=0))
    if rows.size == 0:
        return None, share
    return (x1 + int(cols[0]), y1 + int(rows[0]), x1 + int(cols[-1]) + 1, y1 + int(rows[-1]) + 1), share


def local_scale(H, box):
    """How much H enlarges the box, measured from the moved corners (width and height)."""
    pts = move_box(H, box)
    width = (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3])) / 2
    height = (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1])) / 2
    return width / (box[2] - box[0]), height / (box[3] - box[1])


def overlap_share(a, b):
    """Area shared by two boxes, as a share of the smaller box."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / smaller


def transfer_image(base_records, H, target_image, target_mask):
    """Move every base record onto one target image.

    Returns one row per expected field with the moved box, a first visibility estimate and
    the reasons the field needs a closer look. Text starts as the base text; every image is
    checked by eye, and every flagged field gets its own text and state there.
    """
    height, width = target_mask.shape
    rows = []
    for _, r in base_records.iterrows():
        row = {**r.to_dict(), "image": target_image,
               "annotation_id": f"{target_image.rsplit('.', 1)[0]}-{r['field_id']}", "review_flags": ""}
        if r["visibility_status"] == "not_present":
            rows.append(row)
            continue
        base_box = tuple(int(r[c]) for c in ("x1", "y1", "x2", "y2"))
        corners = move_box(H, base_box)
        clipped, full_area, clipped_area = upright_box(corners, width, height)
        fitted, page_share = fit_to_page(clipped, target_mask) if clipped_area > 0 else (None, 0.0)
        row.update({"base_box": list(base_box), "moved_corners": np.round(corners, 2).tolist(),
                    "upright_box": [int(np.floor(corners[:, 0].min())), int(np.floor(corners[:, 1].min())),
                                    int(np.ceil(corners[:, 0].max())), int(np.ceil(corners[:, 1].max()))],
                    "clipped_box": [int(v) for v in clipped], "page_share": round(page_share, 4)})
        flags = []
        if fitted is None:
            row.update({"x1": pd.NA, "y1": pd.NA, "x2": pd.NA, "y2": pd.NA, "raw_text": "",
                        "visibility_status": "outside_image", "transcription_status": "not_applicable",
                        "uncertainty_note": "", "box_status": "not_applicable", "box_source": ""})
            flags.append("outside")
        else:
            row.update(dict(zip(("x1", "y1", "x2", "y2"), fitted)))
            row["box_source"] = "transferred"
            cut_by_border = clipped_area < full_area
            cut_by_fill = page_share < MIN_VISIBLE_SHARE
            if cut_by_border or cut_by_fill:
                flags.append("edge")
            sx, sy = local_scale(H, base_box)
            expected_w, expected_h = (base_box[2] - base_box[0]) * sx, (base_box[3] - base_box[1]) * sy
            got_w, got_h = fitted[2] - fitted[0], fitted[3] - fitted[1]
            if not flags and (abs(got_w / expected_w - 1) > SIZE_CHANGE or abs(got_h / expected_h - 1) > SIZE_CHANGE):
                flags.append("size")
        row["review_flags"] = ",".join(flags)
        rows.append(row)
    moved = pd.DataFrame(rows)

    # Overlaps: compare each pair of boxes with the same pair on the base image.
    boxed = moved[moved["x1"].notna()]
    base_by_field = base_records.set_index("field_id")
    for i, a in boxed.iterrows():
        for j, b in boxed.iterrows():
            if j <= i:
                continue
            box_a, box_b = (tuple(int(x[c]) for c in ("x1", "y1", "x2", "y2")) for x in (a, b))
            base_a, base_b = (tuple(int(base_by_field.loc[x["field_id"], c]) for c in ("x1", "y1", "x2", "y2")) for x in (a, b))
            if overlap_share(box_a, box_b) > overlap_share(base_a, base_b) + OVERLAP_INCREASE:
                for k in (i, j):
                    flags = [f for f in moved.at[k, "review_flags"].split(",") if f]
                    if "overlap" not in flags:
                        moved.at[k, "review_flags"] = ",".join(flags + ["overlap"])
    return moved

