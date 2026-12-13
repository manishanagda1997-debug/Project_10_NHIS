"""Label records: field classes, base-page rows, text files and checks.

Box corners use original image pixels with the origin at the top-left corner.
The right and bottom edges are exclusive, so image[y1:y2, x1:x2] is the box.
"""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = [
    "patient_info",
    "report_date",
    "test_name",
    "value",
    "unit",
    "reference_range",
    "technology",
    "lab_comment",
]
CLASS_ID = {name: i for i, name in enumerate(CLASSES)}

# Fields that belong to one test row, in the order a row is read.
ROW_FIELDS = ["test_name", "technology", "value", "unit", "reference_range"]
# Fields that appear at most once on a page.
PAGE_FIELDS = ["patient_info", "report_date", "lab_comment"]

VISIBILITY_STATES = [
    "visible_complete",
    "edge_truncated_readable",
    "edge_truncated_unreadable",
    "outside_image",
    "not_present",
]
TRANSCRIPTION_STATES = ["certain", "uncertain", "not_applicable"]
# Whether the box edges themselves are clear. An image with an uncertain box stays out of
# detector training, and an uncertain box is left out of the detector scores.
BOX_STATES = ["certain", "uncertain", "not_applicable"]
BOX_SOURCES = ["manual", "transferred", "corrected"]
NOT_PRESENT = "NOT_PRESENT"
# A field printed on several lines is typed on one line, with this between the printed lines.
LINE_BREAK = " // "

RECORD_COLUMNS = [
    "annotation_id", "image", "page_id", "field_id", "class_id", "class_name", "test_row_id",
    "x1", "y1", "x2", "y2", "raw_text", "visibility_status", "transcription_status",
    "uncertainty_note", "box_status", "box_source",
]


def read_makesense_csv(path):
    """Read a makesense CSV export into one row per box with corner coordinates."""
    df = pd.read_csv(path)
    boxes = pd.DataFrame({
        "image": df["image_name"],
        "class_name": df["label_name"],
        "x1": df["bbox_x"].astype(int),
        "y1": df["bbox_y"].astype(int),
        "x2": (df["bbox_x"] + df["bbox_width"]).astype(int),
        "y2": (df["bbox_y"] + df["bbox_height"]).astype(int),
        "width": df["image_width"].astype(int),
        "height": df["image_height"].astype(int),
    })
    unknown = set(boxes["class_name"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"Unknown class names in {path}: {sorted(unknown)}")
    return boxes


def read_yolo_zip(path, sizes):
    """Read a makesense YOLO zip into boxes in pixels. `sizes` maps image name to (width, height)."""
    rows = []
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if not member.endswith(".txt"):
                continue
            stem = Path(member).stem
            image = next((name for name in sizes if Path(name).stem == stem), None)
            if image is None:
                raise ValueError(f"No image size for {member}")
            w, h = sizes[image]
            text = archive.read(member).decode("utf-8")
            for line in io.StringIO(text):
                if not line.strip():
                    continue
                cls, xc, yc, bw, bh = line.split()
                xc, yc, bw, bh = float(xc) * w, float(yc) * h, float(bw) * w, float(bh) * h
                rows.append({"image": image, "class_name": CLASSES[int(cls)],
                             "x1": xc - bw / 2, "y1": yc - bh / 2, "x2": xc + bw / 2, "y2": yc + bh / 2})
    return pd.DataFrame(rows)


def match_boxes(left, right, tolerance=2.0):
    """Pair the boxes of two sets one to one: same image, same class, corners within the tolerance.

    Each box can be used once, so a duplicated or missing box always shows up as unmatched.
    Returns the matched index pairs and the unmatched indices of each set.
    """
    from scipy.optimize import linear_sum_assignment

    pairs, left_only, right_only = [], [], []
    corners = ["x1", "y1", "x2", "y2"]
    for image in sorted(set(left["image"]) | set(right["image"])):
        a, b = left[left["image"] == image], right[right["image"] == image]
        if a.empty or b.empty:
            left_only += list(a.index)
            right_only += list(b.index)
            continue
        gap = np.abs(a[corners].to_numpy(float)[:, None, :] - b[corners].to_numpy(float)[None, :, :]).max(axis=2)
        same_class = a["class_name"].to_numpy()[:, None] == b["class_name"].to_numpy()[None, :]
        cost = np.where(same_class & (gap <= tolerance), gap, 1e6)
        rows, cols = linear_sum_assignment(cost)
        used_a, used_b = set(), set()
        for r, c in zip(rows, cols):
            if cost[r, c] < 1e6:
                pairs.append((a.index[r], b.index[c]))
                used_a.add(r)
                used_b.add(c)
        left_only += [a.index[i] for i in range(len(a)) if i not in used_a]
        right_only += [b.index[i] for i in range(len(b)) if i not in used_b]
    return pairs, left_only, right_only


def iou(a, b):
    """Intersection over union of two boxes (x1, y1, x2, y2)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def duplicate_boxes(boxes, min_iou=0.9):
    """Pairs of boxes of the same class in the same image that cover nearly the same area.

    Two such boxes describe one field twice, so one of them is a duplicate.
    """
    problems = []
    corners = ["x1", "y1", "x2", "y2"]
    boxed = boxes.dropna(subset=corners)
    for (image, cls), group in boxed.groupby(["image", "class_name"]):
        rows = group[corners].astype(float).to_numpy()
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                if iou(rows[i], rows[j]) >= min_iou:
                    problems.append(f"{image}: two {cls} boxes at ({rows[i][0]:.0f}, {rows[i][1]:.0f}) cover the same area")
    return problems


def check_exports_agree(csv_boxes, yolo_boxes, tolerance=2.0):
    """Confirm that the CSV and YOLO exports hold the same boxes, one to one.

    The YOLO file stores class numbers and the CSV stores class names, so agreement
    shows that the class order used during labelling matches CLASSES.
    """
    _, csv_only, yolo_only = match_boxes(csv_boxes, yolo_boxes, tolerance)
    problems = [f"CSV export: {p}" for p in duplicate_boxes(csv_boxes)]
    problems += [f"YOLO export: {p}" for p in duplicate_boxes(yolo_boxes)]
    problems += [f"{csv_boxes.at[i, 'image']}: CSV {csv_boxes.at[i, 'class_name']} box at "
                f"({csv_boxes.at[i, 'x1']:.0f}, {csv_boxes.at[i, 'y1']:.0f}) has no matching YOLO box" for i in csv_only]
    problems += [f"{yolo_boxes.at[i, 'image']}: YOLO {yolo_boxes.at[i, 'class_name']} box at "
                 f"({yolo_boxes.at[i, 'x1']:.0f}, {yolo_boxes.at[i, 'y1']:.0f}) has no matching CSV box" for i in yolo_only]
    return problems


def assign_rows(boxes, page_id):
    """Give every box of one base image its test row and field ID.

    Test rows are numbered from the top of the page by the centre of their test_name box.
    A photo can be slightly tilted, so a value on the right of a row can sit higher than
    its test name on the left. Each column is therefore matched to the test names in
    top-to-bottom order. A column with fewer boxes than rows (a field not printed on some
    row) uses the tilt measured on the complete columns instead. A final check confirms
    that every same-line field sits on the line of its test name.
    """
    boxes = boxes.copy()
    boxes["cx"] = (boxes["x1"] + boxes["x2"]) / 2
    boxes["cy"] = (boxes["y1"] + boxes["y2"]) / 2
    names = boxes[boxes["class_name"] == "test_name"].sort_values("cy")
    row_ids = [f"{page_id}-T{n:02d}" for n in range(1, len(names) + 1)]
    row_of = {idx: row for idx, row in zip(names.index, row_ids)}
    name_of_row = dict(zip(row_ids, names.index))

    same_line = ["technology", "value", "unit"]
    slopes, pending = [], []
    for cls in ROW_FIELDS[1:]:
        column = boxes[boxes["class_name"] == cls].sort_values("cy")
        if len(column) == len(names):
            for idx, name_idx in zip(column.index, names.index):
                row_of[idx] = row_of[name_idx]
                if cls in same_line:
                    dx = boxes.at[idx, "cx"] - boxes.at[name_idx, "cx"]
                    if dx:
                        slopes.append((boxes.at[idx, "cy"] - boxes.at[name_idx, "cy"]) / dx)
        else:
            pending.extend(column.index)
    slope = float(pd.Series(slopes).median()) if slopes else 0.0
    for idx in pending:
        predicted = names["cy"] + slope * (boxes.at[idx, "cx"] - names["cx"])
        row_of[idx] = row_of[(predicted - boxes.at[idx, "cy"]).abs().idxmin()]

    boxes["test_row_id"] = [row_of.get(idx, "") if cls not in PAGE_FIELDS else ""
                            for idx, cls in zip(boxes.index, boxes["class_name"])]
    boxes["page_id"] = page_id
    boxes["field_id"] = [
        f"{page_id}-{cls}" if row == "" else f"{row}-{cls}"
        for row, cls in zip(boxes["test_row_id"], boxes["class_name"])
    ]
    duplicates = boxes[boxes["field_id"].duplicated(keep=False)]
    if not duplicates.empty:
        raise ValueError("More than one box for the same field: " + ", ".join(sorted(set(duplicates["field_id"]))))

    if len(names) > 1:
        spacing = names["cy"].diff().median()
        for idx, r in boxes[boxes["class_name"].isin(same_line)].iterrows():
            name = boxes.loc[name_of_row[r["test_row_id"]]]
            expected_cy = name["cy"] + slope * (r["cx"] - name["cx"])
            if abs(r["cy"] - expected_cy) > spacing / 2:
                raise ValueError(f"{r['field_id']} does not sit on the line of its test name; check this row")
    return boxes.drop(columns=["cx", "cy"])


def field_order(field_ids):
    """Sort key: page fields first, then test rows from the top, each row in reading order."""
    order = []
    for field_id in field_ids:
        parts = field_id.split("-")
        if len(parts) == 2:
            order.append((0, "", PAGE_FIELDS.index(parts[1])))
        else:
            order.append((1, parts[1], ROW_FIELDS.index(parts[2])))
    return order


def expected_field_ids(boxes):
    """Every field a base page prints: its page fields and all five fields of each test row."""
    ids = set(boxes["field_id"])
    for row in sorted(set(boxes["test_row_id"]) - {""}):
        ids.update(f"{row}-{cls}" for cls in ROW_FIELDS)
    return sorted(ids, key=lambda f: field_order([f])[0])


TEXT_FILE_HEADER = """\
# Type the text of each field after the | exactly as printed in the image.
# The lines below show the format with made-up example IDs.
# Unclear character:      EXAMPLE-T01-value | 7? | uncertain: second digit is faint
# Field not printed:      EXAMPLE-T02-unit | NOT_PRESENT
# Several printed lines:  EXAMPLE-T03-reference_range | first line // second line
# The micro sign to copy: µ
# Lines that start with # are ignored.
"""


def read_text_file(path):
    """Read a filled text file into {field_id: (raw_text, transcription_status, uncertainty_note)}."""
    entries = {}
    path = Path(path)
    if not path.exists():
        return entries
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if "|" not in line:
            raise ValueError(
                f"{path.name}, line {number}: '{line.strip()}' has no '|'. A field printed on several lines "
                f"is typed on one line, with '{LINE_BREAK.strip()}' between the printed lines.")
        parts = [p.strip() for p in line.split("|")]
        field_id, text = parts[0], parts[1] if len(parts) > 1 else ""
        note = "|".join(parts[2:]).strip()
        if note and not note.lower().startswith("uncertain"):
            raise ValueError(f"{path.name}: the third part of '{field_id}' must start with 'uncertain:'")
        note = note.split(":", 1)[1].strip() if ":" in note else note
        status = "uncertain" if note else "certain"
        text = "\n".join(part.strip() for part in text.split(LINE_BREAK.strip())) if LINE_BREAK.strip() in text else text
        if field_id in entries:
            raise ValueError(f"{path.name}: '{field_id}' appears twice")
        entries[field_id] = (text, status, note)
    return entries


def write_text_file(path, field_ids):
    """Write the text file for one page, keeping any text already typed into it."""
    existing = read_text_file(path)
    lines = [TEXT_FILE_HEADER]
    for field_id in field_ids:
        text, status, note = existing.get(field_id, ("", "certain", ""))
        line = f"{field_id} | {text.replace(chr(10), LINE_BREAK)}"
        if status == "uncertain":
            line += f" | uncertain: {note}"
        lines.append(line)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def to_yolo_line(record, width, height):
    """One YOLO label line (class, centre and size, all relative to the image size)."""
    xc = (record["x1"] + record["x2"]) / 2 / width
    yc = (record["y1"] + record["y2"]) / 2 / height
    bw = (record["x2"] - record["x1"]) / width
    bh = (record["y2"] - record["y1"]) / height
    return f"{CLASS_ID[record['class_name']]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"


def check_records(records, sizes):
    """Return a list of problems in a set of field records. An empty list means every check passes.

    Rules:
    - a field with a box (visible_complete or an edge state) has four valid corners inside the image,
      a box_source, a box_status of certain or uncertain, and text that is certain or uncertain;
    - edge_truncated_unreadable always has uncertain text;
    - a field without a box (outside_image or not_present) has no corners, no text, no box_source,
      and not_applicable text and box states;
    - every uncertain text or box has a note;
    - no two boxes of the same class in one image cover the same area.
    """
    problems = []
    records = records.copy()
    for column in ["raw_text", "uncertainty_note", "box_source", "box_status"]:
        records[column] = records[column].fillna("").astype(str)
    corners = ["x1", "y1", "x2", "y2"]
    if records["annotation_id"].duplicated().any():
        problems.append("Duplicate annotation IDs")
    for column, allowed in [("class_name", CLASSES), ("visibility_status", VISIBILITY_STATES),
                            ("transcription_status", TRANSCRIPTION_STATES), ("box_status", BOX_STATES)]:
        bad = records[~records[column].isin(allowed)]
        if not bad.empty:
            problems.append(f"Unknown {column}: {sorted(set(bad[column]))}")
    has_box = records["visibility_status"].isin(VISIBILITY_STATES[:3])
    for _, r in records[has_box].iterrows():
        rid = r["annotation_id"]
        if any(pd.isna(r[c]) for c in corners):
            problems.append(f"{rid}: a field with a box needs all four corners")
            continue
        w, h = sizes[r["image"]]
        if not (0 <= r["x1"] < r["x2"] <= w and 0 <= r["y1"] < r["y2"] <= h):
            problems.append(f"{rid}: box outside the image or with no area")
        if r["box_source"] not in BOX_SOURCES:
            problems.append(f"{rid}: box_source must be one of {BOX_SOURCES}")
        if r["box_status"] not in ("certain", "uncertain"):
            problems.append(f"{rid}: a field with a box needs box_status certain or uncertain")
        if r["transcription_status"] not in ("certain", "uncertain"):
            problems.append(f"{rid}: a field with a box needs certain or uncertain text")
        if r["transcription_status"] == "certain" and not r["raw_text"].strip():
            problems.append(f"{rid}: text is empty")
        if r["visibility_status"] == "edge_truncated_unreadable" and r["transcription_status"] != "uncertain":
            problems.append(f"{rid}: edge_truncated_unreadable needs uncertain text with a note")
    for _, r in records[~has_box].iterrows():
        rid = r["annotation_id"]
        if any(pd.notna(r[c]) for c in corners):
            problems.append(f"{rid}: a field without a box must have no corners")
        if r["raw_text"].strip() or r["box_source"].strip():
            problems.append(f"{rid}: a field without a box must have no text and no box_source")
        if r["transcription_status"] != "not_applicable" or r["box_status"] != "not_applicable":
            problems.append(f"{rid}: a field without a box needs not_applicable text and box states")
    unsure = records[(records["transcription_status"] == "uncertain") | (records["box_status"] == "uncertain")]
    for _, r in unsure.iterrows():
        if not r["uncertainty_note"].strip():
            problems.append(f"{r['annotation_id']}: uncertain text or box needs a note")
    problems += duplicate_boxes(records[has_box])
    return problems


def detector_records(records):
    """Records that may train or score the detector.

    Only fields with a box count, and every image that holds an uncertain box is left out
    whole, so an unclear box never acts as trusted ground truth and never counts its
    field as missing. Returns the usable records and the list of images left out.
    """
    boxed = records[records["visibility_status"].isin(VISIBILITY_STATES[:3])]
    left_out = sorted(set(boxed.loc[boxed["box_status"] == "uncertain", "image"]))
    return boxed[~boxed["image"].isin(left_out)], left_out

REVIEW_STATES = ["visible_complete", "edge_truncated_readable", "edge_truncated_unreadable", "outside_image"]
PENDING = "CHECK"


def read_review_file(path):
    """Read a filled review file for moved labels.

    Image line:  IMAGE <image stem> | checked        (after every box and text of the image is compared with the photo)
    Field line:  <annotation_id> | <visible text> | <visibility state>
                 optionally followed by  | uncertain: <note>   | box uncertain: <note>   | note: <remark>
    Returns ({image stem: status}, {annotation_id: decision}).
    """
    images, fields = {}, {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        where = f"{Path(path).name}, line {number}"
        if parts[0].startswith("IMAGE "):
            images[parts[0][6:].strip()] = parts[1] if len(parts) > 1 else ""
            continue
        if len(parts) < 3:
            raise ValueError(f"{where}: expected 'annotation_id | text | state', found '{line.strip()}'")
        annotation_id, text, state = parts[:3]
        decision = {"raw_text": "\n".join(p.strip() for p in text.split(LINE_BREAK.strip())),
                    "visibility_status": state, "transcription_status": "certain", "box_status": "certain",
                    "notes": []}
        for extra in parts[3:]:
            key, _, value = extra.partition(":")
            key, value = key.strip().lower(), value.strip()
            if key == "uncertain" and value:
                decision["transcription_status"] = "uncertain"
                decision["notes"].append(f"text: {value}")
            elif key == "box uncertain" and value:
                decision["box_status"] = "uncertain"
                decision["notes"].append(f"box: {value}")
            elif key == "note" and value:
                decision["notes"].append(value)
            else:
                raise ValueError(f"{where}: '{extra}' must start with 'uncertain:', 'box uncertain:' or 'note:' and have text")
        if state != PENDING and state not in REVIEW_STATES:
            raise ValueError(f"{where}: unknown state '{state}'. Use one of {REVIEW_STATES}")
        if annotation_id in fields:
            raise ValueError(f"{where}: '{annotation_id}' appears twice")
        fields[annotation_id] = decision
    return images, fields


def stroke_cuts(gray, box, share=0.25, margin=8):
    """Places where a box edge runs through the dark part of a character stroke.

    The ink level is the 5th percentile of the pixels inside the box, and the paper level is the
    80th percentile of the box and a margin around it. A stroke pixel is darker than `share` of the
    way from ink to paper, so the lighter blur around printed strokes does not count. An edge cuts
    a stroke where a stroke pixel on the last row or column inside the box continues on the first
    row or column outside it. Sides on the image border have nothing outside and are skipped.
    Returns {side: number of cut pixels} for the sides with a cut.
    """
    x1, y1, x2, y2 = (int(v) for v in box)
    h, w = gray.shape
    ink = np.percentile(gray[y1:y2, x1:x2], 5)
    paper = np.percentile(gray[max(y1 - margin, 0):min(y2 + margin, h), max(x1 - margin, 0):min(x2 + margin, w)], 80)
    dark = gray < ink + share * (paper - ink)
    cuts = {}
    if y1 > 0:
        cuts["top"] = int((dark[y1, x1:x2] & dark[y1 - 1, x1:x2]).sum())
    if y2 < h:
        cuts["bottom"] = int((dark[y2 - 1, x1:x2] & dark[y2, x1:x2]).sum())
    if x1 > 0:
        cuts["left"] = int((dark[y1:y2, x1] & dark[y1:y2, x1 - 1]).sum())
    if x2 < w:
        cuts["right"] = int((dark[y1:y2, x2 - 1] & dark[y1:y2, x2]).sum())
    return {side: n for side, n in cuts.items() if n}


LINE_CATEGORIES = ["not_a_line", "corner_of_tilted_line", "line_separable"]


def _runs_at_least(row, length):
    """True when the boolean row holds a run of at least `length` True values."""
    run = 0
    for value in row:
        run = run + 1 if value else 0
        if run >= length:
            return True
    return False


def line_check(gray, box, share=0.3, margin=8, search=4, run=45, reach=12):
    """Ruled-line check on the top and bottom edges of one box.

    A pixel is marked when it is darker than paper by `share` of the way from paper to ink, so the light
    blue table lines count. A side is a candidate when one of its `search` rows inside the box holds a run
    of marked pixels at least `run` long (at most 70 % of the box width). The marked pixels in and around
    the box (`reach` rows above and below) are split into connected parts; a part at least 60 pixels and
    30 % of the box wide, with at most 3.5 marked pixels per column, is a ruled line. The characters are
    the other marked pixels inside the box. For each candidate side the result holds:
      not_a_line             the candidate run belongs to the characters, not to a ruled line
      line_separable         at least one row of paper lies between the line and the characters
      corner_of_tilted_line  the line comes level with or beyond the characters, so no upright box can
                             hold every character and leave the line out
    together with the nearest line row, the farthest character row and the paper rows between them.
    Returns {side: dict}; sides that are not candidates are left out.
    """
    import cv2

    x1, y1, x2, y2 = (int(v) for v in box)
    h, w = gray.shape
    width, height = x2 - x1, y2 - y1
    if width < 30 or height < 6:
        return {}
    ink = np.percentile(gray[y1:y2, x1:x2], 5)
    paper = np.percentile(gray[max(y1 - margin, 0):min(y2 + margin, h), max(x1 - margin, 0):min(x2 + margin, w)], 80)
    marked = gray < paper - share * (paper - ink)
    length = min(run, int(0.7 * width))
    sides = {"top": range(y1, min(y1 + search, y2)), "bottom": range(y2 - 1, max(y2 - 1 - search, y1 - 1), -1)}
    candidates = [side for side, rows in sides.items() if any(_runs_at_least(marked[r, x1:x2], length) for r in rows)]
    if not candidates:
        return {}
    ya, yb = max(y1 - reach, 0), min(y2 + reach, h)
    region = marked[ya:yb, x1:x2].astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    line = np.zeros(region.shape, bool)
    for k in range(1, count):
        part_width, part_area = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_AREA]
        if part_width >= max(60, 0.3 * width) and part_area / part_width <= 3.5:
            line |= labels == k
    near_line = cv2.dilate(line.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    chars = region.astype(bool) & ~near_line
    chars[: y1 - ya] = False
    chars[y2 - ya:] = False
    char_rows = np.where(chars.any(axis=1))[0] + ya
    middle = (y1 + y2) / 2
    result = {}
    for side in candidates:
        rows, cols = np.where(line)
        rows = rows + ya
        on_side = rows < middle if side == "top" else rows > middle
        if not on_side.any() or not len(char_rows):
            result[side] = {"category": "not_a_line", "line_row": None, "char_row": None, "rows_between": None}
            continue
        if side == "top":
            line_row, char_row = int(rows[on_side].max()), int(char_rows.min())
            inside, between = line_row >= y1, char_row - line_row - 1
        else:
            line_row, char_row = int(rows[on_side].min()), int(char_rows.max())
            inside, between = line_row <= y2 - 1, line_row - char_row - 1
        if not inside:
            category = "not_a_line"
        elif between >= 1:
            category = "line_separable"
        else:
            category = "corner_of_tilted_line"
        result[side] = {"category": category, "line_row": line_row, "char_row": char_row, "rows_between": int(between)}
    return result


def merge_review(moved, exported, decisions, tolerance=15, min_change=1):
    """Join moved records with the boxes exported after the image check and with the review decisions.

    `moved` holds the moved records of the checked images (RECORD_COLUMNS plus review_flags), and
    `exported` the boxes exported from makesense for the same images. Each exported box is paired one
    to one with a moved box of the same class. A box that differs from its moved box by at least
    `min_change` pixels on any side keeps the exported corners and becomes `corrected`. The review
    decisions then set the text, visibility, uncertainty and notes of their fields; a field decided
    `outside_image` loses its box and text.
    Returns the final records (with a review_note column) and the pairing:
    (pairs, moved indices without an exported box, exported indices without a moved box).
    """
    final = moved.copy()
    corners = ["x1", "y1", "x2", "y2"]
    boxed = final[final["x1"].notna()].copy()
    for c in corners:
        boxed[c] = boxed[c].astype(int)
    pairs, moved_only, exported_only = match_boxes(boxed, exported, tolerance=tolerance)
    for moved_idx, export_idx in pairs:
        new = exported.loc[export_idx, corners].astype(int).to_numpy()
        old = boxed.loc[moved_idx, corners].to_numpy()
        if np.abs(new - old).max() >= min_change:
            final.loc[moved_idx, corners] = new
            final.loc[moved_idx, "box_source"] = "corrected"
    final["review_note"] = ""
    position = {a: i for i, a in zip(final.index, final["annotation_id"])}
    for annotation_id, d in decisions.items():
        idx = position[annotation_id]
        final.loc[idx, ["raw_text", "visibility_status", "transcription_status", "box_status"]] = [
            d["raw_text"], d["visibility_status"], d["transcription_status"], d["box_status"]]
        final.loc[idx, "uncertainty_note"] = "; ".join(n for n in d["notes"] if n.startswith(("text:", "box:")))
        final.loc[idx, "review_note"] = "; ".join(n for n in d["notes"] if not n.startswith(("text:", "box:")))
        if d["visibility_status"] == "outside_image":
            final.loc[idx, corners] = np.nan
            final.loc[idx, ["raw_text", "uncertainty_note", "box_source"]] = ""
            final.loc[idx, ["transcription_status", "box_status"]] = "not_applicable"
    return final, (pairs, moved_only, exported_only)


# One line per disagreement found in a second check, with its decision. A "before" or "after" value is
# empty when that property does not change; a before value that was not kept is written as NOT_RETAINED.
LOG_COLUMNS = [
    "image", "field_id", "check", "issue", "outcome", "decision", "box_before", "box_after",
    "raw_text_before", "raw_text_after", "visibility_before", "visibility_after",
    "box_status_before", "box_status_after", "transcription_status_before", "transcription_status_after",
]
LOG_OUTCOMES = ["changed", "kept"]
NOT_RETAINED = "not retained"
# Logged property after a change -> column of the field record that must hold it.
LOG_AFTER = {"box_after": None, "raw_text_after": "raw_text", "visibility_after": "visibility_status",
             "box_status_after": "box_status", "transcription_status_after": "transcription_status"}


def read_review_log(path):
    """Read data/labels/label_review_log.csv. Boxes are written as 'x1 y1 x2 y2'."""
    log = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in LOG_COLUMNS if c not in log.columns]
    if missing:
        raise ValueError(f"{Path(path).name} lacks the columns {missing}")
    return log[LOG_COLUMNS]


def check_review_log(log, records):
    """Return a list of problems between the review log and the final records.

    Every log line names an existing field and a known outcome, and a `changed` line gives at least
    one value after the change. For each field, the last value logged after a change (box, text,
    visibility, box status, text status) must equal the value in the records, so no logged decision is lost.
    """
    problems = []
    index = records.set_index(records["image"] + "|" + records["field_id"])
    after_columns = list(LOG_AFTER)
    for number, r in log.iterrows():
        where = f"log line {number + 2} ({r['image']} {r['field_id']})"
        if r["outcome"] not in LOG_OUTCOMES:
            problems.append(f"{where}: outcome must be one of {LOG_OUTCOMES}")
        if f"{r['image']}|{r['field_id']}" not in index.index:
            problems.append(f"{where}: no such field in the records")
        if r["outcome"] == "changed" and not any(r[c] for c in after_columns):
            problems.append(f"{where}: a changed line needs at least one value after the change")
        for column in ("box_before", "box_after"):
            if r[column] and r[column] != NOT_RETAINED and len(r[column].split()) != 4:
                problems.append(f"{where}: {column} must be 'x1 y1 x2 y2'")
    if problems:
        return problems
    for key, g in log.groupby(log["image"] + "|" + log["field_id"]):
        record = index.loc[key]
        for column, record_column in LOG_AFTER.items():
            logged = g.loc[g[column] != "", column]
            if not len(logged):
                continue
            if column == "box_after":
                held = " ".join("" if pd.isna(record[c]) else str(int(record[c])) for c in ("x1", "y1", "x2", "y2"))
                expected = logged.iloc[-1]
            elif column == "raw_text_after":
                held = str(record["raw_text"])
                expected = "\n".join(p.strip() for p in logged.iloc[-1].split(LINE_BREAK.strip()))
            else:
                held, expected = str(record[record_column]), logged.iloc[-1]
            if held != expected:
                problems.append(f"{key}: logged {column} '{logged.iloc[-1]}' but the records hold '{held}'")
    return problems
