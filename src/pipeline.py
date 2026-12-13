"""The full reader: a report photo goes in, the editable tables come out.

The steps are fixed:

1. Detection: the detector in model/detector.pt finds the field boxes at the image size and confidence
   threshold in model/detector_record.json; patient_info, report_date and lab_comment keep only their most
   confident box (rule 5 of src/detector.py). Every photo is letterboxed to the full square image size
   (rect=False), as in training and in the predictions that set the threshold; the default rectangle letterbox
   of a single photo gives different confidences.
2. Reading: every box is read by the final reader of results/ocr/ocr_settings.json through ocr.cached_reads, the
   same code that chose the reader. The raw OCR text, the text after the clean-up rules and Tesseract's
   confidence score are kept; a field is flagged when its score is at or below the confidence cut-off.
3. Grouping: the value, unit, reference_range and technology boxes are attached to test names (group_rows).
4. Tables: one row per test (tests table, the editable file) and one row per box (fields table).

Grouping rules, in line heights (LH = the median height of the test_name, value and unit boxes):

- A box sits at the centre of its first text line: x at the middle of the box, y at its top plus half a line
  (half its own height when it is smaller than a line).
- Page slope, in two steps. First a rough slope from value and unit alone: every value box is paired with the
  unit box to its right (at least MIN_DX pixels away) that is nearest in height, within PAIR_NEAR, and the rough
  slope is the median dy/dx of these pairs (0 without pairs). The two columns are close together, so a pair from
  two different rows would need a slope far beyond any photo tilt. Then the slope within SLOPE_WINDOW of the rough
  slope, in steps of 0.0005, at which the most value and unit boxes lie within SLOPE_NEAR of a test-name line, a
  tie going to the slope nearest the rough slope; then the median dy/dx of those near pairs that are at least
  MIN_DX pixels apart. Only test_name, value and unit, which share one baseline, set the slope.
- Column offset: for each of value, unit, reference_range and technology, the vertical shift after slope
  correction that brings the most of its boxes within OFFSET_NEAR of some test name, a tie going to the smallest
  shift; then the median of those residuals. A column printed below its test names (the P3 reference range)
  keeps its own offset. A shift needs at least MIN_OFFSET_SUPPORT boxes behind it, because one box fits any shift;
  with less support the offset is 0.
- Matching: the boxes of each column are matched to test names by the Hungarian method on the slope- and
  offset-corrected distance; a match farther than LIMIT is refused. LIMIT is the largest correct distance on the
  development images plus 0.05.
- Orphan rows: only boxes left unmatched by the step above are grouped, so an orphan never joins a matched row.
  In corrected order, a box joins the current orphan row when it lies within ORPHAN_GAP of that row's first box
  and its class is not yet in the row; otherwise it starts a new orphan row. Orphan rows have no test name and
  are flagged for checking; they keep their box ids and corrected positions.
- Ties: before every step the boxes are put in one stable order: corrected position, class (the order of
  CLASSES), then the box corners. The same boxes therefore always give the same rows.
"""

import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src import detector, known_text, ocr
from src.detector import CLASSES

ROW_CLASSES = ["value", "unit", "reference_range", "technology"]
BASELINE_CLASSES = ["test_name", "value", "unit"]
REPORT_CLASSES = ["patient_info", "report_date", "lab_comment"]
SLOPE_STEP = 0.0005
SLOPE_WINDOW = 0.02
SLOPE_NEAR = 0.3
PAIR_NEAR = 0.5
OFFSET_NEAR = 0.5
MIN_OFFSET_SUPPORT = 2
MIN_DX = 20
LIMIT = 0.49
ORPHAN_GAP = 0.5
CLASS_ORDER = {c: i for i, c in enumerate(CLASSES)}
TEST_COLUMNS = ["image", "row", "row_kind", "patient_name", "age_years", "sex", "patient_info_text", "report_date",
                "report_date_iso", "test_name", "value", "unit", "reference_range", "technology", "lab_comment",
                "needs_check", "cut_at_edge"]
FIELD_COLUMNS = ["image", "box_id", "class_name", "x1", "y1", "x2", "y2", "detector_confidence", "raw_text", "text",
                 "ocr_confidence", "flagged", "row", "row_kind", "corrected_y", "distance", "ocr_text", "reading",
                 "known_full_text", "second_reads", "note", "reason", "readings_agree"]


# ---------------------------------------------------------------- grouping

def _stable(boxes, by="yc"):
    """Boxes in the stable tie-breaking order: position, class order, then corners."""
    order = boxes.assign(_class=boxes["class_name"].map(CLASS_ORDER))
    return order.sort_values([by, "_class", "x1", "y1", "x2", "y2"], kind="mergesort").drop(columns="_class")


def positions(boxes):
    """Line height and the position (xc, yc) of every box at the centre of its first text line."""
    base = boxes[boxes["class_name"].isin(BASELINE_CLASSES)]
    if not len(base):
        return float("nan"), boxes.assign(xc=np.nan, yc=np.nan)
    line = float((base["y2"] - base["y1"]).median())
    height = boxes["y2"] - boxes["y1"]
    return line, boxes.assign(xc=(boxes["x1"] + boxes["x2"]) / 2, yc=boxes["y1"] + np.minimum(height, line) / 2)


def rough_slope(placed, line):
    """Median dy/dx of value boxes and the unit box to their right that is nearest in height."""
    values = placed[placed["class_name"] == "value"]
    units = placed[placed["class_name"] == "unit"]
    slopes = []
    for v in values.itertuples():
        right = units[units["xc"] - v.xc >= MIN_DX]
        if not len(right):
            continue
        dy = right["yc"] - v.yc
        best = right.loc[dy.abs().idxmin()]
        if abs(best["yc"] - v.yc) <= PAIR_NEAR * line:
            slopes.append((best["yc"] - v.yc) / (best["xc"] - v.xc))
    return float(np.median(slopes)) if slopes else 0.0


def page_slope(placed, line):
    """Slope of the text lines: a rough slope from value and unit, refined against the test-name lines."""
    names = placed[placed["class_name"] == "test_name"]
    fields = placed[placed["class_name"].isin(["value", "unit"])]
    rough = rough_slope(placed, line)
    if not len(names) or not len(fields):
        return rough
    dy = fields["yc"].to_numpy()[:, None] - names["yc"].to_numpy()[None, :]
    dx = fields["xc"].to_numpy()[:, None] - names["xc"].to_numpy()[None, :]
    grid = np.round(rough + np.arange(-SLOPE_WINDOW, SLOPE_WINDOW + 1e-9, SLOPE_STEP), 4)
    best = None
    for s in grid:
        n = int((np.abs(dy - s * dx) <= SLOPE_NEAR * line).any(axis=1).sum())
        if best is None or (-n, abs(s - rough)) < best[0]:
            best = ((-n, abs(s - rough)), s)
    s = best[1]
    near = (np.abs(dy - s * dx) <= SLOPE_NEAR * line) & (np.abs(dx) >= MIN_DX)
    return float(np.median(dy[near] / dx[near])) if near.any() else float(s)


def _residuals(column, names, slope):
    return column["yc"].to_numpy()[:, None] - (names["yc"].to_numpy()[None, :]
                                              + slope * (column["xc"].to_numpy()[:, None] - names["xc"].to_numpy()[None, :]))


def column_offset(column, names, slope, line):
    """Vertical shift of a column against its test names, after slope correction."""
    if not len(column) or not len(names):
        return 0.0
    r = _residuals(column, names, slope)
    best = None
    for o in np.unique(np.round(r.ravel(), 1)):
        n = int((np.abs(r - o) <= OFFSET_NEAR * line).any(axis=1).sum())
        if best is None or (-n, abs(o)) < best[0]:
            best = ((-n, abs(o)), o)
    o = best[1]
    if -best[0][0] < MIN_OFFSET_SUPPORT:
        return 0.0
    near = np.abs(r - o) <= OFFSET_NEAR * line
    values = [r[i][near[i]][np.argmin(np.abs(r[i][near[i]] - o))] for i in range(len(column)) if near[i].any()]
    return float(np.median(values))


def group_rows(boxes):
    """Rows for the test fields of one image. `boxes` needs box_id, class_name, x1, y1, x2, y2. Returns the
    boxes of the row classes and test names with row (1, 2, ... by test-name position, then orphan rows),
    row_kind ('test' or 'orphan'), corrected_y (pixels, slope- and offset-corrected) and distance (line heights to
    the matched test name; empty for orphans), plus the slope, the line height and the column offsets."""
    rows_in = boxes[boxes["class_name"].isin(["test_name"] + ROW_CLASSES)].copy()
    line, placed = positions(rows_in)
    if not len(placed):
        return placed.assign(row=pd.Series(dtype="Int64"), row_kind=None, corrected_y=np.nan, distance=np.nan), {}
    slope = page_slope(placed, line) if not np.isnan(line) else 0.0
    placed["corrected_y"] = placed["yc"] - slope * placed["xc"]
    names = _stable(placed[placed["class_name"] == "test_name"], "corrected_y").reset_index(drop=True)
    result, offsets, orphans = [], {}, []
    for i, r in enumerate(names.itertuples(), start=1):
        result.append({"box_id": r.box_id, "row": i, "row_kind": "test", "corrected_y": r.corrected_y, "distance": 0.0})
    for name in ROW_CLASSES:
        column = _stable(placed[placed["class_name"] == name], "corrected_y").reset_index(drop=True)
        if not len(column):
            continue
        offsets[name] = column_offset(column, names, slope, line) if len(names) else 0.0
        matched = set()
        if len(names):
            cost = np.abs(_residuals(column, names, slope) - offsets[name]) / line
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] <= LIMIT:
                    matched.add(i)
                    result.append({"box_id": column.box_id[i], "row": j + 1, "row_kind": "test",
                                   "corrected_y": column.corrected_y[i] - offsets[name], "distance": float(cost[i, j])})
        for i in range(len(column)):
            if i not in matched:
                orphans.append(column.iloc[i].to_dict() | {"corrected_y": column.corrected_y[i] - offsets[name]})
    next_row = len(names) + 1
    current = None
    for o in _stable(pd.DataFrame(orphans), "corrected_y").itertuples() if orphans else []:
        if current and o.corrected_y - current["start"] <= ORPHAN_GAP * line and o.class_name not in current["classes"]:
            current["classes"].add(o.class_name)
        else:
            current = {"start": o.corrected_y, "classes": {o.class_name}, "row": next_row}
            next_row += 1
        result.append({"box_id": o.box_id, "row": current["row"], "row_kind": "orphan", "corrected_y": o.corrected_y,
                       "distance": np.nan})
    grouped = rows_in.merge(pd.DataFrame(result, columns=["box_id", "row", "row_kind", "corrected_y", "distance"]),
                            on="box_id", how="left")
    grouped["row"] = grouped["row"].astype("Int64")
    return grouped, {"slope": slope, "line_height": line, "offsets": offsets}


# ---------------------------------------------------------------- tables

def tests_table(image, fields):
    """The editable table: one row per test row (orphan rows included), with the report fields of the photo on
    every row. needs_check names the cells that are flagged, empty in a test row, or without a test name, and
    patient_info when its box is missing or its text is empty or cannot be split into name, age and sex. Every
    report page has patient_info; report_date and lab_comment appear only on some pages, so their absence is not
    flagged."""
    report = {c: fields[fields["class_name"] == c] for c in REPORT_CLASSES}
    patient_text = report["patient_info"]["text"].iloc[0] if len(report["patient_info"]) else ""
    patient = ocr.parse_patient_info(patient_text) if patient_text else {"patient_name": None, "age_years": None,
                                                                          "sex": None, "parsed": False}
    date_text = report["report_date"]["text"].iloc[0] if len(report["report_date"]) else ""
    common = {"image": image, "patient_name": patient["patient_name"], "age_years": patient["age_years"],
              "sex": patient["sex"], "patient_info_text": patient_text, "report_date": date_text,
              "report_date_iso": ocr.parse_report_date(date_text) if date_text else None,
              "lab_comment": report["lab_comment"]["text"].iloc[0] if len(report["lab_comment"]) else ""}
    report_checks = [c for c in REPORT_CLASSES if len(report[c]) and bool(report[c]["flagged"].iloc[0])]
    if not len(report["patient_info"]):
        report_checks.append("patient_info missing")
    elif not patient["parsed"]:
        report_checks.append("patient_info")
    rows = []
    in_rows = fields[fields["row"].notna()]
    for row, part in in_rows.groupby("row", sort=True):
        cells = {c: part.loc[part["class_name"] == c, "text"].iloc[0] if (part["class_name"] == c).any() else ""
                 for c in ["test_name"] + ROW_CLASSES}
        kind = part["row_kind"].iloc[0]
        checks = [c for c in ["test_name"] + ROW_CLASSES
                  if (part["class_name"] == c).any() and bool(part.loc[part["class_name"] == c, "flagged"].iloc[0])]
        checks += [f"{c} missing" for c in ["test_name"] + ROW_CLASSES if not cells[c] and not (part["class_name"] == c).any()]
        cut = []
        if "note" in part.columns:
            cut = [c for c in ["test_name"] + ROW_CLASSES
                   if (part.loc[part["class_name"] == c, "note"].fillna("") != "").any()]
        rows.append({**common, "row": int(row), "row_kind": kind, **cells,
                     "needs_check": "; ".join(dict.fromkeys(report_checks + checks)), "cut_at_edge": "; ".join(cut)})
    return pd.DataFrame(rows, columns=TEST_COLUMNS)


def write_csv(table, path):
    """CSV in UTF-8 with a byte-order mark, so that Excel shows µ correctly."""
    table.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def draw_boxes(image, fields):
    """Copy of the photo with every box and its row number."""
    picture = image.copy()
    colours = {"test": (0, 140, 0), "orphan": (0, 0, 220)}
    for r in fields.itertuples():
        colour = colours.get(r.row_kind, (200, 120, 0))
        p1, p2 = (int(r.x1), int(r.y1)), (int(round(r.x2)), int(round(r.y2)))
        cv2.rectangle(picture, p1, p2, colour, 1)
        label = f"{r.class_name}" + (f" r{int(r.row)}" if pd.notna(r.row) else "")
        cv2.putText(picture, label, (p1[0], max(8, p1[1] - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, colour, 1)
    return picture


# ---------------------------------------------------------------- the whole reader

TESSDATA_BEST_URL = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/eng.traineddata"


def model_folders(repo_dir, best_dir):
    """Where each OCR model name of the settings lives: the English model installed with Tesseract, the
    tessdata_best English model (Apache-2.0) in best_dir, and the fine-tuned model in model/ocr."""
    return {"apt": (None, "eng"), "best": (str(best_dir), "eng"), "final": (str(Path(repo_dir) / "model" / "ocr"), "lab")}


def load_reader(repo_dir, best_dir, work_dir=None):
    """The reader of this project from its saved records. model/detector.pt must have the SHA-256 recorded in
    model/detector_record.json and the OCR model file the SHA-256 recorded in results/ocr/ocr_settings.json; the
    tessdata_best English model is downloaded to best_dir when it is needed and missing."""
    import json
    import urllib.request

    repo = Path(repo_dir)
    record = json.loads((repo / "model" / "detector_record.json").read_text(encoding="utf-8"))
    weights = repo / "model" / "detector.pt"
    if ocr.file_sha256(weights) != record["weights_sha256"]:
        raise RuntimeError("model/detector.pt differs from the weights recorded in model/detector_record.json")
    settings = json.loads((repo / "results" / "ocr" / "ocr_settings.json").read_text(encoding="utf-8"))
    models = model_folders(repo, best_dir)
    name = settings["settings"]["model"]
    if name == "best" and not (Path(best_dir) / "eng.traineddata").is_file():
        Path(best_dir).mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TESSDATA_BEST_URL, Path(best_dir) / "eng.traineddata")
    found = ocr.file_sha256(ocr.model_file(models, name))
    if found != settings["model"]["sha256"]:
        raise RuntimeError(f"The OCR model file differs from the one recorded in ocr_settings.json ({found[:16]}...)")
    return Reader(weights, record, settings, models, work_dir, known_text.KnownText.load(repo))


class Reader:
    """Detector, OCR settings and models, loaded once. `models` maps the model names that the OCR settings may
    use to (tessdata folder or None, language); `detector_record` and `ocr_settings` are the saved records."""

    def __init__(self, detector_weights, detector_record, ocr_settings, models, work_dir=None, known=None):
        from ultralytics import YOLO

        self.model = YOLO(str(detector_weights))
        self.threshold = float(detector_record["threshold"])
        self.imgsz = int(detector_record["imgsz"])
        self.settings = ocr_settings["settings"]
        self.cutoff = ocr_settings["confidence_cutoff"]
        self.models = models
        self.work_dir = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="lab_report_ocr_"))
        self.known = known

    def detect(self, image_path):
        raw = detector.predictions_table(self.model.predict(str(image_path), imgsz=self.imgsz, conf=self.threshold,
                                                            rect=False, verbose=False))
        kept = detector.keep_one_per_image(raw[raw["confidence"] >= self.threshold]).reset_index(drop=True)
        stem = Path(image_path).stem
        return kept.assign(box_id=[f"{stem}-{i:03d}" for i in range(len(kept))])

    def read(self, image_path, boxes):
        """Read every box of one photo. Each call reads afresh into a temporary folder, so the timings are real."""
        image_path = Path(image_path)
        with tempfile.TemporaryDirectory() as fresh:
            reads = ocr.cached_reads(boxes.assign(image=image_path.name), image_path.parent, self.settings, self.models,
                                     Path(fresh) / "reads", self.work_dir / "whitelists", processes=1)
        reads = reads.rename(columns={"text": "raw_text", "confidence": "ocr_confidence"})
        fields = boxes.rename(columns={"confidence": "detector_confidence"}).merge(reads, on="box_id", validate="one_to_one")
        fields["text"] = [ocr.apply_rules(t, c, self.settings.get("rules", [])) for t, c in zip(fields["raw_text"], fields["class_name"])]
        fields["flagged"] = fields["ocr_confidence"] <= self.cutoff if self.cutoff is not None else False
        fields["second_reads"] = self.second_reads(image_path, fields)
        return fields

    def second_reads(self, image_path, fields):
        """Two more readings of every value, report date and patient line box with other crop settings
        (known_text.SECOND_READS). Such a field is shown without a check mark only when all three readings agree;
        none of them has a list of known texts."""
        image = cv2.imread(str(image_path))
        whitelists = ocr.write_whitelist_configs(self.work_dir / "whitelists")
        model = self.models[self.settings["model"]]
        out = []
        for r in fields.itertuples():
            if r.class_name not in known_text.SECOND_READ_CLASSES:
                out.append("")
                continue
            whitelist = whitelists.get(r.class_name) if r.class_name in self.settings.get("whitelist_classes", []) else None
            reads = []
            for setting in known_text.SECOND_READS:
                crop = ocr.prepare_crop(image, (r.x1, r.y1, r.x2, r.y2), setting["scale"], setting["blur"], "otsu", 0, 10)
                text, _, _ = ocr.read_crop(crop, setting["psm"], model=model,
                                           whitelist_config=str(whitelist) if whitelist else None)
                reads.append(ocr.apply_rules(text, r.class_name, self.settings.get("rules", [])))
            out.append(" | ".join(" ".join(str(t).split()) for t in reads))
        return out

    def __call__(self, image_path, out_dir=None):
        """Read one photo. Returns the tests table, the fields table, the timings and, with out_dir, the paths of
        <name>_tests.csv, <name>_fields.csv and <name>_boxes.jpg."""
        image_path = Path(image_path)
        times, start = {}, time.perf_counter()
        boxes = self.detect(image_path)
        times["detection"] = time.perf_counter() - start
        start = time.perf_counter()
        fields = self.read(image_path, boxes)
        times["crop_preparation_and_ocr"] = time.perf_counter() - start
        start = time.perf_counter()
        grouped, geometry = group_rows(fields[["box_id", "class_name", "x1", "y1", "x2", "y2"]])
        fields = fields.merge(grouped[["box_id", "row", "row_kind", "corrected_y", "distance"]], on="box_id", how="left")
        times["grouping_and_tables"] = time.perf_counter() - start
        start = time.perf_counter()
        height, width = cv2.imread(str(image_path)).shape[:2]
        if self.known is not None:
            fields = self.known.check(fields, width, height)
        else:
            fields = fields.assign(ocr_text=fields["text"], reading=None, known_full_text=None, note="", reason="",
                                   readings_agree=None)
        if "second_reads" not in fields.columns:
            fields["second_reads"] = ""
        times["known_text_check"] = time.perf_counter() - start
        start = time.perf_counter()
        tests = tests_table(image_path.name, fields)
        fields = fields.assign(image=image_path.name)[FIELD_COLUMNS]
        times["grouping_and_tables"] += time.perf_counter() - start
        files = {}
        if out_dir:
            start = time.perf_counter()
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            files["tests"] = write_csv(tests, out / f"{image_path.stem}_tests.csv")
            files["fields"] = write_csv(fields, out / f"{image_path.stem}_fields.csv")
            files["boxes"] = out / f"{image_path.stem}_boxes.jpg"
            cv2.imwrite(str(files["boxes"]), draw_boxes(cv2.imread(str(image_path)), fields))
            times["writing"] = time.perf_counter() - start
        times["total"] = sum(times.values())
        return {"tests": tests, "fields": fields, "geometry": geometry, "times": times, "files": files}
