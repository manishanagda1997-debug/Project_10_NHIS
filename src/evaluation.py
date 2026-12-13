"""End-to-end scoring of the reader against the labels.

The rules are fixed before any run:

1. Detection accounting: predicted boxes are matched to the labelled boxes with the matching of src/detector.py
   (rule 3 there). A labelled field is found when a box of its own class matches it (found or loose); missed and
   wrong-class fields are counted separately, and so are extra and duplicate boxes.
2. Text is compared after whitespace normalisation only (ocr.normalise_whitespace).
3. End-to-end CER: a found field is scored on its final text; a missed or wrong-class field counts its whole label
   as errors. The macro CER is the mean over the classes with labelled fields.
4. Association: a found value, unit, reference_range or technology field is correctly associated when its
   predicted row is the predicted row of the box that found the test name of the same labelled test row. Fields
   whose test name was not found are not part of association; they are counted under recovery.
5. Recovery of each labelled test row: complete when the test name and all four fields are found and sit in one
   predicted test row; orphan recovery when the test name is not found and the found fields sit together in one
   orphan row; lost when nothing of the row is found; partial otherwise.
6. Cells: each labelled test row is compared cell by cell (exact match) with the table row that holds the box that
   found its test name; a labelled row without such a table row has every cell wrong. Patient name, age and sex,
   the ISO report date and the lab comment are scored once per photo.
"""

import pandas as pd

from src import detector, ocr
from src.detector import CLASSES

ROW_CLASSES = ["value", "unit", "reference_range", "technology"]
CELL_COLUMNS = ["test_name"] + ROW_CLASSES


LABEL_COLUMNS = ["annotation_id", "image", "field_id", "class_name", "test_row_id", "x1", "y1", "x2", "y2", "raw_text",
                 "box_status", "transcription_status"]


def check_label_schema(annotations):
    """annotations.csv must have the columns of the labelling guide; image, annotation_id and field_id are never
    empty, annotation_id is unique, and field_id (for example P1-T01-unit) appears once per photo."""
    missing = [c for c in LABEL_COLUMNS if c not in annotations.columns]
    if missing:
        raise ValueError(f"annotations.csv lacks the columns {missing}")
    empty = [c for c in ["image", "annotation_id", "field_id"]
             if annotations[c].isna().any() or (annotations[c].astype(str).str.strip() == "").any()]
    if empty:
        raise ValueError(f"annotations.csv has empty values in {empty}")
    if not annotations["annotation_id"].is_unique:
        raise ValueError("annotation_id is not unique in annotations.csv")
    if annotations.duplicated(["image", "field_id"]).any():
        raise ValueError("a field_id appears twice in one photo in annotations.csv")


def truth_tables(annotations):
    """The labelled fields (one row per labelled box) and the labelled tests table (one row per test row, with
    the report fields of its photo), built from annotations.csv after its schema is checked. Only boxed fields
    with certain text count."""
    check_label_schema(annotations)
    boxed = annotations[annotations["x1"].notna() & (annotations["box_status"] != "uncertain")
                        & (annotations["transcription_status"] == "certain")]
    fields = boxed[["annotation_id", "image", "field_id", "class_name", "test_row_id", "x1", "y1", "x2", "y2", "raw_text"]].rename(
        columns={"raw_text": "truth"}).reset_index(drop=True)
    fields = fields.astype({c: float for c in ["x1", "y1", "x2", "y2"]})
    rows = []
    for image, part in fields.groupby("image", sort=True):
        report = {c: part.loc[part["class_name"] == c, "truth"] for c in ["patient_info", "report_date", "lab_comment"]}
        patient_text = report["patient_info"].iloc[0] if len(report["patient_info"]) else ""
        patient = ocr.parse_patient_info(patient_text)
        date = report["report_date"].iloc[0] if len(report["report_date"]) else ""
        common = {"image": image, "patient_name": patient["patient_name"], "age_years": patient["age_years"],
                  "sex": patient["sex"], "patient_info_text": patient_text, "report_date": date,
                  "report_date_iso": ocr.parse_report_date(date) if date else None,
                  "lab_comment": report["lab_comment"].iloc[0] if len(report["lab_comment"]) else ""}
        for row_id, row in part[part["test_row_id"].notna()].groupby("test_row_id", sort=True):
            cells = {c: row.loc[row["class_name"] == c, "truth"].iloc[0] if (row["class_name"] == c).any() else ""
                     for c in CELL_COLUMNS}
            rows.append({**common, "test_row_id": row_id, **cells})
    return fields, pd.DataFrame(rows)


def match_fields(truth_fields, predicted):
    """Labelled fields with their detection outcome and the box_id of the matching box, and the predicted boxes
    with their outcome. `predicted` needs box_id, image, class_name, detector_confidence and the corners."""
    boxes = predicted.rename(columns={"detector_confidence": "confidence"})
    truth_table, prediction_table = detector.match_all(truth_fields, boxes, 0.0)
    ids = []
    for r in truth_table.itertuples():
        if r.prediction >= 0:
            image_boxes = prediction_table[prediction_table["image"] == r.image].reset_index(drop=True)
            ids.append(image_boxes.loc[int(r.prediction), "box_id"])
        else:
            ids.append(None)
    return truth_table.assign(box_id=ids), prediction_table


def field_scores(matched, predicted):
    """End-to-end text score of every labelled field (rule 3)."""
    texts = predicted.set_index("box_id")["text"]
    found = matched["outcome"].isin(["found", "loose"])
    read = [texts.get(b, "") if f else "" for b, f in zip(matched["box_id"], found)]
    scored = ocr.score_reads(matched.assign(text=read))
    scored.loc[~found, "edits"] = scored.loc[~found, "length"]
    scored.loc[~found, ["exact", "exact_ignoring_spaces"]] = False
    return scored


def association_and_recovery(matched, predicted):
    """Association accuracy (rule 4) and the recovery of every labelled test row (rule 5)."""
    rows = predicted.set_index("box_id")[["row", "row_kind"]]
    found = matched[matched["outcome"].isin(["found", "loose"]) & matched["test_row_id"].notna()].copy()
    found["row"] = found["box_id"].map(rows["row"])
    found["row_kind"] = found["box_id"].map(rows["row_kind"])
    names = found[found["class_name"] == "test_name"].set_index(["image", "test_row_id"])["row"]
    association = []
    for r in found[found["class_name"].isin(ROW_CLASSES)].itertuples():
        anchor = names.get((r.image, r.test_row_id))
        if anchor is not None and not pd.isna(anchor):
            association.append({"image": r.image, "test_row_id": r.test_row_id, "class_name": r.class_name,
                                "correct": bool(r.row_kind == "test" and r.row == anchor)})
    recovery = []
    labelled = matched[matched["test_row_id"].notna()]
    for (image, row_id), part in labelled.groupby(["image", "test_row_id"], sort=True):
        got = found[(found["image"] == image) & (found["test_row_id"] == row_id)]
        name_found = (got["class_name"] == "test_name").any()
        kinds, rows_used = set(got["row_kind"].dropna()), set(got["row"].dropna())
        if not len(got):
            status = "lost"
        elif name_found and len(got) == len(part) and kinds == {"test"} and len(rows_used) == 1:
            status = "complete"
        elif not name_found and kinds == {"orphan"} and len(rows_used) == 1:
            status = "orphan recovery"
        else:
            status = "partial"
        recovery.append({"image": image, "test_row_id": row_id, "fields": len(part), "found": len(got), "status": status})
    return pd.DataFrame(association, columns=["image", "test_row_id", "class_name", "correct"]), pd.DataFrame(recovery)


def cell_scores(truth_tests, predicted_tests, matched, predicted):
    """Cell-by-cell comparison of every labelled test row (rule 6), and the per-photo report fields."""
    rows = predicted.set_index("box_id")["row"]
    names = matched[(matched["class_name"] == "test_name") & matched["outcome"].isin(["found", "loose"])]
    table_row = {(r.image, r.test_row_id): rows.get(r.box_id) for r in names.itertuples()}
    cells = []
    for t in truth_tests.itertuples():
        row = table_row.get((t.image, t.test_row_id))
        p = predicted_tests[(predicted_tests["image"] == t.image) & (predicted_tests["row"] == row)] if row is not None else []
        for c in CELL_COLUMNS:
            want = ocr.normalise_whitespace(getattr(t, c))
            got = ocr.normalise_whitespace(p[c].iloc[0]) if len(p) else None
            cells.append({"image": t.image, "test_row_id": t.test_row_id, "column": c, "correct": got == want})
    report = []
    for image, t in truth_tests.groupby("image"):
        t0, p = t.iloc[0], predicted_tests[predicted_tests["image"] == image]
        for c in ["patient_name", "age_years", "sex", "report_date_iso", "lab_comment"]:
            want = t0[c]
            if _empty(want):
                continue
            got = p[c].iloc[0] if len(p) else None
            report.append({"image": image, "field": c, "correct": _same(got, want)})
    return pd.DataFrame(cells), pd.DataFrame(report, columns=["image", "field", "correct"])


def _empty(value):
    return value is None or (isinstance(value, float) and pd.isna(value)) or (isinstance(value, str) and not value.strip())


def _same(got, want):
    """Equal after whitespace normalisation; numbers are compared as numbers (25 equals 25.0)."""
    if _empty(got):
        return False
    try:
        return float(got) == float(want)
    except (TypeError, ValueError):
        return ocr.normalise_whitespace(str(got)) == ocr.normalise_whitespace(str(want))


def detection_counts(matched, prediction_table):
    """Labelled fields by outcome and predicted boxes by outcome, per class."""
    labelled = pd.crosstab(matched["class_name"], matched["outcome"]).reindex(CLASSES).fillna(0).astype(int)
    boxes = pd.crosstab(prediction_table["class_name"], prediction_table["outcome"]).reindex(CLASSES).fillna(0).astype(int)
    return labelled, boxes


def reading_status_table(scored, predicted):
    """How often a field with each reading mark of src/known_text.py is exactly right: one row per mark with the
    fields, the exactly right ones and their share. `scored` comes from field_scores, `predicted` holds box_id and
    reading. Fields the detector missed have no mark and are left out."""
    if "reading" not in predicted.columns:
        return pd.DataFrame(columns=["reading", "fields", "exactly_right", "share"])
    marks = predicted.set_index("box_id")["reading"]
    found = scored[scored["box_id"].notna()].copy()
    found["reading"] = [marks.get(b) for b in found["box_id"]]
    table = found.groupby("reading")["exact"].agg(fields="size", exactly_right="sum").reset_index()
    table["share"] = table["exactly_right"] / table["fields"]
    return table.astype({"exactly_right": int})
