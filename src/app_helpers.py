"""The parts of the Streamlit app (app.py) that do not draw the page: model checks, upload checks, reading one
upload, the editable tables and the downloads.

The rules are fixed:

1. The app reads only with the models in their recorded versions: model/detector.pt, model/detector_record.json,
   results/ocr/ocr_settings.json and the OCR model file named there. It never downloads a model; when one is
   missing, setup_app.py downloads it once and checks its SHA-256.
2. Ultralytics' usage events are switched off (settings["sync"] = False) before the detector is loaded.
3. An upload is accepted when its first bytes are those of a JPEG or PNG file, it has at most MAX_BYTES bytes,
   OpenCV decodes it, and neither side is longer than MAX_SIDE pixels.
4. An accepted upload is written with its original bytes to a temporary folder, under a name the app chooses
   (upload_<number>.jpg or .png); the uploaded file name is never used as a path. The folder is deleted when the
   reading ends, also when the reading fails.
5. One lock is held around the whole reading of a photo, from detection to the finished tables.
6. Each upload keeps the number it got when it arrived. Both downloads have the upload number and the uploaded
   file name.
7. The tests download holds the final values and, in edited_cells, every cell whose final value differs from the
   reader's value; a cell that is not changed keeps the reader's text exactly. needs_check keeps the reader's flags.
   The fields download is the reader's evidence, unchanged.
8. Values are compared after trimming spaces. Empty values (None, NaN and "") are equal, and numbers are compared
   as numbers, so 25 and 25.0 are the same value.
9. Each photo is read and shown on its own, and nothing is joined across photos, even when photos may belong to
   one report. A detail the reader does not find shows as "Not found" on the screen only; the downloads keep it
   empty. A detail that is in a patient line the reader cannot split shows as "Not split from the patient
   line", next to the line as read. A photo that fails shows "Reading failed" and gets no results.
10. Cells to check count distinct cells: a report detail once per upload, a test cell once per row. Report
   details and test cells are counted apart.
11. The ZIP download names its files by upload number only (tests_upload_001.csv), never by the uploaded file
   name, and holds photo_status.csv, so a failed photo stays listed.
"""

import io
import json
import re
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import ocr, pipeline
from src.utils import file_sha256

MAX_BYTES = 20 * 1024 * 1024
MAX_SIDE = 6000
SIGNATURES = {b"\xff\xd8\xff": ".jpg", b"\x89PNG\r\n\x1a\n": ".png"}
REPORT_COLUMNS = ["patient_name", "age_years", "sex", "report_date", "report_date_iso", "lab_comment"]
ROW_COLUMNS = ["test_name", "value", "unit", "reference_range", "technology"]
REPORT_CHECKS = {"patient_info", "patient_info missing", "report_date", "lab_comment"}
CHECK_COLUMNS = {"patient_info": ["patient_name", "age_years", "sex", "patient_info_text"],
                 "patient_info missing": ["patient_name", "age_years", "sex", "patient_info_text"],
                 "report_date": ["report_date", "report_date_iso"], "lab_comment": ["lab_comment"]}
NO_ROWS = "no test rows"
CHECK_FILL, CHECK_TEXT = "#fde68a", "#1f2937"


class UploadError(ValueError):
    """An upload that the app does not read (rule 3)."""


# ---------------------------------------------------------------- models

def ocr_model_path(repo_dir, best_dir):
    """The OCR model file that results/ocr/ocr_settings.json names, and the SHA-256 recorded for it."""
    settings = json.loads((Path(repo_dir) / "results" / "ocr" / "ocr_settings.json").read_text(encoding="utf-8"))
    models = pipeline.model_folders(repo_dir, best_dir)
    return Path(ocr.model_file(models, settings["settings"]["model"])), settings["model"]["sha256"]


def model_problems(repo_dir, best_dir):
    """What stops the app from reading: missing records, a missing OCR model or a file that differs from its record."""
    repo = Path(repo_dir)
    needed = [repo / "model" / "detector.pt", repo / "model" / "detector_record.json", repo / "results" / "ocr" / "ocr_settings.json",
              repo / "data" / "known_text.json"]
    missing = [str(p.relative_to(repo)) for p in needed if not p.is_file()]
    if missing:
        return [f"{name} is missing" for name in missing]
    problems = []
    record = json.loads((repo / "model" / "detector_record.json").read_text(encoding="utf-8"))
    if file_sha256(repo / "model" / "detector.pt") != record["weights_sha256"]:
        problems.append("model/detector.pt differs from the weights recorded in model/detector_record.json")
    model, want = ocr_model_path(repo, best_dir)
    if not model.is_file():
        problems.append(f"The OCR model {model.name} is not in {model.parent}; run python setup_app.py once")
    elif file_sha256(model) != want:
        problems.append(f"The OCR model {model} differs from the one recorded in results/ocr/ocr_settings.json")
    return problems


def model_hashes(repo_dir, best_dir):
    """Full SHA-256 of every file the reader is built from: the models and their records, the known-text lists and
    the reader code. It is the cache key of the loaded reader, so a changed list or rule loads a new reader. A file
    that does not exist hashes as "missing"."""
    repo = Path(repo_dir)
    model, _ = ocr_model_path(repo, best_dir)
    files = {"model/detector.pt": repo / "model" / "detector.pt",
             "model/detector_record.json": repo / "model" / "detector_record.json",
             "results/ocr/ocr_settings.json": repo / "results" / "ocr" / "ocr_settings.json", "ocr_model": model,
             "data/known_text.json": repo / "data" / "known_text.json"}
    files.update({f"src/{n}.py": repo / "src" / f"{n}.py" for n in ["known_text", "pipeline", "ocr", "detector"]})
    return {name: file_sha256(path) if Path(path).is_file() else "missing" for name, path in files.items()}


def load_checked_reader(repo_dir, best_dir, hashes):
    """The reader, after a check that the files still have the hashes of the cache key and that no model is
    missing, so that pipeline.load_reader never downloads anything here."""
    problems = model_problems(repo_dir, best_dir)
    if problems:
        raise RuntimeError("; ".join(problems))
    if model_hashes(repo_dir, best_dir) != dict(hashes):
        raise RuntimeError("A model or record changed while the reader was being loaded")
    return pipeline.load_reader(repo_dir, best_dir)


def disable_telemetry():
    """Switch off Ultralytics' usage events (rule 2) and return the setting as read back. Ultralytics keeps the
    setting in its settings file, so it stays off for other uses of Ultralytics on the same computer."""
    from ultralytics import settings

    settings.update({"sync": False})
    return settings["sync"]


def events_enabled():
    """Whether Ultralytics' event sender is on; None when Ultralytics has not created it yet (it is created when
    the first prediction starts, after disable_telemetry)."""
    import sys

    module = sys.modules.get("ultralytics.utils.events")
    return None if module is None else bool(module.events.enabled)


def tesseract_note(repo_dir):
    """A warning when the installed Tesseract differs from the version recorded with the OCR settings."""
    import pytesseract

    settings = json.loads((Path(repo_dir) / "results" / "ocr" / "ocr_settings.json").read_text(encoding="utf-8"))
    recorded, installed = settings["versions"]["tesseract"], str(pytesseract.get_tesseract_version())
    if installed != recorded:
        return (f"Tesseract {installed} is installed, but the reader was measured with Tesseract {recorded}. "
                "The text it reads can differ from the measured results.")
    return None


def reader_self_test(best_dir, folder, model=None):
    """Read a small made-up picture of "AB 12.5" with the tessdata_best model and the value whitelist, the way the
    app reads a value box. Returns a problem, or None when the text read is exactly "12.5"."""
    image = np.full((90, 360), 255, np.uint8)
    cv2.putText(image, "AB 12.5", (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 0, 4)
    whitelist = ocr.write_whitelist_configs(folder)["value"]
    try:
        text, _, _ = ocr.read_crop(image, 7, model=model or (str(best_dir), "eng"), whitelist_config=str(whitelist))
    except Exception as error:  # the model or the whitelist file cannot be opened
        return f"Tesseract cannot read with the OCR model ({type(error).__name__}: {error})"
    if " ".join(text.split()) != "12.5":
        return f'The test read gives "{text}" instead of "12.5", so the model or the value whitelist is not in use'
    return None


# ---------------------------------------------------------------- uploads

def safe_name(name):
    """The uploaded file name for display and the downloads: the last part of the name only, without control
    characters, at most 120 characters. It is never used as a path."""
    name = re.sub(r"[\x00-\x1f\x7f]", "", str(name).replace("\\", "/").split("/")[-1]).strip()
    return name[:120] or "unnamed"


def check_upload(data):
    """The file type (".jpg" or ".png") of an acceptable upload (rule 3); UploadError otherwise."""
    if len(data) > MAX_BYTES:
        raise UploadError(f"is larger than {MAX_BYTES // (1024 * 1024)} MB")
    suffix = next((s for sig, s in SIGNATURES.items() if data.startswith(sig)), None)
    if suffix is None:
        raise UploadError("is not a JPEG or PNG image")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise UploadError("could not be decoded as an image")
    if max(image.shape[:2]) > MAX_SIDE:
        raise UploadError(f"is larger than {MAX_SIDE} pixels on a side")
    return suffix


def read_upload(data, number, reader, lock):
    """Read one upload (rules 3 to 5): the tests table, the fields table, the box picture as JPEG bytes and the
    timings. The tables name the photo upload_<number> until combine() puts the uploaded name back."""
    suffix = check_upload(data)
    with tempfile.TemporaryDirectory(prefix="lab_report_app_") as folder:
        path = Path(folder) / f"upload_{number:03d}{suffix}"
        path.write_bytes(data)
        with lock:
            result = reader(path)
        picture = pipeline.draw_boxes(cv2.imread(str(path)), result["fields"])
    ok, jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {"tests": result["tests"], "fields": result["fields"], "picture": jpeg.tobytes() if ok else None,
            "times": result["times"]}


# ---------------------------------------------------------------- tables

def report_details(fields):
    """Patient name, age, sex, report date and lab comment of one photo from its fields table, and the report
    checks, by the rules of pipeline.tests_table, so that a photo without test rows keeps its details too."""
    report = {c: fields[fields["class_name"] == c] for c in pipeline.REPORT_CLASSES}
    patient_text = report["patient_info"]["text"].iloc[0] if len(report["patient_info"]) else ""
    patient = ocr.parse_patient_info(patient_text) if patient_text else {"patient_name": None, "age_years": None,
                                                                          "sex": None, "parsed": False}
    date_text = report["report_date"]["text"].iloc[0] if len(report["report_date"]) else ""
    details = {"patient_name": patient["patient_name"], "age_years": patient["age_years"], "sex": patient["sex"],
               "patient_info_text": patient_text, "report_date": date_text,
               "report_date_iso": ocr.parse_report_date(date_text) if date_text else None,
               "lab_comment": report["lab_comment"]["text"].iloc[0] if len(report["lab_comment"]) else ""}
    checks = [c for c in pipeline.REPORT_CLASSES if len(report[c]) and bool(report[c]["flagged"].iloc[0])]
    if not len(report["patient_info"]):
        checks.append("patient_info missing")
    elif not patient["parsed"]:
        checks.append("patient_info")
    return details, list(dict.fromkeys(checks))


def split_checks(needs_check):
    """needs_check of a tests row split into the report checks and the row checks."""
    items = [i for i in str(needs_check or "").split("; ") if i]
    return [i for i in items if i in REPORT_CHECKS], [i for i in items if i not in REPORT_CHECKS]


def check_columns(needs_check):
    """The table columns that the items of a needs_check value point at."""
    columns = []
    for item in [i for i in str(needs_check or "").split("; ") if i]:
        columns += CHECK_COLUMNS.get(item, [item.removesuffix(" missing")])
    return list(dict.fromkeys(columns))


def as_text(value):
    """A cell value as text for the editors: empty for None and NaN, 25 for 25.0."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def same_value(a, b):
    """Rule 8."""
    a, b = as_text(a).strip(), as_text(b).strip()
    if a == b:
        return True
    try:
        return float(a) == float(b)
    except ValueError:
        return False


def final_value(original, edited):
    """The value for the download: the reader's text when the cell is unchanged (rule 8), the edit otherwise."""
    return as_text(original) if same_value(original, edited) else as_text(edited)


def edit_tables(uploads):
    """The two editors' tables for {number: upload}: report details (one row per upload, with the raw patient text
    as evidence) and tests (one row per test row). Each table's needs_check holds only its own checks; the tests
    download joins them again (final_tests). Every value is text, so the editors treat all cells alike."""
    reports, rows = [], []
    for number, upload in sorted(uploads.items()):
        details, checks = report_details(upload["fields"])
        reports.append({"upload": number, "image": upload["name"], "patient_info_text": as_text(details["patient_info_text"]),
                        **{c: as_text(details[c]) for c in REPORT_COLUMNS}, "needs_check": "; ".join(checks)})
        for r in upload["tests"].itertuples():
            _, row_checks = split_checks(r.needs_check)
            rows.append({"upload": number, "image": upload["name"], "row": int(r.row), "row_kind": r.row_kind,
                         **{c: as_text(getattr(r, c)) for c in ROW_COLUMNS}, "needs_check": "; ".join(row_checks),
                         "cut_at_edge": as_text(getattr(r, "cut_at_edge", ""))})
    return (pd.DataFrame(reports, columns=["upload", "image", "patient_info_text", *REPORT_COLUMNS, "needs_check"]),
            pd.DataFrame(rows, columns=["upload", "image", "row", "row_kind", *ROW_COLUMNS, "needs_check", "cut_at_edge"]))


def final_tests(uploads, edited_report, edited_tests):
    """The tests download (rule 7): the columns of Custom_OCR.py's tests file with the upload number first and
    edited_cells last. needs_check of every row is the reader's own value from its tests table, which holds the
    report checks of the photo followed by the checks of the row. A photo without test rows has one line with its
    report details, row_kind "none", and its report checks followed by "no test rows" in needs_check."""
    report = edited_report.set_index("upload")
    tests = edited_tests.set_index(["upload", "row"])
    lines = []
    for number, upload in sorted(uploads.items()):
        details, checks = report_details(upload["fields"])
        final_report = {c: final_value(details[c], report.loc[number, c]) for c in REPORT_COLUMNS}
        report_edits = [c for c in REPORT_COLUMNS if not same_value(details[c], final_report[c])]
        common = {"upload": number, "image": upload["name"], **final_report, "patient_info_text": details["patient_info_text"]}
        if not len(upload["tests"]):
            lines.append({**common, "row": None, "row_kind": "none", **{c: "" for c in ROW_COLUMNS},
                          "needs_check": "; ".join(checks + [NO_ROWS]), "cut_at_edge": "",
                          "edited_cells": "; ".join(report_edits)})
        for r in upload["tests"].itertuples():
            final_row = {c: final_value(getattr(r, c), tests.loc[(number, int(r.row)), c]) for c in ROW_COLUMNS}
            row_edits = [c for c in ROW_COLUMNS if not same_value(getattr(r, c), final_row[c])]
            lines.append({**common, "row": int(r.row), "row_kind": r.row_kind, **final_row, "needs_check": r.needs_check,
                          "cut_at_edge": as_text(getattr(r, "cut_at_edge", "")),
                          "edited_cells": "; ".join(report_edits + row_edits)})
    columns = ["upload"] + pipeline.TEST_COLUMNS + ["edited_cells"]
    return pd.DataFrame(lines, columns=columns).astype({"row": "Int64"})


def combined_fields(uploads):
    """The fields download: the reader's evidence of every upload, unchanged, with the upload number and the
    uploaded file name."""
    parts = [upload["fields"].assign(image=upload["name"]).assign(upload=number)
             for number, upload in sorted(uploads.items())]
    if not parts:
        return pd.DataFrame(columns=["upload"] + pipeline.FIELD_COLUMNS)
    table = pd.concat(parts, ignore_index=True)
    return table[["upload"] + pipeline.FIELD_COLUMNS]


def edited_cell_count(final):
    """Cells changed in a tests download: a report detail counts once per upload, a test cell once per row."""
    cells = set()
    for r in final.itertuples():
        for column in [c for c in str(r.edited_cells).split("; ") if c]:
            cells.add((r.upload, None if column in REPORT_COLUMNS else r.row, column))
    return len(cells)


def csv_bytes(table):
    """A table as CSV bytes in UTF-8 with a byte-order mark, so that Excel shows µ correctly."""
    return table.to_csv(index=False).encode("utf-8-sig")


def check_view(tests):
    """A read-only copy of an editor table for the screen, with no cell colouring (a coloured background hid the
    text in the dark theme). The first column, cells_to_check, names the cells of that row the reader asks to check,
    as plain text."""
    view = tests.copy()
    view.insert(0, "cells_to_check", [", ".join(c for c in check_columns(v) if c in tests.columns and c != "patient_info_text")
                                      for v in tests["needs_check"]])
    return view


# ---------------------------------------------------------------- overview and photo views

NOT_FOUND = "Not found"
NOT_SPLIT = "Not split from the patient line"
PATIENT_DETAILS = ["patient_name", "age_years", "sex"]
DETAIL_LABELS = {"patient_name": "Patient name", "age_years": "Age (years)", "sex": "Sex", "report_date": "Report date",
                 "report_date_iso": "Report date (ISO)", "lab_comment": "Lab comment"}
EVIDENCE_COLUMNS = ["class_name", "row", "ocr_text", "text", "reading", "reason", "readings_agree", "note",
                    "known_full_text", "raw_text", "ocr_confidence", "detector_confidence", "box_id"]
EVIDENCE_LABELS = {"class_name": "Field", "row": "Row", "ocr_text": "Original reading", "text": "Final reading",
                   "reading": "Review status", "reason": "Reason", "readings_agree": "Three readings agree",
                   "note": "Note", "known_full_text": "Full known text", "raw_text": "Raw OCR text",
                   "ocr_confidence": "OCR confidence", "detector_confidence": "Detector confidence", "box_id": "Box"}
STATUS_COLUMNS = ["upload", "image", "status", "test_rows", "report_cells_to_check", "test_cells_to_check",
                  "seconds", "message"]


def table_cells_to_check(table, keys):
    """Distinct editable cells named by needs_check in an editor table (rule 10); `keys` name a row of the table.
    The raw patient text is evidence, not a cell to correct, so it is not counted."""
    cells = set()
    for _, r in table.iterrows():
        for column in check_columns(r["needs_check"]):
            if column in table.columns and column in REPORT_COLUMNS + ROW_COLUMNS:
                cells.add((*(r[k] for k in keys), column))
    return len(cells)


def photo_status(uploads, errors):
    """One line per upload, read or failed (rules 9 and 10). `errors` is {number: {"name", "message"}}."""
    lines = []
    for number, upload in uploads.items():
        report, tests = edit_tables({number: upload})
        report_cells, test_cells = table_cells_to_check(report, ["upload"]), table_cells_to_check(tests, ["upload", "row"])
        lines.append({"upload": number, "image": upload["name"],
                      "status": "Read, needs checking" if report_cells + test_cells else "Read, nothing flagged",
                      "test_rows": len(upload["tests"]), "report_cells_to_check": report_cells,
                      "test_cells_to_check": test_cells, "seconds": round(float(upload["times"]["total"]), 1),
                      "message": ""})
    for number, error in errors.items():
        lines.append({"upload": number, "image": error["name"], "status": "Reading failed", "test_rows": None,
                      "report_cells_to_check": None, "test_cells_to_check": None, "seconds": None,
                      "message": error["message"]})
    table = pd.DataFrame(lines, columns=STATUS_COLUMNS).sort_values("upload", ignore_index=True)
    return table.astype({c: "Int64" for c in ["upload", "test_rows", "report_cells_to_check", "test_cells_to_check"]})


def status_view(status):
    """The status table for the screen: plain column names, and empty cells instead of missing numbers."""
    view = status.astype(object).where(status.notna(), "")
    return view.rename(columns={"upload": "Upload", "image": "Photo", "status": "Status", "test_rows": "Test rows",
                                "report_cells_to_check": "Report details to check",
                                "test_cells_to_check": "Test cells to check", "seconds": "Seconds",
                                "message": "Message"})


def overview(status):
    """The numbers at the top of the results: photos read and failed, test rows, report details and test cells
    to check."""
    read = status[status["status"] != "Reading failed"]
    return {"Photos read": len(read), "Photos failed": len(status) - len(read),
            "Test rows": int(read["test_rows"].sum()), "Report details to check": int(read["report_cells_to_check"].sum()),
            "Test cells to check": int(read["test_cells_to_check"].sum())}


SMALL_PRINT_PIXELS = 20


def photo_advice(fields):
    """Plain messages about one photo for the person who uploaded it: fields cut by the photo edge, print too small
    to read reliably, and cells marked for checking. An empty list means nothing to report."""
    if fields is None or not len(fields):
        return ["No report fields were found on this photo. The app is made for Thyrocare report pages; take a photo "
                "of the whole page, straight on and in good light."]
    advice = []
    reading = fields["reading"] if "reading" in fields.columns else pd.Series("", index=fields.index)
    note = fields["note"].fillna("") if "note" in fields.columns else pd.Series("", index=fields.index)
    cut = fields[(note != "") | (reading == "cut at photo edge")]
    if len(cut):
        example = cut.iloc[0]
        full = as_text(example.get("known_full_text", ""))
        shown = as_text(example["text"])
        sample = f' (for example "{shown}"' + (f', part of "{full}")' if full else ")")
        advice.append(f"This photo is cut at the edge: {len(cut)} field{'s are' if len(cut) != 1 else ' is'} only partly "
                      f"visible{sample}. The app shows only the visible part. For the full text, take the photo again "
                      "with the whole page inside the frame.")
    lines = fields[fields["class_name"].isin(["test_name", "value", "unit"])]
    if len(lines):
        height = float((lines["y2"] - lines["y1"]).median())
        if height < SMALL_PRINT_PIXELS:
            advice.append(f"The print in this photo is small: a line of text is about {height:.0f} pixels tall. Small "
                          "print is the main cause of misreadings. A sharper photo taken closer, with the page filling "
                          "the frame, will read better.")
    checks = int((reading == "check").sum())
    if checks:
        advice.append(f"{checks} cell{'s' if checks != 1 else ''} could not be read with certainty. "
                      f"{'They are' if checks != 1 else 'It is'} shown exactly as read and listed in cells_to_check; compare "
                      f"{'them' if checks != 1 else 'it'} with the paper report.")
    return advice


def details_card(upload):
    """The report details of one read photo for display (rule 9): label, the text read, and "Check" when the
    reader flags that detail. The patient line comes first, as read. A detail that the reader cannot take from a
    patient line it has read shows as "Not split from the patient line"; a detail with no box shows as "Not found"."""
    details, checks = report_details(upload["fields"])
    flagged = set(check_columns("; ".join(checks)))
    patient_line = as_text(details["patient_info_text"])
    lines = [{"detail": "Patient line (as read)", "read": patient_line or NOT_FOUND,
              "check": "Check" if "patient_info_text" in flagged else ""}]
    for c, label in DETAIL_LABELS.items():
        empty = NOT_SPLIT if patient_line and c in PATIENT_DETAILS else NOT_FOUND
        lines.append({"detail": label, "read": as_text(details[c]) or empty, "check": "Check" if c in flagged else ""})
    return pd.DataFrame(lines)


def evidence(upload):
    """The reader's evidence for one photo: each box with its raw OCR text, final text and confidences, in reading
    order: the report details first, then each test row from left to right."""
    fields = upload["fields"]
    order = fields.assign(test_row=fields["row"].notna(), row_order=fields["row"].fillna(0))
    order = order.sort_values(["test_row", "row_order", "x1", "y1"], kind="stable")
    for column in EVIDENCE_COLUMNS:
        if column not in order.columns:
            order[column] = ""
    table = order[EVIDENCE_COLUMNS].reset_index(drop=True)
    table["row"] = [as_text(r) if pd.notna(r) else "" for r in table["row"]]
    return table


def filter_view(table, search="", needs_check_only=False):
    """Rows of an editor table for the read-only view: those that contain the search text in any cell
    (case ignored) and, with needs_check_only, those with something to check. The editors are never filtered."""
    keep = pd.Series(True, index=table.index)
    if needs_check_only:
        keep &= table["needs_check"].fillna("").astype(str).str.strip() != ""
    text = str(search or "").strip().lower()
    if text:
        keep &= table.astype(str).apply(lambda column: column.str.lower().str.contains(text, regex=False)).any(axis=1)
    return table[keep]


def status_only_zip(errors):
    """The ZIP download when every photo of the batch failed: photo_status.csv only, so the failures can be kept."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("photo_status.csv", csv_bytes(photo_status({}, errors)))
    return buffer.getvalue()


def results_zip(uploads, errors, final, fields):
    """The ZIP download (rule 11): tests.csv, fields.csv, photo_status.csv and tests_upload_<number>.csv for every
    photo that was read."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("tests.csv", csv_bytes(final))
        archive.writestr("fields.csv", csv_bytes(fields))
        archive.writestr("photo_status.csv", csv_bytes(photo_status(uploads, errors)))
        for number in sorted(uploads):
            archive.writestr(f"tests_upload_{number:03d}.csv", csv_bytes(final[final["upload"] == number]))
    return buffer.getvalue()


def size_text(n_bytes):
    """A file size for the upload line: 57 KB, 1.2 MB."""
    return f"{n_bytes / 1024:.0f} KB" if n_bytes < 1024 * 1024 else f"{n_bytes / (1024 * 1024):.1f} MB"
