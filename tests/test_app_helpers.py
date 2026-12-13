"""Tests for the app's helpers in src/app_helpers.py: model checks, upload checks, reading one upload, the
editable tables and the downloads.

Run from the project folder:  python -m pytest tests
"""

import io
import zipfile
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src import app_helpers as ah, pipeline
from src.utils import file_sha256

MICRO = "µ"
REPO = Path(__file__).resolve().parents[1]


def jpeg(width=800, height=600):
    ok, data = cv2.imencode(".jpg", np.full((height, width, 3), 255, np.uint8))
    return data.tobytes()


def fields_table(unit=f"{MICRO}g/dl", with_patient=True):
    """The fields table of one made-up photo: patient details, a date and two test rows."""
    rows = [("patient_info", None, 200, 270, 390, 283, "ASHIM KR SENGUPTA (25Y/M)")] if with_patient else []
    rows += [("report_date", None, 400, 270, 470, 283, "12 Mar 2019")]
    for r, (name, value, u) in enumerate([("TOTAL THYROXINE (T4)", "5", unit), ("TSH", "2.14", f"{MICRO}IU/ml")]):
        y = 400 + 18 * r
        rows += [("test_name", r, 60, y, 280, y + 13, name), ("technology", r, 380, y, 430, y + 13, "C.L.I.A"),
                 ("value", r, 500, y, 520, y + 13, value), ("unit", r, 590, y, 630, y + 13, u),
                 ("reference_range", r, 650, y, 700, y + 13, "4.5-12")]
    table = pd.DataFrame(rows, columns=["class_name", "r", "x1", "y1", "x2", "y2", "text"]).drop(columns="r")
    table = table.assign(image="upload_001.jpg", box_id=[f"upload_001-{i:03d}" for i in range(len(table))],
                         detector_confidence=0.9, raw_text=table["text"], ocr_confidence=80.0, flagged=False)
    table = table.astype({c: float for c in ["x1", "y1", "x2", "y2"]})
    table.loc[table["text"] == "2.14", "flagged"] = True
    grouped, _ = pipeline.group_rows(table[["box_id", "class_name", "x1", "y1", "x2", "y2"]])
    table = table.merge(grouped[["box_id", "row", "row_kind", "corrected_y", "distance"]], on="box_id", how="left")
    table = table.assign(ocr_text=table["text"], reading=["check" if f else "read exactly" for f in table["flagged"]],
                         known_full_text=None, second_reads="", note="", reason="", readings_agree=None)
    return table[pipeline.FIELD_COLUMNS]


def upload(name="report.jpg", fields=None):
    fields = fields_table() if fields is None else fields
    return {"name": name, "fields": fields, "tests": pipeline.tests_table("upload_001.jpg", fields)}


class FakeReader:
    """Stands in for pipeline.Reader: records the path and whether the lock was held, then returns tables."""

    def __init__(self, lock=None, fail=False):
        self.lock, self.fail, self.paths = lock, fail, []

    def __call__(self, path):
        self.paths.append(Path(path))
        assert Path(path).is_file()
        if self.lock is not None:
            assert self.lock.held, "the reader ran without the lock"
        if self.fail:
            raise RuntimeError("reader failed")
        fields = fields_table()
        return {"tests": pipeline.tests_table(Path(path).name, fields), "fields": fields, "times": {"total": 0.1}}


class RecordingLock:
    def __init__(self):
        self.held, self.entered = False, 0

    def __enter__(self):
        self.held, self.entered = True, self.entered + 1

    def __exit__(self, *exc):
        self.held = False


# ---------------------------------------------------------------- uploads

def test_uploads_are_checked_by_content_size_and_shape(monkeypatch):
    assert ah.check_upload(jpeg()) == ".jpg"
    ok, png = cv2.imencode(".png", np.zeros((50, 60, 3), np.uint8))
    assert ah.check_upload(png.tobytes()) == ".png"
    with pytest.raises(ah.UploadError, match="not a JPEG or PNG"):
        ah.check_upload(b"%PDF-1.7 a report")
    with pytest.raises(ah.UploadError, match="decoded"):
        ah.check_upload(b"\xff\xd8\xff" + b"0" * 100)
    monkeypatch.setattr(ah, "MAX_SIDE", 700)
    with pytest.raises(ah.UploadError, match="700 pixels"):
        ah.check_upload(jpeg(800, 600))
    monkeypatch.setattr(ah, "MAX_BYTES", 100)
    with pytest.raises(ah.UploadError, match="larger than"):
        ah.check_upload(jpeg())


def test_an_upload_is_read_under_an_app_name_inside_the_lock_and_its_folder_is_removed():
    lock = RecordingLock()
    reader = FakeReader(lock)
    data = jpeg()
    result = ah.read_upload(data, 7, reader, lock)
    path = reader.paths[0]
    assert path.name == "upload_007.jpg" and lock.entered == 1 and not lock.held
    assert not path.parent.exists(), "the temporary folder is still there"
    assert result["picture"][:3] == b"\xff\xd8\xff" and len(result["tests"]) == 2


def test_the_temporary_folder_is_removed_when_the_reader_fails():
    lock = RecordingLock()
    reader = FakeReader(lock, fail=True)
    with pytest.raises(RuntimeError, match="reader failed"):
        ah.read_upload(jpeg(), 1, reader, lock)
    assert reader.paths and not reader.paths[0].parent.exists()
    assert not lock.held


def test_a_rejected_upload_never_reaches_the_reader():
    reader = FakeReader()
    with pytest.raises(ah.UploadError):
        ah.read_upload(b"not an image", 1, reader, RecordingLock())
    assert reader.paths == []


def test_uploaded_names_are_shown_but_never_used_as_paths():
    assert ah.safe_name("../../etc/passwd") == "passwd"
    assert ah.safe_name("C:\\Users\\me\\report\x07.jpg") == "report.jpg"
    assert ah.safe_name("") == "unnamed" and len(ah.safe_name("a" * 500)) == 120


# ---------------------------------------------------------------- tables

def test_report_details_follow_the_rules_of_the_tests_table():
    for fields in [fields_table(), fields_table(with_patient=False)]:
        tests = pipeline.tests_table("x.jpg", fields)
        details, checks = ah.report_details(fields)
        first = tests.iloc[0]
        for column in ["patient_name", "age_years", "sex", "patient_info_text", "report_date", "report_date_iso", "lab_comment"]:
            assert ah.same_value(details[column], first[column]), column
        assert checks == ah.split_checks(first["needs_check"])[0]
    assert ah.report_details(fields_table(with_patient=False))[1] == ["patient_info missing"]
    unreadable = fields_table()
    unreadable.loc[unreadable["class_name"] == "patient_info", ["text", "flagged"]] = ["ASHIM SCNGUPTA (558Y/M)", True]
    first = pipeline.tests_table("x.jpg", unreadable).iloc[0]
    assert ah.report_details(unreadable)[1] == ah.split_checks(first["needs_check"])[0] == ["patient_info"]


def test_needs_check_items_point_at_their_columns():
    assert ah.check_columns("patient_info missing; value; unit missing") == ["patient_name", "age_years", "sex",
                                                                              "patient_info_text", "value", "unit"]
    assert ah.split_checks("report_date; value; test_name missing") == (["report_date"], ["value", "test_name missing"])
    assert ah.check_columns("") == [] and ah.check_columns(None) == []


def test_values_compare_as_the_rules_say():
    assert ah.same_value(25, "25") and ah.same_value(25.0, "25") and ah.same_value(None, "") and ah.same_value(np.nan, " ")
    assert ah.same_value("5.0", "5") and not ah.same_value("5", "S") and not ah.same_value("", "0")
    assert ah.as_text(None) == "" and ah.as_text(25.0) == "25" and ah.as_text(f"{MICRO}g/dl") == f"{MICRO}g/dl"


def test_without_edits_the_download_is_the_readers_table_and_nothing_is_marked_edited():
    uploads = {3: upload()}
    report, tests = ah.edit_tables(uploads)
    final = ah.final_tests(uploads, report, tests)
    original = uploads[3]["tests"]
    assert (final["edited_cells"] == "").all() and final["upload"].tolist() == [3, 3]
    assert final["needs_check"].tolist() == original["needs_check"].tolist()
    assert final["image"].eq("report.jpg").all()
    for column in pipeline.TEST_COLUMNS:
        if column != "image":
            assert all(ah.same_value(a, b) for a, b in zip(final[column], original[column])), column


def test_edits_are_found_by_comparing_values_and_the_evidence_is_kept():
    uploads = {1: upload("first.jpg"), 2: upload("second.jpg")}
    report, tests = ah.edit_tables(uploads)
    report.loc[report["upload"] == 1, "patient_name"] = "ASHIM K SENGUPTA"
    report.loc[report["upload"] == 2, "age_years"] = "25.0"  # the same number: not an edit
    tests.loc[(tests["upload"] == 2) & (tests["row"] == 2), "value"] = "2.15"
    tests.loc[(tests["upload"] == 1) & (tests["row"] == 1), "value"] = "5.0"  # the same number written differently: not an edit
    final = ah.final_tests(uploads, report, tests).set_index(["upload", "row"])
    assert final.loc[(1, 1), "edited_cells"] == "patient_name" and final.loc[(1, 2), "edited_cells"] == "patient_name"
    assert final.loc[(2, 1), "edited_cells"] == "" and final.loc[(2, 2), "edited_cells"] == "value"
    assert final.loc[(2, 2), "value"] == "2.15" and final.loc[(2, 2), "needs_check"] == "value"
    assert final.loc[(1, 1), "value"] == "5" and final.loc[(2, 1), "age_years"] == "25", "an unchanged cell lost the reader's text"
    fields = ah.combined_fields(uploads)
    assert fields.loc[(fields["upload"] == 2) & (fields["text"] == "2.14"), "raw_text"].tolist() == ["2.14"]
    assert list(fields.columns) == ["upload"] + pipeline.FIELD_COLUMNS
    assert set(fields["image"]) == {"first.jpg", "second.jpg"}


def test_a_photo_without_test_rows_keeps_its_report_details():
    fields = fields_table()
    only_report = fields[fields["class_name"].isin(pipeline.REPORT_CLASSES)].reset_index(drop=True)
    uploads = {1: upload(fields=only_report)}
    assert uploads[1]["tests"].empty
    report, tests = ah.edit_tables(uploads)
    final = ah.final_tests(uploads, report, tests)
    assert len(final) == 1 and final.loc[0, "row_kind"] == "none" and final.loc[0, "needs_check"] == ah.NO_ROWS
    assert final.loc[0, "patient_name"] == "ASHIM KR SENGUPTA" and pd.isna(final.loc[0, "row"])


def test_report_checks_reach_every_downloaded_row_together_with_the_row_checks():
    fields = fields_table(with_patient=False)
    fields.loc[fields["class_name"] == "report_date", "flagged"] = True
    uploads = {1: upload(fields=fields)}
    report, tests = ah.edit_tables(uploads)
    assert report.loc[0, "needs_check"] == "report_date; patient_info missing"
    assert tests["needs_check"].tolist() == ["", "value"], "the tests editor shows only the row checks"
    final = pd.read_csv(io.BytesIO(ah.csv_bytes(ah.final_tests(uploads, report, tests))), encoding="utf-8-sig",
                        keep_default_na=False)
    assert final["needs_check"].tolist() == ["report_date; patient_info missing",
                                             "report_date; patient_info missing; value"]
    assert final["needs_check"].tolist() == uploads[1]["tests"]["needs_check"].tolist()


def test_micro_survives_the_csv_download():
    uploads = {1: upload()}
    report, tests = ah.edit_tables(uploads)
    tests.loc[0, "unit"] = f"{MICRO}g/dL"
    final = ah.final_tests(uploads, report, tests)
    data = ah.csv_bytes(final)
    assert data.startswith(b"\xef\xbb\xbf")
    back = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig", keep_default_na=False)
    assert back.loc[0, "unit"] == f"{MICRO}g/dL" and back.loc[1, "unit"] == f"{MICRO}IU/ml"
    fields = pd.read_csv(io.BytesIO(ah.csv_bytes(ah.combined_fields(uploads))), encoding="utf-8-sig", keep_default_na=False)
    assert (fields["text"] == f"{MICRO}g/dl").sum() == 1, "the evidence changed with the edit"


def test_the_check_view_names_the_cells_to_check_without_colour():
    tests = upload()["tests"]
    assert list(ah.check_view(tests)["cells_to_check"]) == ["", "value"]
    fields = fields_table(with_patient=False)
    fields.loc[fields["class_name"] == "report_date", "flagged"] = True
    report, rows = ah.edit_tables({1: upload(fields=fields)})
    named = set(ah.check_view(report)["cells_to_check"].iloc[0].split(", "))
    assert named == {"patient_name", "age_years", "sex", "report_date", "report_date_iso"}
    assert list(ah.check_view(rows)["cells_to_check"]) == ["", "value"]


# ---------------------------------------------------------------- models

def model_repo(tmp_path):
    repo, best = tmp_path / "repo", tmp_path / "best"
    (repo / "model").mkdir(parents=True)
    (repo / "results" / "ocr").mkdir(parents=True)
    best.mkdir()
    (repo / "model" / "detector.pt").write_bytes(b"weights")
    (repo / "model" / "detector_record.json").write_text(json.dumps({"weights_sha256": file_sha256(repo / "model" / "detector.pt")}))
    (best / "eng.traineddata").write_bytes(b"english")
    settings = {"settings": {"model": "best"}, "model": {"sha256": file_sha256(best / "eng.traineddata")},
                "versions": {"tesseract": "5.3.4"}}
    (repo / "results" / "ocr" / "ocr_settings.json").write_text(json.dumps(settings))
    (repo / "data").mkdir(exist_ok=True)
    (repo / "data" / "known_text.json").write_text(json.dumps({"known": {}, "row_known": {}}))
    return repo, best


def test_model_checks_and_the_cache_key(tmp_path, monkeypatch):
    repo, best = model_repo(tmp_path)
    assert ah.model_problems(repo, best) == []
    key = ah.model_hashes(repo, best)
    assert set(key) == {"model/detector.pt", "model/detector_record.json", "results/ocr/ocr_settings.json", "ocr_model",
                        "data/known_text.json", "src/known_text.py", "src/pipeline.py", "src/ocr.py", "src/detector.py"}
    assert all(len(key[k]) == 64 for k in ["model/detector.pt", "ocr_model", "data/known_text.json"])
    # A changed word list gives a new cache key, so the app loads a new reader.
    (repo / "data" / "known_text.json").write_text('{"known": {}, "row_known": {"X": {}}}')
    assert ah.model_hashes(repo, best)["data/known_text.json"] != key["data/known_text.json"]
    (repo / "data" / "known_text.json").write_text('{"known": {}, "row_known": {}}')
    loaded = []
    monkeypatch.setattr(pipeline, "load_reader", lambda *a, **k: loaded.append(a) or "reader")
    assert ah.load_checked_reader(repo, best, key) == "reader"
    (best / "eng.traineddata").write_bytes(b"other")
    assert ah.model_hashes(repo, best)["ocr_model"] != key["ocr_model"]
    assert "differs" in ah.model_problems(repo, best)[0]
    with pytest.raises(RuntimeError):
        ah.load_checked_reader(repo, best, key)
    (best / "eng.traineddata").unlink()
    assert "setup_app.py" in ah.model_problems(repo, best)[0]
    with pytest.raises(RuntimeError, match="setup_app.py"):
        ah.load_checked_reader(repo, best, key)
    assert len(loaded) == 1, "the reader was loaded although a model was missing or changed"
    (repo / "model" / "detector.pt").write_bytes(b"new weights")
    assert any("detector.pt differs" in p for p in ah.model_problems(repo, best))


def test_usage_events_are_off_once_the_app_has_started(tmp_path):
    """Runs the app in a separate Python with its own Ultralytics settings folder, so the settings of the
    computer running the tests are not touched."""
    pytest.importorskip("streamlit")
    pytest.importorskip("ultralytics")
    script = (
        "import sys; sys.path.insert(0, r'%s')\n"
        "from streamlit.testing.v1 import AppTest\n"
        "AppTest.from_file(r'%s', default_timeout=120).run()\n"
        "from ultralytics import settings\n"
        "from src import app_helpers as ah\n"
        "print('sync', settings['sync'])\n"
        "import ultralytics.utils.events as events\n"
        "print('enabled', events.events.enabled)\n" % (REPO, REPO / "app.py"))
    env = {**os.environ, "YOLO_CONFIG_DIR": str(tmp_path / "ultralytics_settings")}
    env.pop("YOLO_OFFLINE", None)
    out = subprocess.run([sys.executable, "-c", script], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "sync False" in out.stdout and "enabled False" in out.stdout
    saved = json.loads((tmp_path / "ultralytics_settings" / "Ultralytics" / "settings.json").read_text())
    assert saved["sync"] is False


def test_reader_self_test_spots_a_missing_model(tmp_path):
    problem = ah.reader_self_test(tmp_path / "no_model", tmp_path / "w")
    assert problem and "cannot read" in problem


# ---------------------------------------------------------------- overview and photo views

def read_upload_dict(name="report.jpg", fields=None, seconds=1.25):
    return {**upload(name, fields), "picture": None, "times": {"total": seconds}}


def test_photo_status_lists_read_and_failed_photos_in_upload_order():
    uploads = {1: read_upload_dict("a.jpg"), 3: read_upload_dict("a.jpg")}
    errors = {2: {"name": "broken.png", "message": "The file is not a JPEG or PNG image."}}
    status = ah.photo_status(uploads, errors)
    assert status["upload"].tolist() == [1, 2, 3] and status["image"].tolist() == ["a.jpg", "broken.png", "a.jpg"]
    assert status["status"].tolist() == ["Read, needs checking", "Reading failed", "Read, needs checking"]
    assert pd.isna(status.loc[1, "test_rows"]) and status.loc[1, "message"].startswith("The file")
    assert status.loc[0, "test_rows"] == 2 and status.loc[0, "seconds"] == 1.2


def test_cells_to_check_count_distinct_cells_and_keep_report_and_tests_apart():
    fields = fields_table(with_patient=False)
    fields.loc[fields["class_name"] == "report_date", "flagged"] = True
    status = ah.photo_status({1: read_upload_dict(fields=fields)}, {})
    # patient_info missing: name, age, sex; report_date: the date and its ISO form; the raw patient text is not counted
    assert status.loc[0, "report_cells_to_check"] == 5
    # one flagged value on row 2, although the report checks reach every tests row in the download
    assert status.loc[0, "test_cells_to_check"] == 1
    numbers = ah.overview(status)
    assert numbers == {"Photos read": 1, "Photos failed": 0, "Test rows": 2, "Report details to check": 5,
                       "Test cells to check": 1}


def test_the_same_row_number_on_two_photos_counts_twice():
    status = ah.photo_status({1: read_upload_dict(), 2: read_upload_dict()}, {})
    assert ah.overview(status)["Test cells to check"] == 2


def test_overview_with_only_failed_photos():
    status = ah.photo_status({}, {1: {"name": "x.jpg", "message": "m"}})
    assert ah.overview(status) == {"Photos read": 0, "Photos failed": 1, "Test rows": 0,
                                   "Report details to check": 0, "Test cells to check": 0}


def test_details_card_shows_not_found_on_screen_but_the_download_stays_empty():
    fields = fields_table(with_patient=False)
    uploads = {1: read_upload_dict(fields=fields)}
    card = ah.details_card(uploads[1]).set_index("detail")
    assert card.loc["Patient line (as read)", "read"] == ah.NOT_FOUND
    assert card.loc["Patient name", "read"] == ah.NOT_FOUND and card.loc["Patient name", "check"] == "Check"
    assert card.loc["Report date", "read"] == "12 Mar 2019" and card.loc["Report date", "check"] == ""
    report, tests = ah.edit_tables(uploads)
    final = ah.final_tests(uploads, report, tests)
    assert ah.NOT_FOUND not in final.astype(str).to_numpy()
    assert (final["patient_name"].fillna("") == "").all()


def test_evidence_keeps_raw_and_final_text_and_confidences():
    table = ah.evidence(read_upload_dict())
    assert {"raw_text", "ocr_text", "text", "reading", "reason", "ocr_confidence", "detector_confidence"} <= set(table.columns)
    assert len(table) == len(fields_table())


def test_filter_changes_only_the_view_and_keeps_row_identity():
    uploads = {1: read_upload_dict("first.jpg"), 2: read_upload_dict("second.jpg")}
    _, tests = ah.edit_tables(uploads)
    view = ah.filter_view(tests, needs_check_only=True)
    assert view[["upload", "row"]].values.tolist() == [[1, 2], [2, 2]]
    assert ah.filter_view(tests, "SECOND")["image"].eq("second.jpg").all()
    assert ah.filter_view(tests, "tsh", True)[["upload", "row"]].values.tolist() == [[1, 2], [2, 2]]
    assert len(ah.filter_view(tests, "no such text")) == 0 and len(ah.filter_view(tests)) == len(tests)
    assert len(tests) == 4, "filtering changed the editor's table"


def test_zip_names_files_by_upload_number_and_lists_failed_photos():
    import zipfile
    uploads = {1: read_upload_dict("same.jpg"), 3: read_upload_dict("same.jpg")}
    errors = {2: {"name": "../../evil.jpg", "message": "boom"}}
    report, tests = ah.edit_tables(uploads)
    tests.loc[(tests["upload"] == 3) & (tests["row"] == 2), "value"] = "2.15"
    final = ah.final_tests(uploads, report, tests)
    data = ah.results_zip(uploads, errors, final, ah.combined_fields(uploads))
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert sorted(archive.namelist()) == ["fields.csv", "photo_status.csv", "tests.csv", "tests_upload_001.csv",
                                              "tests_upload_003.csv"]
        read = lambda n: pd.read_csv(archive.open(n), encoding="utf-8-sig", keep_default_na=False, dtype=str)
        status = read("photo_status.csv")
        one, three = read("tests_upload_001.csv"), read("tests_upload_003.csv")
    assert status["status"].tolist() == ["Read, needs checking", "Reading failed", "Read, needs checking"]
    assert status.loc[1, "image"] == "../../evil.jpg"
    assert one["upload"].eq("1").all() and three["upload"].eq("3").all() and one["image"].eq("same.jpg").all()
    assert three.loc[three["row"] == "2", "value"].tolist() == ["2.15"] and one.loc[one["row"] == "2", "value"].tolist() == ["2.14"]


def test_size_text():
    assert ah.size_text(58_700) == "57 KB" and ah.size_text(1_300_000) == "1.2 MB"


def test_status_view_shows_empty_cells_for_a_failed_photo():
    view = ah.status_view(ah.photo_status({}, {1: {"name": "x.jpg", "message": "m"}}))
    assert view.loc[0, "Test rows"] == "" and view.loc[0, "Status"] == "Reading failed"


def test_details_card_names_a_patient_line_that_cannot_be_split():
    fields = fields_table()
    fields.loc[fields["class_name"] == "patient_info", ["text", "raw_text"]] = "ASHIM SCNGUPTA (558Y/M)"
    card = ah.details_card(read_upload_dict(fields=fields)).set_index("detail")
    assert card.loc["Patient line (as read)", "read"] == "ASHIM SCNGUPTA (558Y/M)"
    assert card.loc["Patient line (as read)", "check"] == "Check"
    assert card.loc[["Patient name", "Age (years)", "Sex"], "read"].eq(ah.NOT_SPLIT).all()
    assert card.loc["Lab comment", "read"] == ah.NOT_FOUND


def test_evidence_shows_an_empty_row_for_report_fields():
    table = ah.evidence(read_upload_dict())
    assert table.loc[table["class_name"] == "report_date", "row"].tolist() == [""]


def test_evidence_is_in_reading_order():
    fields = fields_table().sample(frac=1, random_state=3).reset_index(drop=True)
    table = ah.evidence(read_upload_dict(fields=fields))
    assert table["class_name"].tolist()[:2] in (["patient_info", "report_date"], ["report_date", "patient_info"])
    assert table["row"].tolist()[2:] == ["1"] * 5 + ["2"] * 5
    assert table["class_name"].tolist()[2:7] == ["test_name", "technology", "value", "unit", "reference_range"]


def test_a_batch_where_every_photo_failed_can_still_download_its_status():
    data = ah.status_only_zip({1: {"name": "a.jpg", "message": "The file is not a JPEG or PNG."}})
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.namelist() == ["photo_status.csv"]
        status = pd.read_csv(io.BytesIO(archive.read("photo_status.csv")), encoding="utf-8-sig")
    assert list(status["status"]) == ["Reading failed"] and list(status["image"]) == ["a.jpg"]
