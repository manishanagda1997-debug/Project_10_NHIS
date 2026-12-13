"""Tests for the final-test log, input checks, manifests and reports in src/final_test.py.

Run from the project folder:  python -m pytest tests
"""

import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from src import evaluation, final_test as ft, pipeline
from src.utils import file_sha256

MICRO = "µ"
FIXED = {c: f"{i:064x}" for i, c in enumerate(ft.FIXED_COLUMNS, start=1)}


def empty_log(folder, ending="\n"):
    path = folder / "test_run_log.csv"
    path.write_bytes((",".join(ft.LOG_COLUMNS) + ending).encode("utf-8"))
    return path


def project(tmp_path, photos=("t1.jpg", "t2.jpg")):
    """A project folder with a log, two photos and the run's two folders (not yet created)."""
    repo = tmp_path / "lab-report-ocr"
    (repo / "results" / "final_test").mkdir(parents=True)
    images = tmp_path / "Dataset_OCR"
    images.mkdir()
    for i, name in enumerate(photos):
        (images / name).write_bytes(f"photo {i}".encode())
    log = empty_log(repo / "results" / "final_test")
    expected = {name: file_sha256(images / name) for name in photos}
    return repo, images, log, expected


def make_run(tmp_path, repo, log, run_id=None):
    run_id = run_id or ft.new_run_id()
    return ft.TestRun(log, run_id, FIXED, repo / "results" / "final_test" / f"run_{run_id}",
                      tmp_path / "run_outputs" / "final_test" / f"run_{run_id}", tmp_path)


# ---------------------------------------------------------------- notes and run ids

def test_run_ids_have_a_fixed_form_and_differ_within_one_second():
    now = datetime(2026, 12, 12, 10, 15, tzinfo=timezone.utc)
    first, second = ft.new_run_id(now), ft.new_run_id(now)
    assert first.startswith("20261212T101500Z-") and len(first) == len("20261212T101500Z-") + 6
    assert first != second


def test_notes_round_trip_and_malformed_notes_are_rejected():
    run_id, digest = "20261212T101500Z-3fa9c1", "a" * 64
    started = ft.parse_note(ft.note_text("started", run_id, digest, earlier_runs=2))
    assert (started["event"], started["run_id"], started["file_sha256"], started["earlier_runs"]) == ("started", run_id, digest, 2)
    assert ft.parse_note(ft.note_text("finished", run_id, digest))["error"] is None
    failed = ft.parse_note(ft.note_text("failed", run_id, digest, error=ValueError("bad,\n photo; 3")))
    assert failed["error"] == "ValueError: bad, photo; 3"
    for bad in ["started", f"started run {run_id}; file sha256 {digest}",  # no count of earlier runs
                f"finished run {run_id}; file sha256 {digest}; earlier runs 0",
                f"failed run {run_id}; file sha256 {digest}",
                f"finished run 20261212T101500Z; file sha256 {digest}",  # run id without its suffix
                f"done run {run_id}; file sha256 {digest}"]:
        with pytest.raises(ValueError):
            ft.parse_note(bad)
    with pytest.raises(ValueError):
        ft.note_text("paused", run_id, digest)


def test_a_malformed_note_in_the_log_stops_the_reader(tmp_path):
    log = empty_log(tmp_path)
    ft.append_line(log, {"run_utc": "2026-12-12 10:15:00", **FIXED, "result_file": "x", "note": "run went fine"})
    with pytest.raises(ValueError, match="fixed form"):
        ft.read_log(log)


# ---------------------------------------------------------------- appending to the log

@pytest.mark.parametrize("ending", ["\n", "\r\n"])
def test_append_keeps_earlier_bytes_and_reads_back(tmp_path, ending):
    log = empty_log(tmp_path, ending)
    before = log.read_bytes()
    row = {"run_utc": "2026-12-12 10:15:00", **FIXED, "result_file": "a, \"quoted\" path",
           "note": ft.note_text("started", "20261212T101500Z-3fa9c1", "b" * 64, earlier_runs=0)}
    line = ft.append_line(log, row)
    after = log.read_bytes()
    assert after.startswith(before) and after[len(before):] == line.encode("utf-8") and line.endswith(ending)
    assert ft.read_log(log).iloc[-1]["result_file"] == "a, \"quoted\" path"


def test_append_refuses_a_log_with_other_columns_or_no_final_line_break(tmp_path):
    other = tmp_path / "other.csv"
    other.write_text("run_id,event\n", encoding="utf-8")
    row = {"run_utc": "t", **FIXED, "result_file": "x", "note": "y"}
    with pytest.raises(ValueError, match="columns"):
        ft.append_line(other, row)
    cut = tmp_path / "cut.csv"
    cut.write_text(",".join(ft.LOG_COLUMNS), encoding="utf-8")
    with pytest.raises(ValueError, match="line break"):
        ft.append_line(cut, row)
    with pytest.raises(ValueError, match="line break"):
        ft.append_line(empty_log(tmp_path), {**row, "note": "two\nlines"})


# ---------------------------------------------------------------- a whole run

def test_a_run_logs_before_the_photos_are_hashed_and_ends_with_a_complete_manifest(tmp_path, monkeypatch):
    repo, images, log, expected = project(tmp_path)
    run = make_run(tmp_path, repo, log)
    hashed = []
    monkeypatch.setattr(ft, "file_sha256", lambda p: hashed.append(str(p)) or file_sha256(p))
    run.start({"test_photos": expected})
    assert not any("Dataset_OCR" in p for p in hashed), "a photo was opened before the started line"
    started = ft.read_log(log).iloc[-1]
    assert started["event"] == "started" and started["earlier_runs"] == 0
    assert started["file_sha256"] == file_sha256(run.results_dir / "inputs_sha256.json")
    assert started["result_file"] == f"lab-report-ocr/results/final_test/run_{run.run_id}/inputs_sha256.json"
    assert run.check_photos(images) == 2
    (run.results_dir / "pipeline").mkdir()
    (run.results_dir / "pipeline" / "tests.csv").write_text("a,b\n", encoding="utf-8")
    (run.outputs_dir / "t1_boxes.jpg").write_bytes(b"picture")
    run.finish()
    finished = ft.read_log(log).iloc[-1]
    manifest_path = run.results_dir / "results_manifest.json"
    assert finished["event"] == "finished" and finished["file_sha256"] == file_sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    listed = {f["path"]: f for f in manifest["files"]}
    assert manifest["complete"] is True
    assert f"run_outputs/final_test/run_{run.run_id}/t1_boxes.jpg" in listed
    tests = f"lab-report-ocr/results/final_test/run_{run.run_id}/pipeline/tests.csv"
    assert listed[tests]["bytes"] == 4 and listed[tests]["sha256"] == file_sha256(repo / tests.split("/", 1)[1])
    assert not any(p.endswith("results_manifest.json") for p in listed)
    with pytest.raises(RuntimeError, match="already has an end line"):
        run.finish()


def test_a_changed_photo_fails_the_run_with_a_partial_manifest(tmp_path):
    repo, images, log, expected = project(tmp_path)
    run = make_run(tmp_path, repo, log)
    run.start({"test_photos": expected})
    (images / "t2.jpg").write_bytes(b"edited")
    with pytest.raises(RuntimeError, match="t2.jpg differs"):
        run.check_photos(images)
    failed = ft.read_log(log).iloc[-1]
    assert failed["event"] == "failed" and "t2.jpg differs" in failed["error"]
    partial = json.loads((run.results_dir / "partial_results_manifest.json").read_text(encoding="utf-8"))
    assert partial["complete"] is False and not (run.results_dir / "results_manifest.json").exists()
    assert run.fail(RuntimeError("again")) is None, "a second end line was written"


def test_runs_never_share_a_folder_and_later_runs_count_the_earlier_ones(tmp_path):
    repo, images, log, expected = project(tmp_path)
    first = make_run(tmp_path, repo, log)
    first.start({"test_photos": expected})
    first.fail(RuntimeError("runtime disconnected"))
    with pytest.raises(FileExistsError):
        make_run(tmp_path, repo, log, run_id=first.run_id).start({"test_photos": expected})
    second = make_run(tmp_path, repo, log)
    second.start({"test_photos": expected})
    assert ft.read_log(log).iloc[-1]["earlier_runs"] == 1
    history = ft.run_history(log)
    assert history["end"].tolist() == ["failed", "no end line"]
    assert history.loc[0, "error"] == "RuntimeError: runtime disconnected"


def test_a_run_needs_every_hash_column_and_a_proper_run_id(tmp_path):
    repo, _, log, _ = project(tmp_path)
    with pytest.raises(ValueError, match="Hashes missing"):
        ft.TestRun(log, ft.new_run_id(), {**FIXED, "model_weights_sha256": ""}, tmp_path / "a", tmp_path / "b", tmp_path)
    with pytest.raises(ValueError, match="run id"):
        ft.TestRun(log, "run1", FIXED, tmp_path / "a", tmp_path / "b", tmp_path)


# ---------------------------------------------------------------- inputs

def test_the_test_photos_and_their_hashes_come_from_the_frozen_records():
    splits = pd.DataFrame({"image": ["a.jpg", "b.jpg", "c.jpg"], "split": ["test", "train", "test"]})
    assert ft.test_images({"test_images": ["c.jpg", "a.jpg"]}, splits) == ["a.jpg", "c.jpg"]
    with pytest.raises(ValueError, match="differ"):
        ft.test_images({"test_images": ["a.jpg"]}, splits)
    manifest = {"image_sha256": {"a.jpg": "1" * 64, "c.jpg": "2" * 64}}
    assert ft.expected_photo_hashes(manifest, ["a.jpg", "c.jpg"]) == {"a.jpg": "1" * 64, "c.jpg": "2" * 64}
    with pytest.raises(ValueError, match="no hash"):
        ft.expected_photo_hashes(manifest, ["a.jpg", "d.jpg"])


def test_recorded_files_are_compared_and_other_keys_skipped(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    recorded = {"src/a.py": file_sha256(tmp_path / "src" / "a.py"), "notebook_cells": "0" * 64}
    assert ft.recorded_file_problems(tmp_path, recorded) == []
    (tmp_path / "src" / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert ft.recorded_file_problems(tmp_path, recorded) == [
        "src/a.py differs from the version recorded when the reader was checked on validation"]
    assert ft.recorded_file_problems(tmp_path, {"src/b.py": "0" * 64}) == ["src/b.py is missing"]


def test_group_hashes_depend_on_content_and_order(tmp_path):
    for name, text in [("a.py", "a"), ("b.py", "b")]:
        (tmp_path / name).write_text(text, encoding="utf-8")
    ab = ft.combined_sha256(tmp_path, ["a.py", "b.py"])
    assert ab != ft.combined_sha256(tmp_path, ["b.py", "a.py"])
    (tmp_path / "b.py").write_text("c", encoding="utf-8")
    assert ab != ft.combined_sha256(tmp_path, ["a.py", "b.py"])
    table = pd.DataFrame({"x": [1, 2], "unit": [f"{MICRO}g/dl", "%"]})
    assert ft.table_sha256(table) == ft.table_sha256(table.copy())
    assert ft.table_sha256(table) != ft.table_sha256(table.iloc[:1])


# ---------------------------------------------------------------- reports

def labelled():
    rows = [("P1-patient_info", "patient_info", None, 200, 270, 390, 283, "ASHIM KR SENGUPTA (25Y/M)")]
    for r, (name, value, unit) in enumerate([("TOTAL THYROXINE (T4)", "5", f"{MICRO}g/dl"), ("TSH", "2.14", f"{MICRO}IU/ml")]):
        y = 400 + 18 * r
        row_id = f"P1-T0{r + 1}"
        rows += [(f"{row_id}-test_name", "test_name", row_id, 60, y, 280, y + 13, name),
                 (f"{row_id}-technology", "technology", row_id, 380, y, 430, y + 13, "C.L.I.A"),
                 (f"{row_id}-value", "value", row_id, 500, y, 520, y + 13, value),
                 (f"{row_id}-unit", "unit", row_id, 590, y, 630, y + 13, unit),
                 (f"{row_id}-reference_range", "reference_range", row_id, 650, y, 700, y + 13, "4.5-12")]
    table = pd.DataFrame(rows, columns=["field_id", "class_name", "test_row_id", "x1", "y1", "x2", "y2", "raw_text"])
    table = table.assign(image="a.jpg", box_status="ok", transcription_status="certain")
    return table.assign(annotation_id="a-" + table["field_id"])


def predicted(annotations):
    """Every labelled box found with its label as text, except the second unit (missed) and the first value
    (misread as S)."""
    boxes = annotations[annotations["field_id"] != "P1-T02-unit"].copy()
    boxes["box_id"] = "b-" + boxes["field_id"]
    boxes["text"] = boxes["raw_text"]
    boxes.loc[boxes["field_id"] == "P1-T01-value", "text"] = "S"
    boxes = boxes.assign(detector_confidence=0.9, flagged=False, ocr_confidence=80.0)
    boxes = boxes.astype({c: float for c in ["x1", "y1", "x2", "y2"]})
    grouped, _ = pipeline.group_rows(boxes[["box_id", "class_name", "x1", "y1", "x2", "y2"]])
    boxes = boxes.merge(grouped[["box_id", "row", "row_kind", "corrected_y", "distance"]], on="box_id", how="left")
    return boxes, pipeline.tests_table("a.jpg", boxes)


def test_the_wrong_cell_report_shows_misreads_and_missed_fields():
    annotations = labelled()
    truth_fields, truth_tests = evaluation.truth_tables(annotations)
    fields, tests = predicted(annotations)
    matched, _ = evaluation.match_fields(truth_fields, fields)
    cells, _ = evaluation.cell_scores(truth_tests, tests, matched, fields)
    report = ft.wrong_cell_report(cells, truth_tests, tests, matched, fields).set_index(["test_row_id", "column"])
    assert len(report) == 2
    misread = report.loc[("P1-T01", "value")]
    assert (misread["truth"], misread["outcome"], misread["predicted_cell"], misread["text"]) == ("5", "found", "S", "S")
    missed = report.loc[("P1-T02", "unit")]
    assert (missed["truth"], missed["outcome"], missed["predicted_cell"], missed["raw_text"]) == (f"{MICRO}IU/ml", "missed", "", "")


def test_reader_scores_need_a_reading_for_every_labelled_box():
    truth_fields, _ = evaluation.truth_tables(labelled())
    reads = truth_fields[["annotation_id", "truth"]].rename(columns={"annotation_id": "box_id", "truth": "text"})
    reads = reads.assign(raw_text=reads["text"], ocr_confidence=90.0, flagged=False)
    scored = ft.reader_scores(truth_fields, reads)
    assert scored["exact"].all() and scored["edits"].sum() == 0
    with pytest.raises(ValueError, match="no reading"):
        ft.reader_scores(truth_fields, reads.iloc[1:])
