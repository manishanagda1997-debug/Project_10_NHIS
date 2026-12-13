"""Tests for the row grouping and the tables of src/pipeline.py, on made-up slanted pages.

Run from the project folder:  python -m pytest tests
"""

import json

import numpy as np
import pandas as pd
import pytest

from src import ocr, pipeline

MICRO = "µ"
COLUMNS = {"test_name": (60, 280), "technology": (380, 430), "value": (500, 520), "unit": (590, 630),
           "reference_range": (650, 700)}


def page(rows=5, slope=-0.02, spacing=18, line=13, offsets=None, drop=()):
    """Boxes of a slanted results table: row r of column c sits at y = 300 + r * spacing + slope * x + offset."""
    offsets = offsets or {}
    boxes = []
    for r in range(rows):
        for name, (x1, x2) in COLUMNS.items():
            if (r, name) in drop:
                continue
            y1 = 300 + r * spacing + slope * (x1 + x2) / 2 + offsets.get(name, 0)
            boxes.append({"box_id": f"r{r}-{name}", "class_name": name, "x1": float(x1), "y1": round(y1, 1),
                          "x2": float(x2), "y2": round(y1 + line, 1), "truth_row": r})
    return pd.DataFrame(boxes)


def rows_of(grouped, boxes):
    """{box_id: (row, row_kind)} and, per test row, the true row of its test name."""
    merged = grouped if "truth_row" in grouped else grouped.merge(boxes[["box_id", "truth_row"]], on="box_id")
    names = merged[merged["class_name"] == "test_name"].set_index("row")["truth_row"]
    return merged, names


def assert_all_correct(grouped, boxes):
    merged, names = rows_of(grouped, boxes)
    fields = merged[merged["class_name"] != "test_name"]
    assert (fields["row_kind"] == "test").all()
    assert [names[r] for r in fields["row"]] == list(fields["truth_row"])


# ---------------------------------------------------------------- grouping

@pytest.mark.parametrize("slope", [-0.032, -0.02, 0.0, 0.015])
def test_a_slanted_page_is_grouped_correctly(slope):
    boxes = page(slope=slope)
    grouped, geometry = pipeline.group_rows(boxes)
    assert_all_correct(grouped, boxes)
    assert geometry["slope"] == pytest.approx(slope, abs=0.002)
    assert grouped.loc[grouped["class_name"] == "test_name", "row"].tolist() == [1, 2, 3, 4, 5]


def test_plain_nearest_line_matching_would_fail_on_this_slant():
    boxes = page(slope=-0.032)
    unit = boxes[(boxes["class_name"] == "unit") & (boxes["truth_row"] == 1)].iloc[0]
    names = boxes[boxes["class_name"] == "test_name"]
    nearest = names.iloc[(names["y1"] - unit["y1"]).abs().argmin()]["truth_row"]
    assert nearest != 1


def test_a_missing_field_does_not_move_the_others():
    boxes = page(drop={(1, "unit"), (3, "value")})
    grouped, _ = pipeline.group_rows(boxes)
    assert_all_correct(grouped, boxes)
    assert not (grouped["row_kind"] == "orphan").any()


def test_a_whole_missing_row_leaves_the_others_correct():
    boxes = page(drop={(2, c) for c in COLUMNS})
    grouped, _ = pipeline.group_rows(boxes)
    assert_all_correct(grouped, boxes)


def test_a_column_printed_below_its_test_names_keeps_its_own_offset():
    boxes = page(offsets={"reference_range": 26})
    grouped, geometry = pipeline.group_rows(boxes)
    assert_all_correct(grouped, boxes)
    assert geometry["offsets"]["reference_range"] == pytest.approx(26, abs=1)
    assert geometry["slope"] == pytest.approx(-0.02, abs=0.002)


def test_a_missing_test_name_gives_one_flagged_orphan_row_with_its_fields():
    boxes = page(drop={(2, "test_name")})
    grouped, _ = pipeline.group_rows(boxes)
    orphans = grouped[grouped["row_kind"] == "orphan"]
    assert sorted(orphans["box_id"]) == sorted(f"r2-{c}" for c in pipeline.ROW_CLASSES)
    assert orphans["row"].nunique() == 1 and int(orphans["row"].iloc[0]) == 5
    assert orphans["corrected_y"].notna().all() and orphans["distance"].isna().all()
    matched = grouped[(grouped["row_kind"] == "test") & (grouped["class_name"] != "test_name")]
    _, names = rows_of(grouped, boxes)
    assert [names[r] for r in matched["row"]] == list(matched["truth_row"])


def test_an_orphan_never_joins_a_matched_row():
    boxes = page(drop={(2, "test_name"), (1, "unit")})
    grouped, _ = pipeline.group_rows(boxes)
    test_rows = set(grouped.loc[grouped["row_kind"] == "test", "row"])
    assert not set(grouped.loc[grouped["row_kind"] == "orphan", "row"]) & test_rows
    assert grouped.loc[grouped["box_id"] == "r1-value", "row_kind"].iloc[0] == "test"


def test_a_box_far_from_every_test_name_is_refused():
    boxes = page()
    stray = {"box_id": "stray", "class_name": "value", "x1": 500.0, "y1": 300 + 2 * 18 + 9 - 0.02 * 510,
             "x2": 520.0, "y2": 300 + 2 * 18 + 22 - 0.02 * 510, "truth_row": -1}
    boxes = pd.concat([boxes.drop(boxes[(boxes["class_name"] == "value") & (boxes["truth_row"] == 2)].index),
                       pd.DataFrame([stray])], ignore_index=True)
    grouped, _ = pipeline.group_rows(boxes)
    assert grouped.loc[grouped["box_id"] == "stray", "row_kind"].iloc[0] == "orphan"


def test_a_single_box_cannot_pull_its_column_onto_another_row():
    boxes = page(rows=3, drop={(0, "test_name"), (1, "unit"), (2, "unit")})
    grouped, geometry = pipeline.group_rows(boxes)
    assert geometry["offsets"]["unit"] == 0.0
    assert grouped.loc[grouped["box_id"] == "r0-unit", "row_kind"].iloc[0] == "orphan"


def test_the_same_boxes_always_give_the_same_rows():
    boxes = page(drop={(2, "test_name"), (4, "unit")})
    first, _ = pipeline.group_rows(boxes)
    for seed in range(5):
        again, _ = pipeline.group_rows(boxes.sample(frac=1, random_state=seed))
        assert first.set_index("box_id")["row"].sort_index().equals(again.set_index("box_id")["row"].sort_index())


def test_a_page_without_test_names_gives_only_orphan_rows():
    boxes = page(drop={(r, "test_name") for r in range(5)})
    grouped, _ = pipeline.group_rows(boxes)
    assert (grouped["row_kind"] == "orphan").all()
    assert grouped["row"].nunique() == 5


# ---------------------------------------------------------------- tables

def fields_for(boxes, texts=None, flagged=()):
    grouped, _ = pipeline.group_rows(boxes)
    fields = boxes.merge(grouped[["box_id", "row", "row_kind", "corrected_y", "distance"]], on="box_id", how="left")
    fields["text"] = [(texts or {}).get(b, b) for b in fields["box_id"]]
    fields["raw_text"] = fields["text"]
    fields["flagged"] = fields["box_id"].isin(flagged)
    return fields


def report_boxes(patient="ASHIM KR SENGUPTA (25Y/M)", date="12 Feb 2020"):
    rows = [{"box_id": "patient", "class_name": "patient_info", "x1": 200.0, "y1": 270.0, "x2": 390.0, "y2": 283.0,
             "truth_row": -1, "text": patient},
            {"box_id": "comment", "class_name": "lab_comment", "x1": 176.0, "y1": 462.0, "x2": 388.0, "y2": 478.0,
             "truth_row": -1, "text": "SUGGESTING THYRONORMALCY"}]
    if date:
        rows.append({"box_id": "date", "class_name": "report_date", "x1": 500.0, "y1": 200.0, "x2": 560.0,
                     "y2": 212.0, "truth_row": -1, "text": date})
    return pd.DataFrame(rows)


def test_the_tests_table_has_one_row_per_test_and_the_report_fields_on_every_row():
    boxes = page(rows=3)
    extra = report_boxes()
    fields = fields_for(pd.concat([boxes, extra.drop(columns="text")], ignore_index=True),
                        texts={**dict(zip(extra["box_id"], extra["text"])), "r0-unit": f"{MICRO}g/dl"})
    table = pipeline.tests_table("a.jpg", fields)
    assert list(table.columns) == pipeline.TEST_COLUMNS
    assert table["row"].tolist() == [1, 2, 3] and (table["row_kind"] == "test").all()
    first = table.iloc[0]
    assert (first["patient_name"], first["age_years"], first["sex"]) == ("ASHIM KR SENGUPTA", 25, "M")
    assert first["report_date_iso"] == "2020-02-12" and first["lab_comment"] == "SUGGESTING THYRONORMALCY"
    assert first["unit"] == f"{MICRO}g/dl" and first["test_name"] == "r0-test_name"
    assert (table["needs_check"] == "").all()


def test_needs_check_names_flagged_missing_and_unsplit_cells():
    boxes = page(rows=3, drop={(1, "unit"), (2, "test_name")})
    extra = report_boxes(patient="ASHIM SENGUPTA (S8Y/M)", date=None)
    fields = fields_for(pd.concat([boxes, extra.drop(columns="text")], ignore_index=True),
                        texts=dict(zip(extra["box_id"], extra["text"])), flagged={"r0-value"})
    table = pipeline.tests_table("a.jpg", fields).set_index("row")
    assert table.loc[1, "needs_check"] == "patient_info; value"
    assert table.loc[2, "needs_check"] == "patient_info; unit missing"
    assert table.loc[3, "row_kind"] == "orphan" and "test_name missing" in table.loc[3, "needs_check"]
    assert table.loc[1, "patient_name"] is None and table.loc[1, "patient_info_text"] == "ASHIM SENGUPTA (S8Y/M)"


def test_the_csv_keeps_the_micro_sign_for_excel(tmp_path):
    table = pd.DataFrame({"unit": [f"{MICRO}IU/ml"], "value": ["2.14"]})
    path = pipeline.write_csv(table, tmp_path / "a_tests.csv")
    assert path.read_bytes()[:3] == b"\xef\xbb\xbf"
    back = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    assert back["unit"].iloc[0] == f"{MICRO}IU/ml" and back["value"].iloc[0] == "2.14"


def test_detection_uses_the_square_letterbox_and_the_recorded_settings():
    calls = {}

    class FakeModel:
        def predict(self, source, **kwargs):
            calls.update(kwargs)
            return []

    reader = object.__new__(pipeline.Reader)
    reader.model, reader.threshold, reader.imgsz = FakeModel(), 0.7, 1088
    boxes = reader.detect("photo.jpg")
    assert calls["rect"] is False and calls["imgsz"] == 1088 and calls["conf"] == 0.7
    assert len(boxes) == 0


@pytest.mark.parametrize("patient, expected", [(None, "patient_info missing"), ("", "patient_info"),
                                               ("ASHIM SENGUPTA (S8Y/M)", "patient_info")])
def test_a_missing_empty_or_unsplit_patient_box_is_flagged(patient, expected):
    boxes = page(rows=2)
    extra = report_boxes(patient=patient if patient is not None else "x", date=None)
    if patient is None:
        extra = extra[extra["box_id"] != "patient"]
    fields = fields_for(pd.concat([boxes, extra.drop(columns="text")], ignore_index=True),
                        texts=dict(zip(extra["box_id"], extra["text"])))
    table = pipeline.tests_table("a.jpg", fields)
    assert (table["needs_check"].str.split("; ").str[0] == expected).all()
    assert table["patient_name"].isna().all()


def reader_files(tmp_path, detector_bytes=b"weights", recorded=None):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "detector.pt").write_bytes(detector_bytes)
    record = {"weights_sha256": recorded or ocr.file_sha256(tmp_path / "model" / "detector.pt"), "threshold": 0.7, "imgsz": 1088}
    (tmp_path / "model" / "detector_record.json").write_text(json.dumps(record), encoding="utf-8")
    (tmp_path / "best").mkdir()
    (tmp_path / "best" / "eng.traineddata").write_bytes(b"model")
    settings = {"settings": dict(ocr.BRIEF_SETTINGS, model="best"), "confidence_cutoff": 60.0,
                "model": {"name": "best", "sha256": ocr.file_sha256(tmp_path / "best" / "eng.traineddata")}}
    (tmp_path / "results" / "ocr").mkdir(parents=True)
    (tmp_path / "results" / "ocr" / "ocr_settings.json").write_text(json.dumps(settings), encoding="utf-8")
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "data" / "known_text.json").write_text(json.dumps({"known": {"unit": {"mg/dl": 1}}, "row_known": {}}),
                                                       encoding="utf-8")


def test_the_shared_loader_checks_both_model_files(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "Reader", lambda *args, **kwargs: "reader")
    reader_files(tmp_path)
    assert pipeline.load_reader(tmp_path, tmp_path / "best") == "reader"
    (tmp_path / "model" / "detector.pt").write_bytes(b"other weights")
    with pytest.raises(RuntimeError, match="detector.pt differs"):
        pipeline.load_reader(tmp_path, tmp_path / "best")
    (tmp_path / "model" / "detector.pt").write_bytes(b"weights")
    (tmp_path / "best" / "eng.traineddata").write_bytes(b"other model")
    with pytest.raises(RuntimeError, match="OCR model file differs"):
        pipeline.load_reader(tmp_path, tmp_path / "best")
