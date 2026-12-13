"""Tests for the end-to-end scoring in src/evaluation.py, on one made-up photo.

Run from the project folder:  python -m pytest tests
"""

import pandas as pd
import pytest

from src import evaluation, pipeline

MICRO = "µ"


def labelled():
    rows = [("P1-patient_info", "patient_info", None, 200, 270, 390, 283, "ASHIM KR SENGUPTA (25Y/M)"),
            ("P1-lab_comment", "lab_comment", None, 176, 462, 388, 478, "SUGGESTING THYRONORMALCY")]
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


def predicted_from(annotations):
    """Reader output: every labelled box found with its label as text, except the second unit (missed), the
    first value (misread) and one extra box."""
    boxes = annotations[annotations["field_id"] != "P1-T02-unit"].copy()
    boxes["box_id"] = "b-" + boxes["field_id"]
    boxes["text"] = boxes["raw_text"]
    boxes.loc[boxes["field_id"] == "P1-T01-value", "text"] = "S"
    extra = {"box_id": "b-extra", "image": "a.jpg", "class_name": "value", "x1": 300.0, "y1": 600.0, "x2": 320.0,
             "y2": 613.0, "text": "99"}
    boxes = pd.concat([boxes, pd.DataFrame([extra])], ignore_index=True)
    boxes["detector_confidence"], boxes["flagged"] = 0.9, False
    boxes = boxes.astype({c: float for c in ["x1", "y1", "x2", "y2"]})
    grouped, _ = pipeline.group_rows(boxes[["box_id", "class_name", "x1", "y1", "x2", "y2"]])
    boxes = boxes.merge(grouped[["box_id", "row", "row_kind", "corrected_y", "distance"]], on="box_id", how="left")
    return boxes, pipeline.tests_table("a.jpg", boxes)


def test_the_label_schema_is_checked_at_the_input():
    good = labelled()
    evaluation.check_label_schema(good)
    with pytest.raises(ValueError, match="annotation_id"):
        evaluation.truth_tables(good.drop(columns="annotation_id"))
    with pytest.raises(ValueError, match="not unique"):
        evaluation.truth_tables(good.assign(annotation_id="same"))
    for column in ["image", "annotation_id", "field_id"]:
        for blank in [None, " "]:
            damaged = good.copy()
            damaged.loc[0, column] = blank
            with pytest.raises(ValueError, match=f"empty values in \\['{column}'\\]"):
                evaluation.truth_tables(damaged)
    with pytest.raises(ValueError, match="field_id appears twice"):
        evaluation.truth_tables(pd.concat([good, good.iloc[[0]].assign(annotation_id="other")], ignore_index=True))


def test_the_labelled_tables():
    fields, tests = evaluation.truth_tables(labelled())
    assert len(fields) == 12 and len(tests) == 2
    assert fields["annotation_id"].str.startswith("a-").all()
    first = tests.iloc[0]
    assert (first["patient_name"], first["age_years"], first["sex"]) == ("ASHIM KR SENGUPTA", 25, "M")
    assert first["unit"] == f"{MICRO}g/dl" and first["lab_comment"] == "SUGGESTING THYRONORMALCY"


def test_missed_fields_count_their_whole_label_and_extra_boxes_are_separate():
    annotations = labelled()
    fields, _ = evaluation.truth_tables(annotations)
    predicted, _ = predicted_from(annotations)
    matched, boxes = evaluation.match_fields(fields, predicted)
    assert matched.set_index("field_id").loc["P1-T02-unit", "outcome"] == "missed"
    assert boxes.set_index("box_id").loc["b-extra", "outcome"] == "extra"
    scored = evaluation.field_scores(matched, predicted).set_index("field_id")
    assert scored.loc["P1-T02-unit", "edits"] == len(f"{MICRO}IU/ml")
    assert scored.loc["P1-T01-value", "edits"] == 1 and not scored.loc["P1-T01-value", "exact"]
    assert scored.loc["P1-T01-unit", "exact"]
    labelled_counts, box_counts = evaluation.detection_counts(matched, boxes)
    assert labelled_counts.loc["unit", "missed"] == 1 and box_counts.loc["value", "extra"] == 1


def test_association_recovery_and_cells():
    annotations = labelled()
    fields, truth = evaluation.truth_tables(annotations)
    predicted, tests = predicted_from(annotations)
    matched, _ = evaluation.match_fields(fields, predicted)
    association, recovery = evaluation.association_and_recovery(matched, predicted)
    assert len(association) == 7 and association["correct"].all()
    assert recovery.set_index("test_row_id")["status"].to_dict() == {"P1-T01": "complete", "P1-T02": "partial"}
    cells, report = evaluation.cell_scores(truth, tests, matched, predicted)
    wrong = cells[~cells["correct"]][["test_row_id", "column"]].values.tolist()
    assert wrong == [["P1-T01", "value"], ["P1-T02", "unit"]]
    assert report.set_index("field")["correct"].to_dict() == {"patient_name": True, "age_years": True, "sex": True,
                                                              "lab_comment": True}


def test_a_lost_test_name_gives_an_orphan_recovery():
    annotations = labelled()
    fields, _ = evaluation.truth_tables(annotations)
    predicted, _ = predicted_from(annotations)
    predicted = predicted[predicted["box_id"] != "b-P1-T01-test_name"].drop(columns=["row", "row_kind", "corrected_y", "distance"])
    grouped, _ = pipeline.group_rows(predicted[["box_id", "class_name", "x1", "y1", "x2", "y2"]])
    predicted = predicted.merge(grouped[["box_id", "row", "row_kind"]], on="box_id", how="left")
    matched, _ = evaluation.match_fields(fields, predicted)
    _, recovery = evaluation.association_and_recovery(matched, predicted)
    assert recovery.set_index("test_row_id").loc["P1-T01", "status"] == "orphan recovery"


def test_reading_status_table_counts_right_fields_per_mark():
    import pandas as pd
    from src import evaluation

    scored = pd.DataFrame({"box_id": ["a", "b", "c", None], "exact": [True, False, True, False]})
    predicted = pd.DataFrame({"box_id": ["a", "b", "c"], "reading": ["read exactly", "check", "read exactly"]})
    table = evaluation.reading_status_table(scored, predicted).set_index("reading")
    assert table.loc["read exactly", "fields"] == 2 and table.loc["read exactly", "exactly_right"] == 2
    assert table.loc["check", "share"] == 0.0
