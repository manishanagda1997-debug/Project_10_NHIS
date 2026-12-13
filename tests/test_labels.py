"""Tests for the label helpers in src/labels.py.

Run from the project folder:  python -m pytest tests
"""

import zipfile

import numpy as np
import pandas as pd
import pytest

from src.labels import (
    CLASSES, LOG_COLUMNS, assign_rows, check_exports_agree, check_records, check_review_log, detector_records,
    duplicate_boxes, expected_field_ids, merge_review, read_makesense_csv, read_review_log, read_text_file,
    line_check, read_yolo_zip, stroke_cuts, to_yolo_line, write_text_file,
)


def box(cls, x1, y1, x2, y2, image="page.jpg"):
    return {"image": image, "class_name": cls, "x1": x1, "y1": y1, "x2": x2, "y2": y2}


def vitamin_like_page():
    """Two tests, each with a reference range printed below the test name."""
    return pd.DataFrame([
        box("patient_info", 100, 50, 300, 62),
        box("test_name", 20, 100, 200, 112), box("technology", 250, 100, 300, 112),
        box("value", 350, 100, 370, 112), box("unit", 420, 100, 460, 112),
        box("reference_range", 20, 125, 180, 170),
        box("test_name", 20, 210, 120, 222), box("technology", 250, 211, 300, 223),
        box("value", 350, 212, 375, 224), box("unit", 420, 212, 455, 224),
        box("reference_range", 20, 235, 160, 246),
        box("report_date", 200, 600, 260, 610),
    ])


def test_rows_follow_the_test_names_and_ranges_below_join_their_test():
    rows = assign_rows(vitamin_like_page(), "P3").set_index("field_id")
    assert rows.loc["P3-T01-reference_range", "y1"] == 125
    assert rows.loc["P3-T02-reference_range", "y1"] == 235
    assert rows.loc["P3-T02-value", "x1"] == 350
    assert rows.loc["P3-patient_info", "test_row_id"] == ""


def test_two_boxes_for_one_field_are_rejected():
    page = pd.concat([vitamin_like_page(), pd.DataFrame([box("value", 380, 101, 395, 111)])], ignore_index=True)
    with pytest.raises(ValueError, match="P3-T01-value"):
        assign_rows(page, "P3")


def test_expected_fields_include_every_row_field_even_without_a_box():
    page = vitamin_like_page()
    page = page[~((page["class_name"] == "unit") & (page["y1"] == 212))]
    ids = expected_field_ids(assign_rows(page, "P3"))
    assert "P3-T02-unit" in ids
    assert ids[0] == "P3-patient_info"
    assert len(ids) == 2 + 2 * 5


def test_csv_coordinates_are_exclusive_corners(tmp_path):
    path = tmp_path / "export.csv"
    path.write_text("label_name,bbox_x,bbox_y,bbox_width,bbox_height,image_name,image_width,image_height\n"
                    "value,10,20,30,15,page.jpg,100,80\n")
    b = read_makesense_csv(path).iloc[0]
    assert (b["x1"], b["y1"], b["x2"], b["y2"]) == (10, 20, 40, 35)
    image = np.zeros((80, 100))
    assert image[b["y1"]:b["y2"], b["x1"]:b["x2"]].shape == (15, 30)


def test_yolo_round_trip_and_class_order_check(tmp_path):
    record = {"class_name": "unit", "x1": 10, "y1": 20, "x2": 40, "y2": 35}
    line = to_yolo_line(record, 100, 80)
    assert line.startswith(f"{CLASSES.index('unit')} ")
    zip_path = tmp_path / "labels.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("page.txt", line + "\n")
    yolo = read_yolo_zip(zip_path, {"page.jpg": (100, 80)})
    csv = pd.DataFrame([box("unit", 10, 20, 40, 35)])
    assert check_exports_agree(csv, yolo) == []
    swapped = yolo.assign(class_name="value")
    assert check_exports_agree(csv, swapped) != []


def test_text_file_keeps_typed_text_and_reads_uncertain_notes(tmp_path):
    path = tmp_path / "base_text_P3.txt"
    write_text_file(path, ["P3-patient_info", "P3-T01-value"])
    content = path.read_text(encoding="utf-8").replace("P3-T01-value | ", "P3-T01-value | 2? | uncertain: second digit faint")
    content = content.replace("P3-patient_info | ", "P3-patient_info | RAVI KUMAR (40Y/M)")
    path.write_text(content, encoding="utf-8")
    write_text_file(path, ["P3-patient_info", "P3-T01-value", "P3-T01-unit"])
    entries = read_text_file(path)
    assert entries["P3-patient_info"] == ("RAVI KUMAR (40Y/M)", "certain", "")
    assert entries["P3-T01-value"] == ("2?", "uncertain", "second digit faint")
    assert entries["P3-T01-unit"] == ("", "certain", "")


def test_record_checks_catch_common_mistakes():
    good = {"annotation_id": "a", "image": "page.jpg", "class_name": "value", "x1": 10, "y1": 20, "x2": 40,
            "y2": 35, "raw_text": "76", "visibility_status": "visible_complete",
            "transcription_status": "certain", "uncertainty_note": "", "box_status": "certain", "box_source": "manual"}
    absent = {**good, "annotation_id": "b", "x1": np.nan, "y1": np.nan, "x2": np.nan, "y2": np.nan,
              "raw_text": "", "visibility_status": "not_present", "transcription_status": "not_applicable",
              "box_status": "not_applicable", "box_source": ""}
    sizes = {"page.jpg": (100, 80)}
    assert check_records(pd.DataFrame([good, absent]), sizes) == []
    mistakes = [
        {**good, "annotation_id": "c", "x2": 120},                                  # outside the image
        {**good, "annotation_id": "d", "raw_text": ""},                             # empty certain text
        {**good, "annotation_id": "e", "transcription_status": "uncertain"},       # uncertain without a note
        {**good, "annotation_id": "f", "box_status": "uncertain"},                 # uncertain box without a note
        {**good, "annotation_id": "g", "box_status": ""},                          # missing box state
        {**good, "annotation_id": "h", "visibility_status": "edge_truncated_unreadable"},  # needs uncertain text
        {**absent, "annotation_id": "i", "y2": 30},                                 # one corner left on an absent field
        {**absent, "annotation_id": "j", "raw_text": "76"},                         # text on an absent field
        {**good, "annotation_id": "k", "y1": np.nan},                               # box field missing a corner
    ]
    problems = check_records(pd.DataFrame(mistakes), sizes)
    for rid in "cdefghijk":
        assert any(p.startswith(f"{rid}:") for p in problems), rid


def test_images_with_an_uncertain_box_stay_out_of_detector_records():
    base = {"class_name": "value", "x1": 10, "y1": 20, "x2": 40, "y2": 35, "visibility_status": "visible_complete",
            "box_status": "certain"}
    records = pd.DataFrame([
        {**base, "image": "a.jpg"}, {**base, "image": "b.jpg"},
        {**base, "image": "b.jpg", "class_name": "unit", "box_status": "uncertain"},
        {**base, "image": "c.jpg", "visibility_status": "outside_image", "box_status": "not_applicable",
         "x1": np.nan, "y1": np.nan, "x2": np.nan, "y2": np.nan},
    ])
    usable, left_out = detector_records(records)
    assert left_out == ["b.jpg"]
    assert list(usable["image"]) == ["a.jpg"]

def test_tilted_photo_keeps_each_field_in_its_own_row():
    """Right-hand columns sit 12 px higher than the test names, with rows 18 px apart."""
    rows = []
    for n, y in enumerate([400, 418, 436]):
        rows += [box("test_name", 60, y, 280, y + 14), box("technology", 380, y - 6, 430, y + 8),
                 box("value", 520, y - 9, 545, y + 5), box("unit", 640, y - 12, 680, y + 2),
                 box("reference_range", 720, y - 12, 770, y + 2)]
    tilted = assign_rows(pd.DataFrame(rows), "P1").set_index("field_id")
    assert tilted.loc["P1-T02-unit", "y1"] == 418 - 12
    assert tilted.loc["P1-T03-value", "y1"] == 436 - 9


def test_missing_field_on_a_tilted_photo_uses_the_measured_tilt():
    rows = []
    for n, y in enumerate([400, 418, 436]):
        rows += [box("test_name", 60, y, 280, y + 14), box("technology", 380, y - 6, 430, y + 8),
                 box("value", 520, y - 9, 545, y + 5), box("reference_range", 720, y - 12, 770, y + 2)]
        if n != 1:
            rows.append(box("unit", 640, y - 12, 680, y + 2))
    tilted = assign_rows(pd.DataFrame(rows), "P1").set_index("field_id")
    assert "P1-T02-unit" not in tilted.index
    assert tilted.loc["P1-T03-unit", "y1"] == 436 - 12


def test_several_printed_lines_become_line_breaks_and_survive_a_rewrite(tmp_path):
    path = tmp_path / "base_text_P3.txt"
    write_text_file(path, ["P3-T01-reference_range"])
    content = path.read_text(encoding="utf-8").replace(
        "P3-T01-reference_range | ", "P3-T01-reference_range | DEFICIENCY : <20 ng/ml // TOXICITY : >100 ng/ml")
    path.write_text(content, encoding="utf-8")
    assert read_text_file(path)["P3-T01-reference_range"][0] == "DEFICIENCY : <20 ng/ml\nTOXICITY : >100 ng/ml"
    write_text_file(path, ["P3-T01-reference_range"])
    assert "<20 ng/ml // TOXICITY" in path.read_text(encoding="utf-8")
    assert read_text_file(path)["P3-T01-reference_range"][0].count("\n") == 1


def test_a_printed_line_typed_on_its_own_line_is_rejected(tmp_path):
    path = tmp_path / "base_text_P3.txt"
    path.write_text("P3-T01-reference_range | DEFICIENCY : <20 ng/ml\nINSUFFICIENCY : 20-<30 ng/ml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        read_text_file(path)


def test_export_check_pairs_boxes_one_to_one_and_reports_missing_and_extra_boxes():
    csv = pd.DataFrame([box("value", 10, 20, 40, 35), box("value", 60, 20, 90, 35)])
    assert check_exports_agree(csv, csv.copy()) == []
    one_missing = pd.DataFrame([box("value", 10, 20, 40, 35)])
    problems = check_exports_agree(csv, one_missing)
    assert len(problems) == 1 and "no matching YOLO box" in problems[0]
    extra = pd.concat([csv, pd.DataFrame([box("unit", 120, 20, 150, 35)])], ignore_index=True)
    problems = check_exports_agree(csv, extra)
    assert len(problems) == 1 and "no matching CSV box" in problems[0]
    # Two CSV boxes near one YOLO box: only one can pair, so both leftovers are reported.
    near_one = pd.DataFrame([box("value", 10, 20, 40, 35), box("value", 11, 21, 41, 36)])
    far = pd.DataFrame([box("value", 10, 20, 40, 35), box("value", 200, 20, 230, 35)])
    assert len(check_exports_agree(near_one, far)) >= 2


def test_identical_boxes_of_one_class_are_rejected_as_duplicates():
    twice = pd.DataFrame([box("value", 10, 20, 40, 35), box("value", 10, 20, 40, 35)])
    problems = check_exports_agree(twice, twice.copy())
    assert any("cover the same area" in p for p in problems)
    other_class = pd.DataFrame([box("value", 10, 20, 40, 35), box("unit", 10, 20, 40, 35)])
    assert duplicate_boxes(other_class) == []


def test_review_file_reads_image_checks_states_and_notes(tmp_path):
    from src.labels import read_review_file
    path = tmp_path / "pilot_review.txt"
    path.write_text(
        "# comment\n"
        "IMAGE thyrocare_0_7791 | checked\n"
        "thyrocare_0_7791-P2-T01-test_name | LKALINE PHOSPHATASE | edge_truncated_readable\n"
        "thyrocare_0_7791-P2-T02-test_name | ILIRUBIN - TOTAL | edge_truncated_unreadable | uncertain: first letter half cut\n"
        "thyrocare_0_5608-P3-report_date | 12 Feb 2020 | visible_complete | note: size flag; the box fits the date\n"
        "thyrocare_0_5608-P3-T01-value | 21 | visible_complete | box uncertain: lower edge blurred\n",
        encoding="utf-8")
    images, fields = read_review_file(path)
    assert images == {"thyrocare_0_7791": "checked"}
    assert fields["thyrocare_0_7791-P2-T01-test_name"]["visibility_status"] == "edge_truncated_readable"
    assert fields["thyrocare_0_7791-P2-T02-test_name"]["transcription_status"] == "uncertain"
    assert fields["thyrocare_0_5608-P3-report_date"]["notes"] == ["size flag; the box fits the date"]
    assert fields["thyrocare_0_5608-P3-T01-value"]["box_status"] == "uncertain"
    path.write_text("thyrocare_0_1-P1-T01-value | 76 | visible\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown state"):
        read_review_file(path)


def page_with_letter():
    """Light paper with one dark letter-like block at rows 20-29 and columns 30-49, blurred at its border."""
    gray = np.full((60, 100), 200, np.uint8)
    gray[20:30, 30:50] = 60
    gray[19, 30:50] = gray[30, 30:50] = 150
    return gray


def test_stroke_check_ignores_blur_but_finds_a_cut_stroke():
    gray = page_with_letter()
    assert stroke_cuts(gray, (29, 19, 51, 31)) == {}
    assert stroke_cuts(gray, (30, 20, 50, 30)) == {}
    assert stroke_cuts(gray, (30, 20, 50, 29)) == {"bottom": 20}
    assert stroke_cuts(gray, (31, 20, 50, 30)) == {"left": 10}
    assert stroke_cuts(gray, (0, 20, 50, 30)) == {}


def text_row(gray, x1, x2, top, bottom, tilt=0):
    """Dark 'letters' 6 px wide with 3 px gaps; each letter sits `tilt` rows higher per 200 px to the right."""
    for x in range(x1, x2, 9):
        shift = (x - x1) * tilt // 200
        gray[top - shift:bottom - shift, x:x + 6] = 60


def ruled_line(gray, x1, x2, row, tilt=0):
    """A light one-pixel line that rises `tilt` rows per 200 px to the right."""
    for x in range(x1, x2):
        gray[row - (x - x1) * tilt // 200, x] = 120


def test_line_check_separates_a_line_from_the_characters():
    gray = np.full((60, 200), 200, np.uint8)
    text_row(gray, 20, 180, 22, 32)
    ruled_line(gray, 0, 200, 17)
    assert line_check(gray, (15, 16, 185, 34)) == {
        "top": {"category": "line_separable", "line_row": 17, "char_row": 22, "rows_between": 4}}
    assert line_check(gray, (15, 20, 185, 34)) == {}


def test_line_check_finds_the_corner_of_a_tilted_line():
    gray = np.full((70, 220), 200, np.uint8)
    text_row(gray, 20, 200, 20, 32, tilt=3)
    ruled_line(gray, 0, 220, 34, tilt=3)
    result = line_check(gray, (15, 13, 205, 35))
    assert result["bottom"]["category"] == "corner_of_tilted_line"
    assert result["bottom"]["rows_between"] < 1


def test_line_check_does_not_take_characters_for_a_line():
    gray = np.full((50, 120), 200, np.uint8)
    text_row(gray, 10, 110, 20, 31)
    gray[28:31, 10:110] = 60          # characters joined along their base
    assert line_check(gray, (8, 18, 112, 33)) == {"bottom": {
        "category": "not_a_line", "line_row": None, "char_row": None, "rows_between": None}}


def moved_records():
    rows = []
    for i, (cls, x1, y1, x2, y2) in enumerate([("value", 10, 10, 40, 22), ("unit", 60, 10, 90, 22), ("value", 10, 40, 40, 52)]):
        rows.append({"annotation_id": f"img-F{i}", "image": "img.jpg", "page_id": "P1", "field_id": f"F{i}",
                     "class_id": 0, "class_name": cls, "test_row_id": "", "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                     "raw_text": "base", "visibility_status": "visible_complete", "transcription_status": "certain",
                     "uncertainty_note": "", "box_status": "certain", "box_source": "transferred", "review_flags": ""})
    return pd.DataFrame(rows)


def test_review_merge_keeps_one_pixel_fixes_and_applies_decisions():
    moved = moved_records()
    exported = pd.DataFrame([box("value", 10, 10, 40, 23, "img.jpg"), box("unit", 60, 10, 90, 22, "img.jpg")])
    decisions = {"img-F2": {"raw_text": "", "visibility_status": "outside_image", "transcription_status": "certain",
                            "box_status": "certain", "notes": []},
                 "img-F1": {"raw_text": "mg/dl", "visibility_status": "edge_truncated_readable",
                            "transcription_status": "uncertain", "box_status": "certain", "notes": ["text: last letter faint"]}}
    final, (pairs, moved_only, exported_only) = merge_review(moved, exported, decisions)
    final = final.set_index("field_id")
    assert len(pairs) == 2 and list(moved_only) == [2] and not exported_only
    assert final.loc["F0", "y2"] == 23 and final.loc["F0", "box_source"] == "corrected"
    assert final.loc["F1", "box_source"] == "transferred" and final.loc["F1", "raw_text"] == "mg/dl"
    assert final.loc["F1", "uncertainty_note"] == "text: last letter faint"
    assert pd.isna(final.loc["F2", "x1"]) and final.loc["F2", "transcription_status"] == "not_applicable"


def test_review_log_must_match_the_final_records(tmp_path):
    records = moved_records()
    empty = {c: "" for c in LOG_COLUMNS}
    log = pd.DataFrame([
        {**empty, "image": "img.jpg", "field_id": "F0", "check": "pilot second check", "issue": "cut", "outcome": "changed",
         "decision": "widened", "box_before": "10 10 40 21", "box_after": "10 10 40 22"},
        {**empty, "image": "img.jpg", "field_id": "F1", "check": "base second check", "issue": "spelling", "outcome": "changed",
         "decision": "typed as printed", "raw_text_before": "not retained", "raw_text_after": "base"},
    ], columns=LOG_COLUMNS)
    log.to_csv(tmp_path / "log.csv", index=False)
    assert check_review_log(read_review_log(tmp_path / "log.csv"), records) == []
    log.loc[0, "box_after"] = "10 10 40 23"
    log.loc[1, "outcome"] = "maybe"
    assert any("outcome" in p for p in check_review_log(log, records))
    log.loc[1, "outcome"] = "changed"
    log.loc[1, "visibility_after"] = "edge_truncated_readable"
    problems = check_review_log(log, records)
    assert problems == ["img.jpg|F0: logged box_after '10 10 40 23' but the records hold '10 10 40 22'",
                        "img.jpg|F1: logged visibility_after 'edge_truncated_readable' but the records hold 'visible_complete'"]
