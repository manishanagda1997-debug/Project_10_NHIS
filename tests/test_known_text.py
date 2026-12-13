"""Tests of the known-text check (src/known_text.py)."""

import pandas as pd

from src import known_text as kt

RECORD = {
    "known": {"technology": {"C.L.I.A": 10, "PHOTOMETRY": 9, "CALCULATED": 2},
              "unit": {"µg/dl": 5, "mg/dl": 5, "µIU/ml": 4, "U/l": 4, "U/L": 1},
              "test_name": {"VITAMIN B-12": 3, "TOTAL THYROXINE (T4)": 3, "BILIRUBIN - TOTAL": 2},
              "reference_range": {"60-200": 3, "< 55": 2, "4.5-12": 3},
              "lab_comment": {"SUGGESTING THYRONORMALCY": 2}},
    "row_known": {"TOTAL THYROXINE (T4)": {"unit": "µg/dl", "technology": "C.L.I.A", "reference_range": "4.5-12"}},
}
K = kt.KnownText(RECORD)


def one(class_name, text, left=False, right=False, expected=None):
    return K.known_text(class_name, text, left, right, expected)


def test_misreads_of_the_technology_become_the_known_text():
    for read in ["CLLA", "C.LIA", "C.L.1.A", "C.L.LA", "CLIA"]:
        assert one("technology", read)[:2] == ("C.L.I.A", kt.CORRECTED)
    assert one("technology", "C.L.I.A")[:2] == ("C.L.I.A", kt.READ_EXACTLY)


def test_a_tie_is_settled_by_the_test_row_or_marked_for_checking():
    assert one("unit", "ug/dl")[1] == kt.CHECK
    assert one("unit", "ug/dl", expected="µg/dl")[:2] == ("µg/dl", kt.CORRECTED_ROW)


def test_digits_never_change_into_other_digits():
    assert one("reference_range", "60-250")[1] == kt.CHECK
    assert one("reference_range", "< SS")[:2] == ("< 55", kt.CORRECTED)
    assert one("test_name", "TOTAL THYROXINE (74)")[:2] == ("TOTAL THYROXINE (T4)", kt.CORRECTED)


def test_a_field_cut_by_the_photo_edge_shows_only_what_is_visible():
    shown, status, full, _ = one("test_name", "IN B-12", left=True)
    assert (shown, status, full) == ("IN B-12", kt.CUT, "VITAMIN B-12")
    # A half-visible letter at the edge is not turned into a guessed letter.
    assert one("test_name", "JILIRUBIN - TOTAL", left=True)[0] == "ILIRUBIN - TOTAL"
    # The same text away from the edge is not taken as cut.
    assert one("test_name", "IN B-12")[1] == kt.CHECK


def test_unknown_text_is_kept_as_read_and_marked():
    assert one("technology", "NEPHELOMETRY")[:2] == ("NEPHELOMETRY", kt.CHECK)


def test_values_need_agreeing_readings_and_a_fitting_width():
    assert K.free_text("value", "551", False, 21, 11, ["551", "551"])[1] == kt.FREE
    assert K.free_text("value", "351", False, 21, 11, ["551", "351"])[1] == kt.CHECK
    assert K.free_text("value", "5", False, 21, 11, ["5", "5"])[1] == kt.CHECK
    assert K.free_text("value", "551", True, 21, 11, ["551", "551"])[1] == kt.CHECK


def test_dates_and_patient_lines():
    assert K.free_text("report_date", "12 Fab 2020", False, 60, 10)[:2] == ("12 Feb 2020", kt.CORRECTED)
    assert K.free_text("patient_info", "ASHIM SENGUPTA (SBY/M)", False, 150, 12)[1] == kt.CHECK
    assert K.free_text("patient_info", "ASHIM SENGUPTA (58Y/M)", False, 150, 12)[1] == kt.FREE


def test_check_uses_the_test_name_of_the_row_only_when_it_was_read_exactly():
    rows = [("test_name", 1, 60, 400, 280, 413, "TOTAL THYROXINE (T4)", ""), ("unit", 1, 590, 400, 630, 413, "ug/dl", ""),
            ("technology", 1, 380, 400, 430, 413, "C.LLA", ""), ("value", 1, 500, 400, 512, 413, "5", "5 | 5")]
    fields = pd.DataFrame(rows, columns=["class_name", "row", "x1", "y1", "x2", "y2", "text", "second_reads"])
    fields["flagged"] = False
    out = K.check(fields, 800, 600)
    assert list(out["text"]) == ["TOTAL THYROXINE (T4)", "µg/dl", "C.L.I.A", "5"]
    assert list(out["reading"]) == [kt.READ_EXACTLY, kt.CORRECTED_ROW, kt.CORRECTED, kt.FREE]
    assert list(out["ocr_text"]) == ["TOTAL THYROXINE (T4)", "ug/dl", "C.LLA", "5"]
    assert out.loc[3, "readings_agree"] == True and all(out["reason"].str.len() > 0)
    # A corrected test name does not settle the unit: no chain of corrections.
    chained = fields.assign(text=["TOTAL THYROXINE (74)", "ug/dl", "C.LLA", "5"])
    out = K.check(chained, 800, 600)
    assert list(out["reading"][:2]) == [kt.CORRECTED, kt.CHECK] and out.loc[1, "text"] == "ug/dl"


def test_a_unit_prefix_is_never_changed_by_edit_distance_alone():
    # Even a unit that keeps its prefix is corrected only through an exactly read test name.
    k = kt.KnownText({"known": {"unit": {"pg/ml": 3, "ng/ml": 3}}, "row_known": {}})
    assert k.known_text("unit", "pa/ml", False, False)[1] == kt.CHECK
    assert k.known_text("unit", "pa/ml", False, False, expected="pg/ml")[:2] == ("pg/ml", kt.CORRECTED_ROW)
    # u for µ is a prefix change: only through an exactly read test name.
    status, why = one("unit", "uIU/ml")[1], one("unit", "uIU/ml")[3]
    assert status == kt.CHECK and "prefix" in why
    assert one("unit", "uIU/ml", expected="µIU/ml")[:2] == ("µIU/ml", kt.CORRECTED_ROW)
    # A change of case is not a change of prefix, but it is still a correction, so it needs the row too.
    assert "prefix" not in one("unit", "u/l")[3]
    assert one("unit", "u/l", expected="U/l")[:2] == ("U/l", kt.CORRECTED_ROW)


def test_leave_one_photo_out_lists(tmp_path):
    import json
    (tmp_path / "data" / "ground_truth").mkdir(parents=True)
    (tmp_path / "data" / "labels").mkdir(parents=True)
    (tmp_path / "data" / "splits").mkdir(parents=True)
    truth = pd.DataFrame({"annotation_id": ["a-1", "b-1"], "image": ["a.jpg", "b.jpg"], "class_name": ["technology"] * 2,
                          "test_row_id": ["T1", "T1"], "truth": ["C.L.I.A", "PHOTOMETRY"]})
    truth.to_csv(tmp_path / "data" / "ground_truth" / "fields.csv", index=False)
    pd.DataFrame({"annotation_id": ["a-1", "b-1"], "visibility_status": ["visible_complete"] * 2}).to_csv(
        tmp_path / "data" / "labels" / "annotations.csv", index=False)
    pd.DataFrame({"image": ["a.jpg", "b.jpg"], "split": ["train", "train"]}).to_csv(tmp_path / "data" / "splits" / "splits.csv", index=False)
    assert set(kt.build(tmp_path)["known"]["technology"]) == {"C.L.I.A", "PHOTOMETRY"}
    record = kt.build(tmp_path, exclude_images=["a.jpg"])
    assert set(record["known"]["technology"]) == {"PHOTOMETRY"} and record["excluded_photos"] == ["a.jpg"]


def test_photo_advice_names_cut_fields_small_print_and_checks():
    from src import app_helpers as ah

    fields = pd.DataFrame({"class_name": ["test_name", "unit", "value"], "x1": [0, 590, 500], "y1": [400, 400, 400],
                           "x2": [56, 630, 520], "y2": [411, 411, 411], "text": ["IN B-12", "pg/ml", "551"],
                           "reading": [kt.CUT, kt.READ_EXACTLY, kt.CHECK], "known_full_text": ["VITAMIN B-12", None, None]})
    advice = ah.photo_advice(fields)
    assert len(advice) == 3
    assert '"IN B-12", part of "VITAMIN B-12"' in advice[0]
    assert "11 pixels" in advice[1]
    assert advice[2].startswith("1 cell could not be read")
    sharp = fields.assign(y2=430, reading=kt.READ_EXACTLY)
    assert ah.photo_advice(sharp) == []


def test_a_date_loses_the_marks_at_its_ends_but_needs_agreeing_readings():
    assert K.free_text("report_date", "12 Feb 2020)", False, 60, 10, ["12 Feb 2020", "|12 Feb 2020"])[:2] == ("12 Feb 2020", kt.CORRECTED)
    assert K.free_text("report_date", "12 Feb 2020)", False, 60, 10, ["12 Feb 2021", "12 Feb 2020"])[1] == kt.CHECK


def test_a_patient_line_needs_agreeing_readings():
    line = "ASHIM SENGUPTA (58Y/M)"
    assert K.free_text("patient_info", line, False, 150, 12, [line, line])[1] == kt.FREE
    assert K.free_text("patient_info", "ASMIM SENGUPTA (58Y/M)", False, 150, 12, ["ASMIM SENGUPTA (58Y/M)", line])[1] == kt.CHECK


def test_a_box_at_the_photo_edge_gets_a_note_even_when_marked_check():
    rows = [("reference_range", 1, 0, 400, 120, 440, "BNCY 1 <20 ng/ml", ""), ("unit", 1, 590, 400, 630, 413, "ng/ml", "")]
    fields = pd.DataFrame(rows, columns=["class_name", "row", "x1", "y1", "x2", "y2", "text", "second_reads"]).assign(flagged=False)
    out = K.check(fields, 800, 600)
    assert out.loc[0, "reading"] == kt.CHECK and out.loc[0, "note"].startswith("cut at the left edge")
    assert out.loc[1, "note"] == ""


def test_a_low_confidence_date_is_checked_even_when_the_three_readings_agree():
    shown, status, reason, agree = K.free_text("report_date", "12 Feb 2020", True, 60, 10,
                                               ["12 Feb 2020", "12 Feb 2020"])
    assert (shown, status, reason, agree) == ("12 Feb 2020", kt.CHECK, "low OCR confidence", True)
    assert K.free_text("report_date", "12 Fab 2020", True, 60, 10)[1] == kt.CHECK
