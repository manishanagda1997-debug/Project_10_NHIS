"""Tests for the field reader in src/ocr.py, on made-up images and texts.

Run from the project folder:  python -m pytest tests
The tests that call Tesseract are skipped on a machine without the Tesseract engine.
"""

import math
import shutil

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw, ImageFont

from src import ocr

needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract engine not installed")
MICRO = "µ"
GREEK_MU = "μ"


def page_with_text(text, size=(700, 90), font_size=40):
    """White BGR image with black text, like a clean report line."""
    picture = Image.new("RGB", size, "white")
    ImageDraw.Draw(picture).text((15, 20), text, fill="black", font=ImageFont.load_default(size=font_size))
    return cv2.cvtColor(np.array(picture), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- crop bounds

def test_an_integer_box_without_margin_is_cropped_exactly():
    assert ocr.crop_bounds((10, 20, 50, 35), 0, 100, 100) == (10, 20, 50, 35)


def test_the_margin_expands_every_side_and_stops_at_the_image_edge():
    assert ocr.crop_bounds((10, 20, 50, 35), 2, 100, 100) == (8, 18, 52, 37)
    assert ocr.crop_bounds((1, 0, 99, 100), 2, 100, 100) == (0, 0, 100, 100)


def test_fractional_corners_are_rounded_outwards_so_the_crop_never_shrinks():
    left, top, right, bottom = ocr.crop_bounds((10.6, 20.2, 49.1, 34.9), 0, 100, 100)
    assert (left, top, right, bottom) == (10, 20, 50, 35)
    assert left <= 10.6 and top <= 20.2 and right >= 49.1 and bottom >= 34.9


def test_a_box_outside_the_image_is_an_error():
    with pytest.raises(ValueError):
        ocr.crop_bounds((120, 10, 130, 20), 0, 100, 100)


# ---------------------------------------------------------------- crop preparation

def test_the_prepared_crop_has_the_expected_size():
    image = np.full((60, 80, 3), 255, np.uint8)
    crop = ocr.prepare_crop(image, (10, 20, 50, 35), scale=3, blur=True, threshold="otsu", margin=2, border=10)
    assert crop.shape == ((37 - 18) * 3 + 20, (52 - 8) * 3 + 20)
    assert crop.dtype == np.uint8


def test_otsu_gives_black_text_on_white_paper():
    image = np.full((40, 60, 3), 210, np.uint8)
    image[15:25, 20:40] = 40
    crop = ocr.prepare_crop(image, (0, 0, 60, 40), scale=3, blur=True, threshold="otsu", margin=0, border=0)
    assert set(np.unique(crop)) <= {0, 255}
    assert crop[60, 90] == 0
    assert crop[5, 5] == 255


def test_without_threshold_the_crop_stays_grayscale_and_the_border_is_white():
    image = np.full((40, 60, 3), 210, np.uint8)
    image[15:25, 20:40] = 40
    crop = ocr.prepare_crop(image, (0, 0, 60, 40), scale=2, blur=False, threshold="none", margin=0, border=10)
    assert crop[30, 60] == 210 and crop[50, 70] == 40
    assert (crop[:10, :] == 255).all() and (crop[:, -10:] == 255).all()


def test_the_colour_crop_is_resized_before_it_becomes_grayscale():
    image = np.random.default_rng(42).integers(0, 256, (12, 16, 3), dtype=np.uint8)
    resized_first = cv2.cvtColor(cv2.resize(image, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)
    gray_first = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    assert not np.array_equal(resized_first, gray_first)
    crop = ocr.prepare_crop(image, (0, 0, 16, 12), scale=3, blur=False, threshold="none", margin=0, border=0)
    assert np.array_equal(crop, resized_first)
    blurred = ocr.prepare_crop(image, (0, 0, 16, 12), scale=3, blur=True, threshold="none", margin=0, border=0)
    assert np.array_equal(blurred, cv2.GaussianBlur(resized_first, ocr.BLUR_KERNEL, 0))


def test_an_unknown_threshold_option_is_an_error():
    with pytest.raises(ValueError):
        ocr.prepare_crop(np.zeros((10, 10, 3), np.uint8), (0, 0, 10, 10), 1, False, "adaptive", 0, 0)


# ---------------------------------------------------------------- whitespace, Unicode and scoring

def test_whitespace_normalisation_changes_whitespace_only():
    assert ocr.normalise_whitespace("  0.9 -\n 2\t") == "0.9 - 2"
    assert ocr.normalise_whitespace(f"{MICRO}IU/ml") == f"{MICRO}IU/ml"
    assert ocr.normalise_whitespace("gm/dL") == "gm/dL"
    assert ocr.normalise_whitespace(None) == "" and ocr.normalise_whitespace(float("nan")) == ""


def test_edit_distance():
    assert ocr.edit_distance("kitten", "sitting") == 3
    assert ocr.edit_distance("", "abc") == 3 and ocr.edit_distance("abc", "") == 3
    assert ocr.edit_distance("2.14", "2.14") == 0


def test_the_micro_sign_and_the_greek_mu_stay_different_characters():
    assert ocr.edit_distance(f"{MICRO}g/dl", f"{GREEK_MU}g/dl") == 1
    assert ocr.apply_rules(f"{MICRO}g/dl", "unit", list(ocr.CLEANUP_RULES)) == f"{MICRO}g/dl"
    scored = ocr.score_reads(pd.DataFrame({"class_name": ["unit"], "truth": [f"{MICRO}g/dl"], "text": [f"{MICRO}g/dl"]}))
    assert scored["edits"].iloc[0] == 0 and scored["exact"].iloc[0]


def test_class_cer_and_macro_cer():
    reads = pd.DataFrame({"class_name": ["value", "value", "unit"],
                          "truth": ["76", "2.14", "ng/dl"], "text": ["76", "2.1", "ng/di"]})
    scored = ocr.score_reads(reads)
    cer = ocr.class_cer(scored)
    assert cer["value"] == pytest.approx(1 / 6)
    assert cer["unit"] == pytest.approx(1 / 5)
    assert math.isnan(cer["lab_comment"])
    assert ocr.macro_cer(cer) == pytest.approx((1 / 6 + 1 / 5) / 2)


def test_case_and_spacing_count_in_the_cer_but_not_in_the_space_free_match():
    scored = ocr.score_reads(pd.DataFrame({"class_name": ["reference_range", "unit"],
                                           "truth": ["0.9 - 2", "mg/dl"], "text": ["0.9-2", "MG/dl"]}))
    assert list(scored["edits"]) == [2, 2]
    assert list(scored["exact_ignoring_spaces"]) == [True, False]


# ---------------------------------------------------------------- clean-up rules

def test_letters_inside_numbers_become_digits():
    assert ocr.fix_letters_in_numbers("S.7-8.2") == "5.7-8.2"
    assert ocr.fix_letters_in_numbers("$51") == "551"
    assert ocr.fix_letters_in_numbers("O.3-l.2") == "0.3-1.2"
    assert ocr.fix_letters_in_numbers("4.§-12") == "4.§-12"


def test_words_without_digits_are_left_alone():
    text = "DEFICIENCY : <20 ng/ml SUFFICIENCY : 30-100 ng/ml"
    assert ocr.fix_letters_in_numbers(text) == text
    assert ocr.fix_letters_in_numbers("S") == "S"


def test_only_the_age_in_patient_info_is_changed():
    assert ocr.fix_letters_in_age("ASHIM SENGUPTA (S8Y/M)") == "ASHIM SENGUPTA (58Y/M)"
    assert ocr.fix_letters_in_age("ASHIM KR SENGUPTA (25Y/M)") == "ASHIM KR SENGUPTA (25Y/M)"
    assert ocr.fix_letters_in_age("OSBIL (2SY/M)") == "OSBIL (25Y/M)"


def test_the_litre_rule_changes_only_the_last_character_after_d_m_or_slash():
    assert ocr.fix_litre("ng/dI") == "ng/dl"
    assert ocr.fix_litre("U/I") == "U/l"
    assert ocr.fix_litre(f"{MICRO}IU/mi") == f"{MICRO}IU/ml"
    assert ocr.fix_litre(f"{MICRO}IU/ml") == f"{MICRO}IU/ml"
    assert ocr.fix_litre("U/L") == "U/L" and ocr.fix_litre("gm/dL") == "gm/dL"


def test_rules_apply_only_to_their_classes():
    assert ocr.apply_rules("S.7", "test_name", list(ocr.CLEANUP_RULES)) == "S.7"
    assert ocr.apply_rules("S.7", "value", []) == "S.7"
    assert ocr.apply_rules(" S.7 ", "value", ["letters_in_numbers"]) == "5.7"


def test_rule_effects_count_fixed_and_broken_fields():
    reads = pd.DataFrame({"class_name": ["value", "value", "value", "unit"],
                          "truth": ["5.7", "S1", "76", "ng/dl"], "text": ["S.7", "S1", "76", "ng/dI"]})
    effects = ocr.rule_effects(reads, "letters_in_numbers")
    assert (effects["fields"], effects["changed"], effects["fixed"], effects["broken"]) == (3, 2, 1, 1)
    assert effects["kept"] is False
    assert ocr.rule_effects(reads, "litre")["kept"] is True


# ---------------------------------------------------------------- patient details and dates

def test_patient_info_is_split_into_name_age_and_sex():
    assert ocr.parse_patient_info("ASHIM KR SENGUPTA (25Y/M)") == {
        "patient_name": "ASHIM KR SENGUPTA", "age_years": 25, "sex": "M", "parsed": True}
    assert ocr.parse_patient_info(" ASHIM SENGUPTA ( 58Y / M ) ")["age_years"] == 58


@pytest.mark.parametrize("text", ["ASHIM SENGUPTA (58V/M)", "ASHIM SENGUPTA (58Y/™)", "ASHIM SENGUPTA (58Y/m)",
                                  "ASHIM SENGUPTA (255Y/M)", "ASHIM SENGUPTA", "", "(25Y/M)"])
def test_patient_info_that_does_not_match_is_not_guessed(text):
    assert ocr.parse_patient_info(text) == {"patient_name": None, "age_years": None, "sex": None, "parsed": False}


def test_only_the_printed_date_format_becomes_an_iso_date():
    for text in ["12 Feb 2020", "12 feb 2020", "12 FEB 2020", "12 fEB 2020"]:
        assert ocr.parse_report_date(text) == "2020-02-12", text
    assert ocr.parse_report_date(" 2 Feb  2020") == "2020-02-02"
    for text in ["31 Feb 2020", "12 Fob 2020", "12 Fab 2020", "12/02/2020", "12 Feb 20", "12 Febr 2020", ""]:
        assert ocr.parse_report_date(text) is None, text


# ---------------------------------------------------------------- options and selection

def test_the_grid_has_48_distinct_combinations_including_the_brief():
    grid = ocr.grid_settings(ocr.BRIEF_SETTINGS)
    assert len(grid) == 48
    assert len({tuple(sorted((k, str(v)) for k, v in g.items())) for g in grid}) == 48
    assert ocr.BRIEF_SETTINGS in grid


def test_pick_lowest_keeps_the_default_on_a_tie():
    assert ocr.pick_lowest({"7": 0.10, "6": 0.08, "tall6": 0.09}, default="7") == "6"
    assert ocr.pick_lowest({"7": 0.08, "6": 0.08}, default="7") == "7"
    assert ocr.pick_lowest({"a": 0.08, "b": 0.08, "c": 0.09}, default="c", changes={"a": 2, "b": 1}) == "b"
    assert ocr.pick_lowest({"a": float("nan"), "b": 0.2}, default="a") == "b"


def test_a_whitelist_is_chosen_only_when_it_lowers_its_class_cer():
    without = pd.Series({"value": 0.05, "unit": 0.30, "patient_info": 0.04, "report_date": float("nan")})
    with_list = pd.Series({"value": 0.04, "unit": 0.30, "patient_info": 0.06, "report_date": 0.01})
    assert ocr.choose_whitelists(without, with_list) == ["value"]


def test_whitelists_contain_the_micro_sign_and_the_space_where_needed(tmp_path):
    paths = ocr.write_whitelist_configs(tmp_path)
    unit = paths["unit"].read_text(encoding="utf-8")
    assert MICRO in unit and GREEK_MU not in unit
    for name in ["patient_info", "report_date"]:
        characters = paths[name].read_text(encoding="utf-8").split(" ", 1)[1].rstrip("\n")
        assert " " in characters.strip()
    assert " " not in paths["value"].read_text(encoding="utf-8").split(" ", 1)[1].strip()


@needs_tesseract
def test_reading_key_ignores_the_rules_but_not_the_reading_settings():
    models = {"apt": (None, "eng")}
    base = dict(ocr.BRIEF_SETTINGS)
    key = ocr.reading_key(base, models)
    assert len(key) == 64
    assert key == ocr.reading_key({**base, "rules": ["litre"]}, models)
    assert key != ocr.reading_key({**base, "scale": 4}, models)
    assert ocr.reading_key({**base, "whitelist_classes": ["unit", "value"]}, models) == \
        ocr.reading_key({**base, "whitelist_classes": ["value", "unit"]}, models)


@needs_tesseract
def test_reading_key_follows_the_whitelist_characters_in_use(monkeypatch):
    models = {"apt": (None, "eng")}
    with_unit = dict(ocr.BRIEF_SETTINGS, whitelist_classes=["unit"])
    before_used, before_unused = ocr.reading_key(with_unit, models), ocr.reading_key(ocr.BRIEF_SETTINGS, models)
    monkeypatch.setitem(ocr.WHITELISTS, "unit", ocr.WHITELISTS["unit"].replace(MICRO, ""))
    assert ocr.reading_key(with_unit, models) != before_used
    assert ocr.reading_key(ocr.BRIEF_SETTINGS, models) == before_unused


@needs_tesseract
def test_reading_key_follows_the_constants_and_the_whitelist_writer(monkeypatch):
    models = {"apt": (None, "eng")}
    key = ocr.reading_key(ocr.BRIEF_SETTINGS, models)
    monkeypatch.setitem(ocr.READING_CONSTANTS, "BLUR_KERNEL", (3, 3))
    assert ocr.reading_key(ocr.BRIEF_SETTINGS, models) != key


def test_the_code_fingerprint_covers_every_function_on_the_reading_path(monkeypatch):
    path = [ocr.crop_bounds, ocr.prepare_crop, ocr.write_whitelist_configs, ocr.words_to_text, ocr.read_crop,
            ocr.box_psm, ocr._read_image_boxes, ocr.cached_reads]
    assert ocr.READING_FUNCTIONS == path
    full = ocr.reading_code_sha256()
    for function in path:
        monkeypatch.setattr(ocr, "READING_FUNCTIONS", [ocr.edit_distance if f is function else f for f in path])
        assert ocr.reading_code_sha256() != full, function.__name__


@needs_tesseract
def test_the_installed_english_model_is_identified_by_its_file_hash():
    models = {"apt": (None, "eng")}
    path = ocr.model_file(models, "apt")
    assert path.name == "eng.traineddata" and path.is_file()
    assert ocr.reading_fingerprint(ocr.BRIEF_SETTINGS, models)["model_sha256"] == ocr.file_sha256(path)


def test_tall_boxes_use_block_mode_and_a_class_without_a_limit_keeps_line_mode():
    settings = dict(ocr.BRIEF_SETTINGS, psm="tall6", tall_limits={"reference_range": 24.0, "unit": 27.2})
    assert ocr.box_psm(settings, "reference_range", 60) == "6"
    assert ocr.box_psm(settings, "reference_range", 15) == "7"
    assert ocr.box_psm(settings, "lab_comment", 80) == "7"
    assert ocr.box_psm(settings, "report_date", 80) == "7"
    assert ocr.box_psm(dict(ocr.BRIEF_SETTINGS, psm="6"), "lab_comment", 10) == "6"


def test_tall_limits_come_only_from_the_boxes_given():
    boxes = pd.DataFrame({"class_name": ["unit", "unit", "unit", "value"], "y1": [0, 0, 0, 0], "y2": [10, 12, 30, 15]})
    assert ocr.tall_limits(boxes) == {"unit": 19.2, "value": 24.0}


# ---------------------------------------------------------------- confidence flag

def test_the_cutoff_flags_at_least_80_percent_of_wrong_fields():
    confidence = [10, 20, 30, 40, 50, 90, 95]
    incorrect = [True, True, True, True, True, False, False]
    assert ocr.choose_cutoff(confidence, incorrect) == 40
    assert ocr.choose_cutoff([90, 95], [False, False]) is None


def test_a_field_without_text_is_always_flagged():
    scored = ocr.score_reads(pd.DataFrame({"class_name": ["value", "value", "unit"], "truth": ["76", "5", "U/l"],
                                           "text": ["", "5", "U/l"], "confidence": [-1.0, 96.0, 50.0]}))
    summary = ocr.flag_summary(scored, cutoff=ocr.choose_cutoff(scored["confidence"], ~scored["exact"]))
    assert summary.loc["value", "incorrect_flagged"] == 1.0
    assert summary.loc["all", "correct_flagged"] == 0.0
    assert math.isnan(summary.loc["lab_comment", "flagged"])


def test_without_wrong_fields_there_is_no_cutoff_and_nothing_is_flagged():
    scored = ocr.score_reads(pd.DataFrame({"class_name": ["value", "unit"], "truth": ["76", "U/l"],
                                           "text": ["76", "U/l"], "confidence": [12.0, 96.0]}))
    cutoff = ocr.choose_cutoff(scored["confidence"], ~scored["exact"])
    assert cutoff is None
    summary = ocr.flag_summary(scored, cutoff)
    assert summary.loc["all", "flagged"] == 0.0 and summary.loc["all", "incorrect"] == 0
    assert math.isnan(summary.loc["all", "incorrect_flagged"])


# ---------------------------------------------------------------- reading with Tesseract

@needs_tesseract
def test_a_clean_line_is_read_with_its_spaces_kept_by_the_whitelist(tmp_path):
    image = page_with_text("ASHIM KR SENGUPTA (25Y/M)")
    crop = ocr.prepare_crop(image, (0, 0, image.shape[1], image.shape[0]), 1, False, "otsu", 0, 10)
    config = ocr.write_whitelist_configs(tmp_path)["patient_info"]
    text, confidence, words = ocr.read_crop(crop, "7", whitelist_config=str(config))
    assert ocr.normalise_whitespace(text) == "ASHIM KR SENGUPTA (25Y/M)"
    assert words == 4 and 0 <= confidence <= 100


def test_a_word_table_without_words_gives_no_text_and_the_no_text_score():
    table = {"level": [1, 2, 3, 4, 5], "text": ["", "", "", "", " "], "conf": [-1, -1, -1, -1, -1],
             "block_num": [0, 1, 1, 1, 1], "par_num": [0, 0, 1, 1, 1], "line_num": [0, 0, 0, 1, 1]}
    assert ocr.words_to_text(table) == ("", ocr.NO_TEXT_CONFIDENCE, 0)


def test_words_are_joined_by_spaces_within_a_line_and_line_breaks_between_lines():
    table = {"level": [5, 5, 5], "text": ["DEFICIENCY", ":", "<20"], "conf": [91.5, 88.0, 70.2],
             "block_num": [1, 1, 1], "par_num": [1, 1, 1], "line_num": [1, 1, 2]}
    assert ocr.words_to_text(table) == ("DEFICIENCY :\n<20", 70.2, 3)


@needs_tesseract
def test_a_blank_crop_gives_no_text_in_block_mode_and_only_a_zero_score_in_line_mode():
    blank = np.full((60, 200), 255, np.uint8)
    assert ocr.read_crop(blank, "6") == ("", ocr.NO_TEXT_CONFIDENCE, 0)
    assert ocr.read_crop(blank, "7")[1] <= 0


@needs_tesseract
def test_saved_readings_are_reused_and_a_moved_box_is_read_again(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    cv2.imwrite(str(images / "a.jpg"), page_with_text("TOTAL THYROXINE"))
    cv2.imwrite(str(images / "b.jpg"), page_with_text("76  ng/dl"))
    boxes = pd.DataFrame({"box_id": ["a1", "b1", "b2"], "image": ["a.jpg", "b.jpg", "b.jpg"],
                          "class_name": ["test_name", "value", "unit"],
                          "x1": [5, 5, 90], "y1": [10, 10, 10], "x2": [500, 80, 250], "y2": [80, 80, 80]})
    settings = dict(ocr.BRIEF_SETTINGS, scale=1, border=10)
    models = {"apt": (None, "eng")}
    calls = []
    original = ocr._read_image_boxes
    monkeypatch.setattr(ocr, "_read_image_boxes", lambda task: calls.append(len(task[2])) or original(task))
    first = ocr.cached_reads(boxes, images, settings, models, tmp_path / "cache", tmp_path / "wl", processes=1)
    assert list(first["box_id"]) == ["a1", "b1", "b2"] and sum(calls) == 3
    assert "THYROXINE" in first["text"].iloc[0]
    calls.clear()
    again = ocr.cached_reads(boxes, images, settings, models, tmp_path / "cache", tmp_path / "wl", processes=1)
    assert sum(calls) == 0 and again["text"].tolist() == first["text"].tolist()
    moved = boxes.assign(x2=[400, 80, 250])
    ocr.cached_reads(moved, images, settings, models, tmp_path / "cache", tmp_path / "wl", processes=1)
    assert sum(calls) == 1
    calls.clear()
    relabelled = moved.assign(class_name=["test_name", "value", "reference_range"])
    ocr.cached_reads(relabelled, images, settings, models, tmp_path / "cache", tmp_path / "wl", processes=1)
    assert sum(calls) == 1
    calls.clear()
    cv2.imwrite(str(images / "b.jpg"), page_with_text("21  U/l"))
    changed = ocr.cached_reads(relabelled, images, settings, models, tmp_path / "cache", tmp_path / "wl", processes=1)
    assert sum(calls) == 2
    assert "THYROXINE" in changed["text"].iloc[0]
    saved = ocr.load_reads(next((tmp_path / "cache").glob("*.csv")))
    assert set(ocr.RECORD_COLUMNS) <= set(saved.columns)
    assert saved["image_sha256"].str.len().eq(64).all()
