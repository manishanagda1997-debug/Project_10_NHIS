"""Tests for the fine-tuning helpers in src/ocr_finetune.py, on made-up boxes, images and logs.

Run from the project folder:  python -m pytest tests
The tests marked training_tools call Tesseract's training programs and are skipped where they are missing.
"""

import cv2
import numpy as np
import pandas as pd
import pytest

from src import ocr, ocr_finetune as ft

MICRO = "µ"
GREEK_MU = "μ"
SETTINGS = dict(ocr.BRIEF_SETTINGS, psm="6", margin=2, border=10)
training_tools = pytest.mark.skipif(bool(ft.training_tools_missing()), reason="Tesseract training programs not installed")


def make_boxes():
    rows = []
    for i in range(14):
        rows.append({"box_id": f"img{i:02d}-unit", "image": "a.jpg", "truth": f"{MICRO}g/dl", "x1": 10, "y1": 10, "x2": 60, "y2": 25})
    for i in range(3):
        rows.append({"box_id": f"img{i:02d}-value", "image": "a.jpg", "truth": "76", "x1": 70, "y1": 10, "x2": 90, "y2": 25})
    rows.append({"box_id": "img00-range", "image": "a.jpg", "truth": "DEFICIENCY : <20\nTOXICITY : >100",
                 "x1": 10, "y1": 30, "x2": 150, "y2": 70})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- training lines

def test_multi_line_boxes_are_left_out_and_each_text_is_capped():
    lines = ft.select_lines(make_boxes(), cap=10, seed=42)
    assert not lines["truth"].str.contains("\n").any()
    assert lines["truth"].value_counts().to_dict() == {f"{MICRO}g/dl": 10, "76": 3}
    assert list(lines["box_id"]) == sorted(lines["box_id"])


def test_the_draw_is_fixed_by_the_seed():
    first, again = ft.select_lines(make_boxes(), seed=42), ft.select_lines(make_boxes(), seed=42)
    other = ft.select_lines(make_boxes(), seed=1)
    assert first["box_id"].tolist() == again["box_id"].tolist()
    assert first["box_id"].tolist() != other["box_id"].tolist()


def test_the_draw_does_not_depend_on_the_row_order():
    boxes = make_boxes()
    shuffled = boxes.sample(frac=1, random_state=7)
    assert ft.select_lines(boxes)["box_id"].tolist() == ft.select_lines(shuffled)["box_id"].tolist()


def test_line_counts():
    boxes = make_boxes()
    single = boxes[~boxes["truth"].str.contains("\n")]
    lines = ft.select_lines(boxes)
    held = pd.DataFrame({"truth": [f"{MICRO}g/dl", "pg/ml", "pg/ml", "551"]})
    counts = ft.line_counts(single, lines, held)
    assert counts == {"single_lines_before_cap": 17, "training_lines": 13, "unique_texts": 2, "texts_repeated": 2,
                      "lines_with_micro": 10, "unique_texts_with_micro": 1, "held_out_boxes": 4,
                      "held_out_boxes_with_unseen_text": 3, "held_out_unseen_texts": 2}


def test_the_box_file_carries_the_label_unchanged():
    box = ft.wordstr_box(f"ASHIM KR SENGUPTA (25Y/M) {MICRO}", 300, 45)
    assert box == f"WordStr 0 0 300 45 0 #ASHIM KR SENGUPTA (25Y/M) {MICRO}\n\t 0 0 300 45 0\n"
    assert GREEK_MU not in box


def test_the_expected_crop_size_matches_the_prepared_crop():
    image = np.full((80, 200, 3), 230, np.uint8)
    for box in [(10, 10, 60, 25), (0, 0, 40, 12), (180, 70, 200, 80)]:
        crop = ocr.prepare_crop(image, box, SETTINGS["scale"], SETTINGS["blur"], SETTINGS["threshold"],
                                SETTINGS["margin"], SETTINGS["border"])
        assert ft.expected_crop_size(box, SETTINGS, 200, 80) == (crop.shape[1], crop.shape[0])


def written_lines(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    picture = np.full((80, 200, 3), 230, np.uint8)
    picture[14:22, 15:55] = 40
    cv2.imwrite(str(images / "a.jpg"), picture)
    lines = ft.select_lines(make_boxes())
    files = ft.write_line_files(lines, images, SETTINGS, tmp_path / "lines")
    lstmf = [str((tmp_path / "lines" / b).with_suffix(".lstmf")) for b in lines["box_id"]]
    for path in lstmf:
        open(path, "w").close()
    list_path = ft.write_training_list(lstmf, tmp_path / "list.train")
    return lines, files, list_path


def test_line_files_and_the_training_list_agree_with_the_labels(tmp_path):
    lines, files, list_path = written_lines(tmp_path)
    assert ft.training_list_problems(list_path, lines, files, SETTINGS) == []
    gt = (tmp_path / "lines" / lines["box_id"].iloc[0]).with_suffix(".gt.txt").read_text(encoding="utf-8")
    assert gt == lines["truth"].iloc[0] + "\n"


def test_a_changed_box_file_a_missing_line_and_an_extra_line_are_found(tmp_path):
    lines, files, list_path = written_lines(tmp_path)
    box = (tmp_path / "lines" / lines["box_id"].iloc[0]).with_suffix(".box")
    box.write_text(box.read_text(encoding="utf-8").replace(MICRO, GREEK_MU), encoding="utf-8")
    listed = list_path.read_text(encoding="utf-8").split("\n")
    list_path.write_text("\n".join(listed[1:]), encoding="utf-8")
    problems = ft.training_list_problems(list_path, lines, files, SETTINGS)
    assert any("box file" in p for p in problems)
    assert any("training lines" in p for p in problems)
    extra = pd.concat([lines, lines.iloc[[0]].assign(box_id="validation-unit")], ignore_index=True)
    assert any("training lines" in p for p in ft.training_list_problems(list_path, extra, files, SETTINGS))


def test_the_training_list_is_shuffled_with_the_seed(tmp_path):
    files = [f"/x/line{i}.lstmf" for i in range(20)]
    first = ft.write_training_list(files, tmp_path / "a.txt").read_text().split()
    again = ft.write_training_list(files, tmp_path / "b.txt").read_text().split()
    assert first == again and sorted(first) == sorted(files) and first != files


# ---------------------------------------------------------------- unicharset and training log

def test_unicharset_characters_are_read_from_the_file(tmp_path):
    path = tmp_path / "x.unicharset"
    path.write_text(f"4\nNULL 0 Common 0\nA 5 0,255 Latin 1 0 1 A\n{MICRO} 3 0,255 Common 2 0 2 {MICRO}\n", encoding="utf-8")
    assert ft.unicharset_characters(path) == ["NULL", "A", MICRO]


def test_training_progress_is_read_from_the_log():
    log = ("At iteration 100/100/100, mean rms=0.512%, delta=1.204%, BCER train=3.400%, BWER train=10.512%, "
           "skip ratio=0.000%,  New best BCER = 3.400\n"
           "At iteration 180/200/203, mean rms=0.310%, delta=0.500%, BCER train=1.250%, BWER train=4.000%, "
           "skip ratio=1.500%,\n")
    progress = ft.training_progress(log)
    assert progress.to_dict("records") == [
        {"learning_iteration": 100, "training_iteration": 100, "sample_iteration": 100, "bcer_train_percent": 3.4,
         "skip_ratio_percent": 0.0},
        {"learning_iteration": 180, "training_iteration": 200, "sample_iteration": 203, "bcer_train_percent": 1.25,
         "skip_ratio_percent": 1.5}]


def test_the_declared_settings():
    assert ft.ADDED_CHARACTERS == "\u00b5"
    assert (ft.CAP_PER_TEXT, ft.SEED, ft.PASS_OPTIONS, ft.TARGET_ERROR_RATE) == (10, 42, [2, 4, 6, 8, 10], -1)


# ---------------------------------------------------------------- micro-sign check

@pytest.mark.parametrize("read, passed", [
    (f"{MICRO}g/dl", True), (f"{MICRO}g/di", True), (f"p{MICRO}g/dl", True), (f" {MICRO}g/dl ", True),
    ("g/dl", False), ("pg/dl", False), (f"{GREEK_MU}g/dl", False), ("ug/dl", False), (f"g/dl{MICRO}", False),
    ("", False)])
def test_the_micro_sign_must_sit_where_the_label_has_it(read, passed):
    assert ft.micro_in_place(read, f"{MICRO}g/dl") is passed


def test_the_micro_check_needs_every_micro_sign_and_one_in_the_label():
    assert ft.micro_in_place(f"{MICRO}IU/ml", f"{MICRO}IU/ml") is True
    assert ft.micro_in_place(f"{MICRO}IU/{MICRO}l", f"{MICRO}IU/{MICRO}l") is True
    assert ft.micro_in_place(f"{MICRO}IU/ml", f"{MICRO}IU/{MICRO}l") is False
    assert ft.micro_in_place("ng/dl", "ng/dl") is False


def test_each_call_trains_on_and_converts_the_latest_checkpoint(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(ft, "run", lambda command, log=None: commands.append([str(c) for c in command]) or "")
    for passes in [2, 4]:
        model = ft.train_to_passes(passes, "eng.lstm", "starter", "eng.traineddata", "list.train", tmp_path / "main")
        assert model == tmp_path / "main" / f"passes_{passes}" / "lab.traineddata"
    train, convert, train_again = commands[0], commands[1], commands[2]
    assert train[train.index("--max_iterations") + 1] == "-2"
    assert train_again[train_again.index("--max_iterations") + 1] == "-4"
    assert train[train.index("--old_traineddata") + 1] == "eng.traineddata"
    assert train[train.index("--target_error_rate") + 1] == "-1"
    assert "--learning_rate" not in train and "--reset_learning_rate" not in train and "--eval_listfile" not in train
    assert convert[:2] == ["lstmtraining", "--stop_training"]
    assert convert[convert.index("--continue_from") + 1] == str(tmp_path / "main" / "checkpoints" / "lab_checkpoint")


def test_the_run_summary_reads_the_last_progress_line(tmp_path):
    list_path = tmp_path / "list.train"
    list_path.write_text("a.lstmf\nb.lstmf\nc.lstmf\n", encoding="utf-8")
    log = ("At iteration 2/4/4, mean rms=1.0%, delta=1.0%, BCER train=9.000%, BWER train=9.0%, skip ratio=0.000%,\n"
           "At iteration 3/6/7, mean rms=1.0%, delta=1.0%, BCER train=4.500%, BWER train=9.0%, skip ratio=14.286%,\n")
    assert ft.run_summary(log, list_path, ["x.lstmf"], 2) == {
        "passes": 2, "training_lines": 3, "lines_without_lstmf": 1, "target_iterations": 6, "training_iterations": 6,
        "samples_skipped": 1, "bcer_train_percent": 4.5}


# ---------------------------------------------------------------- keep rule

def test_a_worse_page_cannot_be_made_up_by_the_other_pages():
    unseen = {"P1": (0.040, 0.060), "P2": (0.030, 0.005), "P3": (0.500, 0.300)}
    pooled_better = (0.040 + 0.030 + 0.500) > (0.060 + 0.005 + 0.300)
    decision = ft.keep_decision(0.08, 0.03, unseen)
    assert pooled_better and decision["fine_tuned_kept"] is False
    assert decision["unseen_by_page"]["P1"]["not_worse"] is False and decision["not_worse_on_every_page"] is False


def test_the_reader_is_kept_only_when_validation_and_every_page_agree():
    assert ft.keep_decision(0.08, 0.03, {"P1": (0.04, 0.04), "P2": (0.03, 0.01), "P3": (0.5, 0.4)})["fine_tuned_kept"] is True
    assert ft.keep_decision(0.08, 0.08, {"P1": (0.04, 0.01), "P2": (0.03, 0.01), "P3": (0.5, 0.4)})["fine_tuned_kept"] is False
    assert ft.keep_decision(0.08, 0.03, {})["fine_tuned_kept"] is False


def test_the_decision_can_be_saved_as_json():
    import json
    decision = ft.keep_decision(np.float64(0.08), np.float64(0.03), {"P1": (np.float64(0.04), np.float64(0.02))})
    assert json.loads(json.dumps(decision))["unseen_by_page"]["P1"]["not_worse"] is True


# ---------------------------------------------------------------- Tesseract training programs

@training_tools
def test_the_starter_holds_the_start_characters_plus_the_micro_sign(tmp_path):
    start = ocr.model_file({"apt": (None, "eng")}, "apt")
    try:
        langdata = ft.download_langdata(tmp_path / "langdata")
    except OSError as error:
        pytest.skip(f"langdata files not reachable: {error}")
    _, starter = ft.build_starter(start, langdata, tmp_path / "work", log=tmp_path / "log.txt")
    start_chars = set(ft.unicharset_characters(tmp_path / "work" / "start" / "eng.lstm-unicharset"))
    new_chars = set(ft.model_characters(starter, tmp_path / "unpacked"))
    assert new_chars - start_chars == {MICRO}
    assert GREEK_MU not in new_chars


import pytest


@pytest.mark.parametrize("run_name", ["main", "without_P2"])
def test_a_fresh_run_folder_has_no_checkpoint_pass_model_or_log_of_an_earlier_execution(tmp_path, run_name):
    runs = tmp_path / "ocr_finetune"
    run = runs / run_name
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "lab_checkpoint").write_text("old")
    (run / "checkpoints" / "lab_0.000_164_5840.checkpoint").write_text("old")
    for passes in (2, 10):
        (run / f"passes_{passes}").mkdir()
        (run / f"passes_{passes}" / "lab.traineddata").write_text("old")
    kept = [run / "lines" / "a.lstmf", run / "lines" / "a.gt.txt", run / "starter" / "lab.traineddata",
            runs / f"{run_name}_list.train", runs / "other_run" / "checkpoints" / "lab_checkpoint"]
    for path in kept:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("kept")
    log = runs / f"{run_name}_log.txt"
    log.write_text("old log")
    ft.fresh_run_folder(run, log=log)
    assert not (run / "checkpoints").exists() and not list(run.glob("passes_*")) and not log.exists()
    assert all(path.read_text() == "kept" for path in kept)


def test_cleaning_a_run_folder_that_does_not_exist_is_harmless(tmp_path):
    ft.fresh_run_folder(tmp_path / "never_made", log=tmp_path / "no_log.txt")
    ft.fresh_run_folder(tmp_path / "never_made")


@pytest.mark.parametrize("actual, accepted", [(1360, True), (1359, False), (6800, False), (None, False)])
def test_a_run_must_end_exactly_at_its_target_iteration(actual, accepted):
    assert (ft.check_iterations({"training_iterations": actual, "target_iterations": 1360}) == []) is accepted


def test_a_summary_without_an_iteration_count_is_rejected():
    assert ft.check_iterations({"target_iterations": 1360})
    assert ft.check_iterations({"training_iterations": 1360})


def test_a_summary_without_training_progress_is_rejected(tmp_path):
    listed = tmp_path / "list.train"
    listed.write_text("a.lstmf\nb.lstmf\n")
    summary = ft.run_summary("no training progress in this log", listed, [], 2)
    assert summary["target_iterations"] == 4 and summary["training_iterations"] is None
    assert ft.check_iterations(summary)


def test_an_old_lstmf_is_not_accepted_when_its_conversion_fails_now(tmp_path, monkeypatch):
    png = tmp_path / "line1.png"
    png.write_bytes(b"png")
    old = png.with_suffix(".lstmf")
    old.write_text("from an earlier execution")

    def failing_run(command, log=None):
        raise RuntimeError("tesseract failed")

    monkeypatch.setattr(ft, "run", failing_run)
    made, failed = ft.make_lstmf({"png": [png]})
    assert made == [] and failed == [str(old)] and not old.exists()


def test_a_converted_line_is_made_again_and_accepted(tmp_path, monkeypatch):
    png = tmp_path / "line1.png"
    png.write_bytes(b"png")
    png.with_suffix(".lstmf").write_text("old")

    def converting_run(command, log=None):
        assert not png.with_suffix(".lstmf").exists(), "the old .lstmf must be gone before conversion"
        png.with_suffix(".lstmf").write_text("new")
        return ""

    monkeypatch.setattr(ft, "run", converting_run)
    made, failed = ft.make_lstmf({"png": [png]})
    assert made == [str(png.with_suffix(".lstmf"))] and failed == []
    assert png.with_suffix(".lstmf").read_text() == "new"
