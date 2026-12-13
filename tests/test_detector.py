"""Tests for the detector rules in src/detector.py, on made-up boxes and image tables.

Run from the project folder:  python -m pytest tests
"""

import numpy as np
import pandas as pd
import pytest

from src.detector import (CLASSES, TRAIN_SETTINGS, build_dataset, choose_threshold, dataset_images, f1_scores,
                          ground_truth_box_coverage, image_exclusions, iou_matrix, keep_one_per_image, match_all,
                          match_image, map_box, mosaic_decision, predictions_table, training_log_summary, visible_part, crop_outcome, optimizer_updates, seed_spread, select_candidate, settings_key,
                          text_line_heights, trained_classes, yolo_boxes)


def boxes(rows, confidence=False):
    cols = ["class_name", "confidence", "x1", "y1", "x2", "y2"] if confidence else ["class_name", "x1", "y1", "x2", "y2"]
    return pd.DataFrame(rows, columns=cols)


def make_splits():
    return pd.DataFrame({
        "image": ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg", "f.jpg"],
        "page_id": ["P1", "P1", "P1", "P2", "P2", "P2"],
        "split": ["train", "validation", "test", "train", "validation", "test"],
        "fold_P1": ["held_out", "held_out", "not_used", "train", "validation", "not_used"],
        "fold_P2": ["train", "validation", "not_used", "held_out", "held_out", "not_used"],
        "fold_P3": ["train", "validation", "not_used", "train", "validation", "not_used"]})


def make_annotations(uncertain_image=None):
    rows = []
    for image in ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg", "f.jpg"]:
        rows.append({"image": image, "x1": 1.0, "box_status": "uncertain" if image == uncertain_image else "certain"})
        rows.append({"image": image, "x1": 2.0, "box_status": "certain"})
    return pd.DataFrame(rows)


def test_datasets_never_hold_a_test_image_and_leave_uncertain_images_out_of_training():
    splits, ann = make_splits(), make_annotations(uncertain_image="d.jpg")
    main = dataset_images(splits, ann)
    assert main == {"train": ["a.jpg"], "validation": ["b.jpg", "e.jpg"]}
    fold = dataset_images(splits, ann, column="fold_P1")
    assert fold == {"train": [], "validation": ["e.jpg"]}
    assert dataset_images(splits, ann, column="fold_P2") == {"train": ["a.jpg"], "validation": ["b.jpg"]}


def test_image_exclusions_count_images_and_boxes_per_split_and_fold_role():
    table = image_exclusions(make_splits(), make_annotations(uncertain_image="b.jpg"))
    row = table[(table["grouping"] == "split") & (table["group"] == "validation")].iloc[0]
    assert row["images"] == 2 and row["images_left_out_of_training"] == 1 and row["uncertain_boxes_left_out_of_scoring"] == 1
    fold = table[(table["grouping"] == "fold_P1") & (table["group"] == "held_out")].iloc[0]
    assert fold["images"] == 2 and fold["uncertain_boxes_left_out_of_scoring"] == 1
    assert "not_used" not in set(table["group"])


def test_build_dataset_copies_files_writes_the_yaml_and_a_manifest(tmp_path):
    images, labels = tmp_path / "img", tmp_path / "lab"
    images.mkdir(), labels.mkdir()
    for name in ["a", "b"]:
        (images / f"{name}.jpg").write_bytes(name.encode())
        (labels / f"{name}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    manifest = build_dataset(tmp_path / "main", {"train": ["a.jpg"], "validation": ["b.jpg"]}, images, labels)
    assert (tmp_path / "main" / "images" / "train" / "a.jpg").exists()
    assert (tmp_path / "main" / "labels" / "val" / "b.txt").exists()
    yaml = (tmp_path / "main" / "data.yaml").read_text()
    assert "train: images/train" in yaml and "val: images/val" in yaml and "7: lab_comment" in yaml and "\ntest:" not in yaml
    assert list(manifest["role"]) == ["train", "validation"] and manifest["image_sha256"].str.len().eq(64).all()


def test_iou_and_ground_truth_box_coverage():
    assert iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]]).round(3).tolist() == [[1.0, 0.333, 0.0]]
    assert ground_truth_box_coverage([0, 0, 10, 10], [5, 0, 30, 10]) == 0.5
    assert ground_truth_box_coverage([0, 0, 10, 10], [-5, -5, 20, 20]) == 1.0


def test_matching_sorts_every_outcome():
    truth = boxes([["value", 0, 0, 10, 10], ["unit", 20, 0, 30, 10], ["test_name", 40, 0, 50, 10],
                   ["technology", 60, 0, 70, 10]])
    preds = boxes([["value", 0.9, 0, 0, 10, 10],        # found, IoU 1
                   ["unit", 0.8, 21, 0, 31, 10],        # unit IoU 0.82: found
                   ["value", 0.7, 0, 0, 10, 9],         # second box on the value field: duplicate
                   ["unit", 0.6, 40, 0, 50, 10],        # on the test_name field: wrong class
                   ["value", 0.5, 62, 0, 74, 10],       # technology IoU 0.57 but wrong class: wrong class
                   ["lab_comment", 0.4, 100, 100, 110, 110]], confidence=True)  # extra
    t, p = match_image(truth, preds)
    assert list(t["outcome"]) == ["found", "found", "wrong_class", "wrong_class"]
    assert list(p["outcome"]) == ["correct", "correct", "duplicate", "wrong_class", "wrong_class", "extra"]
    loose_t, _ = match_image(boxes([["value", 0, 0, 10, 10]]), boxes([["value", 0.9, 0, 0, 10, 6]], confidence=True))
    assert loose_t.loc[0, "outcome"] == "loose" and loose_t.loc[0, "coverage"] == pytest.approx(0.6)
    missed_t, _ = match_image(boxes([["value", 0, 0, 10, 10]]), boxes([["value", 0.9, 0, 0, 10, 4]], confidence=True))
    assert missed_t.loc[0, "outcome"] == "missed"


def test_a_wrong_class_box_with_higher_iou_does_not_hide_a_correct_detection():
    truth = boxes([["value", 0, 0, 10, 10]])
    preds = boxes([["unit", 0.9, 0, 0, 10, 10], ["value", 0.8, 0, 0, 10, 8]], confidence=True)
    t, p = match_image(truth, preds)
    assert t.loc[0, "outcome"] == "found" and t.loc[0, "prediction"] == 1
    assert list(p["outcome"]) == ["duplicate", "correct"]


def test_equal_iou_goes_to_the_more_confident_prediction():
    truth = boxes([["value", 0, 0, 10, 10]])
    preds = boxes([["value", 0.4, 0, 0, 10, 9], ["value", 0.6, 0, 1, 10, 10]], confidence=True)
    t, p = match_image(truth, preds)
    assert t.loc[0, "prediction"] == 1 and list(p["outcome"]) == ["duplicate", "correct"]


def test_threshold_sweep_uses_micro_f1_and_takes_the_middle_of_a_tie():
    truth = boxes([["value", 0, 0, 10, 10], ["unit", 20, 0, 30, 10]]).assign(image="x.jpg")
    preds = boxes([["value", 0.9, 0, 0, 10, 10], ["unit", 0.3, 20, 0, 30, 10], ["value", 0.2, 50, 50, 60, 60]],
                  confidence=True).assign(image="x.jpg")
    threshold, table = choose_threshold(truth, preds)
    # Every threshold from 0.21 to 0.30 keeps both correct boxes and drops the extra one: F1 = 1. The middle of the
    # tie is 0.255; 0.25 and 0.26 are equally near, and the tie between them goes to 0.26.
    assert threshold == 0.26 and table["micro_f1"].max() == 1.0
    scores, per_class = f1_scores(*match_all(truth, preds, 0.5))
    assert scores["tp"] == 1 and scores["fn"] == 1 and scores["micro_f1"] == pytest.approx(2 / 3)
    assert set(per_class["class_name"]) == {"value", "unit"}


def test_one_box_rule_works_per_image():
    preds = pd.DataFrame({"image": ["x", "x", "y", "x"], "class_name": ["patient_info", "patient_info", "patient_info", "value"],
                          "confidence": [0.4, 0.9, 0.3, 0.2]})
    kept = keep_one_per_image(preds)
    assert sorted(zip(kept["image"], kept["confidence"])) == [("x", 0.2), ("x", 0.9), ("y", 0.3)]


def test_selection_prefers_the_smaller_model_within_the_tolerance():
    table = pd.DataFrame({"model": ["YOLO26n", "YOLO26s", "YOLO11n", "YOLO11s"], "map50_95": [0.700, 0.708, 0.690, 0.720],
                          "parameters": [2.4e6, 9.5e6, 2.6e6, 9.4e6]})
    assert select_candidate(table) == "YOLO11s"          # only YOLO11s and YOLO26s are within 0.01 of 0.720
    table.loc[0, "map50_95"] = 0.712
    assert select_candidate(table) == "YOLO26n"          # now within 0.01 and the smallest


def test_seed_spread_settings_key_and_fixed_settings():
    assert seed_spread([0.71, 0.69, 0.74]) == pytest.approx(0.05)
    assert settings_key({"a": 1, "b": 2}) == settings_key({"b": 2, "a": 1}) != settings_key({"a": 1, "b": 3})
    assert TRAIN_SETTINGS["nbs"] == TRAIN_SETTINGS["batch"] and TRAIN_SETTINGS["fliplr"] == 0 and TRAIN_SETTINGS["optimizer"] == "AdamW"
    assert TRAIN_SETTINGS["degrees"] == 0.0 and TRAIN_SETTINGS["mosaic"] == 0.0 and TRAIN_SETTINGS["cache"] is False and TRAIN_SETTINGS["warmup_bias_lr"] == 0.0 and TRAIN_SETTINGS["lr0"] == round(0.002 * 5 / (4 + len(CLASSES)), 6)


def test_yolo_label_file_is_read_back_in_pixels(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("3 0.5 0.25 0.2 0.1\n")
    table = yolo_boxes(label, width=1000, height=600)
    assert table.iloc[0]["class_name"] == CLASSES[3]
    assert np.allclose(table.iloc[0][["x1", "y1", "x2", "y2"]].astype(float), [400, 120, 600, 180])


def test_fold_threshold_counts_only_the_classes_the_fold_was_trained_on():
    truth = boxes([["value", 0, 0, 10, 10], ["lab_comment", 20, 0, 30, 10]]).assign(image="x.jpg")
    preds = boxes([["value", 0.9, 0, 0, 10, 10], ["lab_comment", 0.8, 20, 0, 30, 10]], confidence=True).assign(image="x.jpg")
    scores, per_class = f1_scores(*match_all(truth, preds, 0.5), classes=["value"])
    assert scores["micro_f1"] == 1.0 and scores["other_class_predictions"] == 1 and list(per_class["class_name"]) == ["value"]
    threshold, table = choose_threshold(truth, preds, classes=["value"])
    # Every threshold up to 0.90 gives F1 = 1 on the trained class; the middle of 0.01-0.90 is 0.455, so 0.46.
    assert threshold == 0.46 and table["other_class_predictions"].iloc[0] == 1
    ann = pd.DataFrame({"image": ["a", "a", "b"], "class_name": ["value", "unit", "lab_comment"], "x1": [1.0, np.nan, 2.0]})
    assert trained_classes(ann, ["a"]) == ["value"]


def test_optimizer_updates_for_65_images_at_batch_8():
    nbs8 = optimizer_updates(65, 8, 8, 150)
    assert nbs8["batches_per_epoch"] == 9 and nbs8["last_batch_images"] == 1 and nbs8["updates_per_epoch"] == 9
    assert nbs8["updates_at_most"] == 1350
    default = optimizer_updates(65, 8, 64, 150)                       # accumulate 8 batches
    assert default["updates_per_epoch"] == 1.125 and default["updates_at_most"] == 168


def test_text_line_heights_find_each_printed_line_in_every_strip():
    crop = np.full((40, 48), 230, np.uint8)
    crop[5:14, 0:48] = 40           # a 9-row line across both strips
    crop[20:32, 0:20] = 40          # a 12-row line in the first strip only
    crop[36, :] = 40                # a one-row table rule, left out
    assert text_line_heights(crop) == [9, 12, 9]
    assert text_line_heights(np.full((2, 50), 200, np.uint8)) == []


def test_a_slightly_turned_line_keeps_its_height():
    crop = np.full((30, 240), 230, np.uint8)
    for x in range(240):            # a 9-row line that climbs 8 rows across the crop (about 2 degrees)
        top = 14 - round(x * np.tan(np.radians(2)))
        crop[top:top + 9, x] = 40
    heights = text_line_heights(crop)
    assert min(heights) >= 9 and max(heights) <= 10


def test_mosaic_rule_compares_augmented_lines_with_photo_lines():
    photo = pd.DataFrame({"class_name": ["value"] * 40 + ["lab_comment"] * 10, "height_px": [10.0] * 40 + [20.0] * 10})
    good = pd.DataFrame({"class_name": ["value"] * 40 + ["lab_comment"] * 10, "height_px": [9.0] * 40 + [5.0] * 10})
    table, keep = mosaic_decision(photo, good)
    assert keep and not table.loc["lab_comment", "counted"]          # too few lines to count
    bad = good.assign(height_px=[8.5] * 40 + [5.0] * 10)
    assert mosaic_decision(photo, bad)[1] is False                    # 8.5 / 10 = 0.85 < 0.9


def test_mapping_a_box_through_the_mosaic_offset_and_the_affine_matrix():
    shift = np.array([[1.0, 0, -544], [0, 1.0, -544], [0, 0, 1.0]])          # crop the centre of a 2176 canvas
    assert map_box((600, 600, 700, 620), (100, 50), shift) == (156, 106, 256, 126)
    half = np.array([[0.5, 0, 0], [0, 0.5, 0], [0, 0, 1.0]])
    assert map_box((0, 0, 100, 20), (0, 0), half) == (0, 0, 50, 10)


def test_visible_part_and_crop_outcome():
    part, share = visible_part((-50, 0, 50, 10), (0, 0, 1088, 1088))
    assert part == (0, 0, 50, 10) and share == 0.5 and crop_outcome(share, part) == "clipped"
    part, share = visible_part((10, 10, 110, 30), (0, 0, 1088, 1088))
    assert share == 1.0 and crop_outcome(share, part) == "whole"
    part, share = visible_part((-95, 0, 5, 10), (0, 0, 1088, 1088))
    assert crop_outcome(share, part) == "lost"                         # 5 per cent left
    part, share = visible_part((-30, 0, -10, 10), (0, 0, 1088, 1088))
    assert crop_outcome(share, part) == "outside"
    part, share = visible_part((223, -17, 585, 3.5), (0, 0, 1088, 1088))   # a 362 x 3.5 sliver: aspect 103
    assert share > 0.1 and crop_outcome(share, part) == "lost"


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = np.array(xyxy, float), np.array(conf, float), np.array(cls, float)


class _Result:
    def __init__(self, path, boxes):
        self.path, self.boxes = path, boxes


def test_predictions_table_reads_ultralytics_results():
    results = [_Result("/x/a.jpg", _Boxes([[1, 2, 3, 4], [5, 6, 7, 8], [9, 9, 9, 12]], [0.9, 0.2, 0.5], [3, 0, 1])),
               _Result("/x/b.jpg", _Boxes(np.zeros((0, 4)), [], []))]
    table = predictions_table(results)
    assert list(table["image"]) == ["a.jpg", "a.jpg"] and list(table["class_name"]) == ["value", "patient_info"]
    assert table.loc[0, ["x1", "y1", "x2", "y2"]].tolist() == [1, 2, 3, 4] and table.loc[1, "confidence"] == 0.2
    assert table.attrs["empty_boxes"] == 1                       # the box with no width is left out


def test_training_log_summary_finds_the_best_epoch(tmp_path):
    log = tmp_path / "results.csv"
    log.write_text("epoch,time,metrics/mAP50(B),metrics/mAP50-95(B)\n1,10,0.5,0.30\n2,20,0.6,0.42\n3,30,0.7,0.40\n")
    summary = training_log_summary(log)
    assert summary == {"epochs_run": 3, "best_epoch": 2, "best_map50_95_in_training": 0.42, "training_minutes": 0.5}


def test_threshold_plateau_records_the_range_and_its_middle():
    from src.detector import threshold_plateau
    table = pd.DataFrame({"threshold": [0.1, 0.2, 0.3, 0.4, 0.5], "micro_f1": [0.9, 1.0, 1.0, 1.0, 0.8]})
    p = threshold_plateau(table)
    assert (p["tied_low"], p["tied_high"], p["selected"]) == (0.2, 0.4, 0.3)
    assert p["midpoint_exact"] == pytest.approx(0.3) and p["micro_f1_at_selected"] == 1.0
