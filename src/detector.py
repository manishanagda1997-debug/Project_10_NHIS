"""Field detector: datasets built from the locked split, the training settings fixed before any run, and
the rules that score and compare the detector runs.

The rules are fixed before any training run:

1. Five candidates are compared: YOLOv3u (Ultralytics' YOLOv3 with an anchor-free head, the model the project
   brief names), YOLO26n, YOLO26s, YOLO11n and YOLO11s, each fine-tuned once from its COCO-pretrained weights
   with the same settings (TRAIN_SETTINGS) on the main training images.
2. The selection metric is mAP50-95 over all classes on the main validation images, which is also the
   Ultralytics fitness used for the best checkpoint and for early stopping. Among the candidates within
   SELECTION_TOLERANCE of the best, the one with the fewest parameters is chosen.
3. Predictions are matched to the labelled boxes of one image in two passes. The first pass matches
   boxes of the same class at IoU of at least MATCH_IOU, greedily by descending IoU (ties: higher
   confidence, then lower ground-truth index, then lower prediction index). The second pass matches the
   boxes left over in the same way without regard to class. A prediction left over with IoU of at least
   MATCH_IOU to a matched box is a duplicate; every other prediction left over is extra. A labelled box
   matched in the first pass is found (IoU of at least FOUND_IOU) or loose; one matched in the second
   pass is found under a wrong class; one with no match is missed.
4. The confidence threshold is chosen among the values in SWEEP with the highest micro-F1 over all classes,
   counting first-pass matches as true positives. When several values tie, the one nearest the middle of the
   tied values is used (a tie between two goes to the higher), so the threshold sits away from both edges of
   the best range: a box the detector is less sure of on a new photo is not lost at the top edge, and no
   extra box comes in at the bottom edge.
5. patient_info, report_date and lab_comment appear at most once per photo, so only the most confident
   box of each is kept per image, after the confidence threshold.
6. seed_spread is the largest minus the smallest validation mAP50-95 over the seeds in STABILITY_SEEDS.
7. A fold's threshold is chosen by rule 4 on that fold's own validation images, counting only the classes
   that the fold's training images contain; predictions of other classes are counted separately.
8. Mosaic does not make the text smaller if, for every class with at least MIN_LINES_FOR_RULE measured text
   lines, the 5th percentile of the text-line height in training images augmented by mosaic alone
   (MOSAIC_ALONE) is at least MIN_LINE_RATIO of the same percentile in the training photos at training size.
"""

import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CLASSES = ["patient_info", "report_date", "test_name", "value", "unit", "reference_range", "technology", "lab_comment"]
CANDIDATES = {"yolov3u.pt": "YOLOv3u", "yolo26n.pt": "YOLO26n", "yolo26s.pt": "YOLO26s", "yolo11n.pt": "YOLO11n",
              "yolo11s.pt": "YOLO11s"}
TRAIN_SETTINGS = {
    "imgsz": 1088, "batch": 8, "nbs": 8, "epochs": 150, "patience": 30, "seed": 42, "deterministic": True,
    "optimizer": "AdamW", "lr0": 0.000833, "momentum": 0.9, "warmup_bias_lr": 0.0,
    "fliplr": 0.0, "flipud": 0.0, "mosaic": 0.0, "close_mosaic": 0, "degrees": 0.0, "scale": 0.25,
    "translate": 0.1, "mixup": 0.0, "copy_paste": 0.0, "cache": False, "workers": 2,
}
STABILITY_SEEDS = [42, 1, 2]
SELECTION_TOLERANCE = 0.01
MATCH_IOU = 0.5
FOUND_IOU = 0.7
MIN_CONFIDENCE = 0.001
SWEEP = [round(t, 2) for t in np.arange(0.01, 1.0, 0.01)]
ONE_PER_IMAGE = ["patient_info", "report_date", "lab_comment"]
MIN_LINE_RATIO = 0.9
WHOLE_SHARE = 0.99
LOST_SHARE = 0.1
MOSAIC_ALONE = {"degrees": 0.0, "scale": 0.0, "translate": 0.0}
MIN_LINES_FOR_RULE = 30
DATASET_ROLES = {"train": "train", "validation": "val"}


def sha256_of(path):
    """SHA-256 hash of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def settings_key(settings):
    """Short fingerprint of a run's settings, used to skip runs that are already finished."""
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:16]


def left_out_images(annotations):
    """Images with at least one uncertain box; they stay out of detector training."""
    boxes = annotations[annotations["x1"].notna()]
    return set(boxes.loc[boxes["box_status"] == "uncertain", "image"])


def dataset_images(splits, annotations, column="split"):
    """Training and validation images of one dataset: the main split (column 'split') or a fold
    (column 'fold_P1' and so on). Test images are never included, and images with an uncertain box are
    left out of training."""
    roles = splits.set_index("image")[column]
    if column == "split":
        roles = roles.where(roles != "test", "not_used")
    out = {}
    for role in DATASET_ROLES:
        images = sorted(roles[roles == role].index)
        if role == "train":
            images = [i for i in images if i not in left_out_images(annotations)]
        out[role] = images
    test = set(splits.loc[splits["split"] == "test", "image"])
    if test & set(out["train"] + out["validation"]):
        raise ValueError("A test image would enter a detector dataset")
    return out


def image_exclusions(splits, annotations, columns=("split", "fold_P1", "fold_P2", "fold_P3")):
    """Per split and per fold role: images, images left out of detector training because of an uncertain
    box, and uncertain boxes left out of scoring."""
    out_images = left_out_images(annotations)
    boxes = annotations[annotations["x1"].notna()]
    uncertain = boxes[boxes["box_status"] == "uncertain"].groupby("image").size()
    rows = []
    for column in columns:
        for group, part in splits.groupby(column):
            if group == "not_used":
                continue
            rows.append({"grouping": column, "group": group, "images": len(part),
                         "images_left_out_of_training": int(part["image"].isin(out_images).sum()),
                         "uncertain_boxes_left_out_of_scoring": int(uncertain.reindex(part["image"]).fillna(0).sum())})
    return pd.DataFrame(rows)


def build_dataset(folder, images, image_dir, label_dir, classes=CLASSES):
    """Copy the images and YOLO label files of one dataset into folder/images/<role> and
    folder/labels/<role>, write folder/data.yaml and return a manifest of every copied file."""
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    rows = []
    for role, names in images.items():
        sub = DATASET_ROLES[role]
        (folder / "images" / sub).mkdir(parents=True)
        (folder / "labels" / sub).mkdir(parents=True)
        for name in names:
            image, label = Path(image_dir) / name, Path(label_dir) / (Path(name).stem + ".txt")
            shutil.copy2(image, folder / "images" / sub / name)
            shutil.copy2(label, folder / "labels" / sub / label.name)
            rows.append({"dataset": folder.name, "role": role, "image": name,
                         "image_sha256": sha256_of(image), "label_sha256": sha256_of(label)})
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    (folder / "data.yaml").write_text(f"path: {folder.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n",
                                      encoding="utf-8")
    return pd.DataFrame(rows)


def iou_matrix(a, b):
    """IoU of every box in a against every box in b; boxes are rows of x1, y1, x2, y2."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def ground_truth_box_coverage(truth, prediction):
    """Share of the labelled box covered by the predicted box (intersection area / labelled-box area)."""
    x1, y1 = max(truth[0], prediction[0]), max(truth[1], prediction[1])
    x2, y2 = min(truth[2], prediction[2]), min(truth[3], prediction[3])
    area = (truth[2] - truth[0]) * (truth[3] - truth[1])
    return float(max(0.0, x2 - x1) * max(0.0, y2 - y1) / area) if area > 0 else 0.0


def match_image(truth, predictions):
    """Match the predictions of one image to its labelled boxes (rule 3 of this module).

    truth: class_name, x1, y1, x2, y2. predictions: class_name, confidence, x1, y1, x2, y2.
    Returns the two tables with an outcome, the matched index, IoU and coverage added.
    """
    t = truth.reset_index(drop=True).copy()
    p = predictions.reset_index(drop=True).copy()
    t["outcome"], t["prediction"], t["iou"], t["coverage"] = "missed", -1, 0.0, 0.0
    p["outcome"], p["truth"] = "extra", -1
    if len(t) == 0 or len(p) == 0:
        return t, p
    cols = ["x1", "y1", "x2", "y2"]
    ious = iou_matrix(t[cols].to_numpy(), p[cols].to_numpy())
    conf = p["confidence"].to_numpy()
    same = t["class_name"].to_numpy()[:, None] == p["class_name"].to_numpy()[None, :]
    for first_pass in (True, False):
        free_t = t["prediction"].to_numpy() < 0
        free_p = p["truth"].to_numpy() < 0
        allowed = (ious >= MATCH_IOU) & free_t[:, None] & free_p[None, :]
        if first_pass:
            allowed &= same
        pairs = sorted(zip(*np.nonzero(allowed)), key=lambda ij: (-ious[ij], -conf[ij[1]], ij[0], ij[1]))
        for i, j in pairs:
            if t.at[i, "prediction"] >= 0 or p.at[j, "truth"] >= 0:
                continue
            t.at[i, "prediction"], p.at[j, "truth"] = j, i
            t.at[i, "iou"] = ious[i, j]
            t.at[i, "coverage"] = ground_truth_box_coverage(t.loc[i, cols].to_numpy(float), p.loc[j, cols].to_numpy(float))
            if first_pass:
                t.at[i, "outcome"] = "found" if ious[i, j] >= FOUND_IOU else "loose"
                p.at[j, "outcome"] = "correct"
            else:
                t.at[i, "outcome"], p.at[j, "outcome"] = "wrong_class", "wrong_class"
    matched = t["prediction"].to_numpy() >= 0
    for j in np.nonzero(p["truth"].to_numpy() < 0)[0]:
        if matched.any() and ious[matched, j].max() >= MATCH_IOU:
            p.at[j, "outcome"] = "duplicate"
    return t, p


def match_all(truth, predictions, threshold):
    """Match every image at one confidence threshold; returns the labelled-box and prediction tables."""
    kept = predictions[predictions["confidence"] >= threshold]
    truths, preds = [], []
    for image in sorted(set(truth["image"]) | set(kept["image"])):
        t, p = match_image(truth[truth["image"] == image], kept[kept["image"] == image])
        truths.append(t.assign(image=image))
        preds.append(p.assign(image=image))
    return pd.concat(truths, ignore_index=True), pd.concat(preds, ignore_index=True)


def f1_scores(truth_table, prediction_table, classes=None):
    """Micro-F1 over all fields, macro-F1 over the classes with labelled boxes, and per-class F1.
    A true positive is a labelled box matched in the first pass (found or loose). With `classes`, only
    those classes count, and predictions of any other class are reported as `other_class_predictions`."""
    other = 0
    if classes is not None:
        other = int((~prediction_table["class_name"].isin(classes)).sum())
        truth_table = truth_table[truth_table["class_name"].isin(classes)]
        prediction_table = prediction_table[prediction_table["class_name"].isin(classes)]
    tp = truth_table["outcome"].isin(["found", "loose"])
    rows = []
    for cls in sorted(set(truth_table["class_name"])):
        t = int((tp & (truth_table["class_name"] == cls)).sum())
        n_true = int((truth_table["class_name"] == cls).sum())
        n_pred = int((prediction_table["class_name"] == cls).sum())
        rows.append({"class_name": cls, "tp": t, "fp": n_pred - t, "fn": n_true - t,
                     "f1": 2 * t / (n_true + n_pred) if n_true + n_pred else 0.0})
    per_class = pd.DataFrame(rows, columns=["class_name", "tp", "fp", "fn", "f1"])
    t_all = int(tp.sum())
    micro = 2 * t_all / (len(truth_table) + len(prediction_table)) if len(truth_table) + len(prediction_table) else 0.0
    return {"micro_f1": micro, "macro_f1": float(per_class["f1"].mean()) if len(per_class) else 0.0,
            "tp": t_all, "fp": len(prediction_table) - t_all, "fn": len(truth_table) - t_all,
            "other_class_predictions": other}, per_class


def choose_threshold(truth, predictions, sweep=SWEEP, classes=None):
    """Confidence threshold with the highest micro-F1 (rule 4, or rule 7 with `classes`); among tied values the
    one nearest their middle. Returns the threshold and the full sweep table."""
    rows = []
    for threshold in sweep:
        scores, _ = f1_scores(*match_all(truth, predictions, threshold), classes=classes)
        rows.append({"threshold": threshold, **scores})
    table = pd.DataFrame(rows)
    tied = sorted(table.loc[table["micro_f1"] == table["micro_f1"].max(), "threshold"])
    middle = (tied[0] + tied[-1]) / 2
    best = min(tied, key=lambda t: (abs(t - middle), -t))
    return float(best), table


def trained_classes(annotations, images):
    """Classes with at least one box in the given training images (the class set of rule 7)."""
    boxes = annotations[annotations["x1"].notna() & annotations["image"].isin(images)]
    return [c for c in CLASSES if c in set(boxes["class_name"])]


def optimizer_updates(n_images, batch, nbs, epochs):
    """Batches per epoch, size of the last partial batch and optimizer updates. Ultralytics accumulates
    gradients over max(round(nbs / batch), 1) batches, counted across epochs, so with accumulation the
    updates per epoch are an average."""
    batches = -(-n_images // batch)
    accumulate = max(round(nbs / batch), 1)
    return {"images": n_images, "batch": batch, "nbs": nbs, "accumulate": accumulate, "batches_per_epoch": batches,
            "last_batch_images": n_images - (batches - 1) * batch, "updates_per_epoch": round(batches / accumulate, 3),
            "updates_at_most": batches * epochs // accumulate}


def text_line_heights(gray, strip=24, min_height=3, min_ink=2):
    """Heights in pixels of the printed text lines in a grey field crop. The crop is cut into vertical
    strips `strip` pixels wide, so that a slightly turned line still forms one run of rows; in each strip,
    rows with at least `min_ink` ink pixels (Otsu threshold) form a line, and runs shorter than
    `min_height` rows are left out (table rules, specks, punctuation)."""
    gray = np.asarray(gray, dtype=np.uint8)
    if gray.ndim != 2 or gray.shape[0] < min_height or gray.shape[1] < 2:
        return []
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    heights = []
    for left in range(0, ink.shape[1], strip):
        rows = (ink[:, left:left + strip] > 0).sum(axis=1) >= min_ink
        run = 0
        for is_ink in [*rows, False]:
            if is_ink:
                run += 1
            else:
                if run >= min_height:
                    heights.append(run)
                run = 0
    return heights


def mosaic_decision(photo_lines, augmented_lines):
    """Rule 8: per class, the 5th percentile of text-line height in photos and in augmented images, the
    number of lines, and whether the class meets the rule. Returns the table and whether all classes do."""
    table = pd.DataFrame({
        "photo_lines": photo_lines.groupby("class_name").size(),
        "photo_p5": photo_lines.groupby("class_name")["height_px"].quantile(0.05),
        "augmented_lines": augmented_lines.groupby("class_name").size(),
        "augmented_p5": augmented_lines.groupby("class_name")["height_px"].quantile(0.05),
    }).reindex([c for c in CLASSES if c in set(photo_lines["class_name"])])
    table["ratio"] = table["augmented_p5"] / table["photo_p5"]
    table["counted"] = (table["photo_lines"] >= MIN_LINES_FOR_RULE) & (table["augmented_lines"] >= MIN_LINES_FOR_RULE)
    table["meets_rule"] = ~table["counted"] | (table["ratio"] >= MIN_LINE_RATIO)
    return table, bool(table["meets_rule"].all())


def keep_one_per_image(predictions, classes=ONE_PER_IMAGE):
    """Keep only the most confident box of each single-field class in each image (rule 5)."""
    single = predictions["class_name"].isin(classes)
    top = (predictions[single].sort_values(["image", "class_name", "confidence"], ascending=[True, True, False])
           .groupby(["image", "class_name"]).head(1))
    return pd.concat([predictions[~single], top]).sort_index()


def select_candidate(table, metric="map50_95", tolerance=SELECTION_TOLERANCE):
    """Candidate chosen by rule 2: the fewest parameters among those within `tolerance` of the best
    metric; a tie in parameters goes to the higher metric, then to the order of CANDIDATES."""
    order = {name: i for i, name in enumerate(CANDIDATES.values())}
    close = table[table[metric] >= table[metric].max() - tolerance]
    close = close.assign(order=close["model"].map(order))
    return close.sort_values(["parameters", metric, "order"], ascending=[True, False, True]).iloc[0]["model"]


def seed_spread(values):
    """Largest minus smallest validation mAP50-95 over the stability seeds (rule 6)."""
    return float(np.max(values) - np.min(values))


def yolo_boxes(label_file, width, height, classes=CLASSES):
    """Labelled boxes of one YOLO label file in pixels: class_name, x1, y1, x2, y2."""
    rows = []
    for line in Path(label_file).read_text(encoding="utf-8").split("\n"):
        if line.strip():
            c, x, y, w, h = line.split()
            x, y, w, h = float(x) * width, float(y) * height, float(w) * width, float(h) * height
            rows.append({"class_name": classes[int(c)], "x1": x - w / 2, "y1": y - h / 2, "x2": x + w / 2, "y2": y + h / 2})
    return pd.DataFrame(rows, columns=["class_name", "x1", "y1", "x2", "y2"])


def map_box(box, offset, matrix):
    """Box (x1, y1, x2, y2) moved by `offset` (dx, dy) and transformed by the 3 x 3 `matrix`: the upright
    box around the four transformed corners."""
    x1, y1, x2, y2 = box
    corners = np.array([[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]])
    corners[:, :2] += offset
    out = corners @ np.asarray(matrix, float).T
    out = out[:, :2] / out[:, 2:3]
    return out[:, 0].min(), out[:, 1].min(), out[:, 0].max(), out[:, 1].max()


def visible_part(box, *windows):
    """Part of the box inside all the windows (x1, y1, x2, y2), and its share of the box area."""
    x1, y1, x2, y2 = box
    for w in windows:
        x1, y1, x2, y2 = max(x1, w[0]), max(y1, w[1]), min(x2, w[2]), min(y2, w[3])
    area = (box[2] - box[0]) * (box[3] - box[1])
    share = max(0.0, x2 - x1) * max(0.0, y2 - y1) / area if area > 0 else 0.0
    return (x1, y1, x2, y2), float(share)


def crop_outcome(share, part, min_side=2, max_aspect=100):
    """What the augmentation leaves of a field: whole, clipped, lost or outside the crop. Like Ultralytics,
    a box is lost when no more than LOST_SHARE of its area is left, a side is `min_side` pixels or less, or
    its sides differ by a factor of `max_aspect` or more (a thin sliver at the image edge)."""
    if share <= 0:
        return "outside"
    w, h = part[2] - part[0], part[3] - part[1]
    if share <= LOST_SHARE or w <= min_side or h <= min_side or max(w / h, h / w) >= max_aspect:
        return "lost"
    return "whole" if share >= WHOLE_SHARE else "clipped"


def predictions_table(results, classes=CLASSES):
    """Ultralytics prediction results as one table: image, class_name, confidence and the box in pixels.
    A box with no area (right edge not right of the left edge, or bottom not below the top) cannot hold a
    field and is left out; the number left out is kept in table.attrs["empty_boxes"]."""
    rows = []
    for r in results:
        boxes = r.boxes
        xyxy, conf, cls = (np.asarray(v.cpu() if hasattr(v, "cpu") else v) for v in (boxes.xyxy, boxes.conf, boxes.cls))
        for (x1, y1, x2, y2), c, k in zip(xyxy.reshape(-1, 4), conf.ravel(), cls.ravel()):
            rows.append({"image": Path(r.path).name, "class_name": classes[int(k)], "confidence": float(c),
                         "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)})
    table = pd.DataFrame(rows, columns=["image", "class_name", "confidence", "x1", "y1", "x2", "y2"])
    empty = (table["x2"] <= table["x1"]) | (table["y2"] <= table["y1"])
    table = table[~empty].reset_index(drop=True)
    table.attrs["empty_boxes"] = int(empty.sum())
    return table


def training_log_summary(results_csv):
    """Epochs run, the best epoch by validation mAP50-95 (the Ultralytics fitness) and its value, read
    from the results.csv of a training run."""
    log = pd.read_csv(results_csv)
    log.columns = log.columns.str.strip()
    column = "metrics/mAP50-95(B)"
    best = log.loc[log[column].idxmax()]
    return {"epochs_run": int(log["epoch"].max()), "best_epoch": int(best["epoch"]), "best_map50_95_in_training": float(best[column]),
            "training_minutes": round(float(log["time"].iloc[-1]) / 60, 1)}


def threshold_plateau(table):
    """The record of rule 4 for a sweep table from choose_threshold: the lowest and highest threshold with the best
    micro-F1, the exact middle of that range before rounding to a sweep value, the threshold chosen and its micro-F1."""
    best = table["micro_f1"].max()
    tied = sorted(float(t) for t in table.loc[table["micro_f1"] == best, "threshold"])
    middle = (tied[0] + tied[-1]) / 2
    chosen = min(tied, key=lambda t: (abs(t - middle), -t))
    return {"best_micro_f1": float(best), "tied_low": tied[0], "tied_high": tied[-1], "tied_values": len(tied),
            "midpoint_exact": middle, "selected": chosen,
            "micro_f1_at_selected": float(table.loc[table["threshold"] == chosen, "micro_f1"].iloc[0])}
