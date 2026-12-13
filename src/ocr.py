"""Field reader: crop preparation, Tesseract reading, clean-up rules, patient and date parsing, and the
character error rate that scores every reading option.

The rules are fixed before any reading run:

1. A crop is the field box expanded by `margin` pixels on every side and clamped to the image. Box corners
   follow the labelling guide: x1 and y1 are the first column and row of the box, x2 and y2 are exclusive,
   so image[y1:y2, x1:x2] is exactly the box. A box with fractional corners (from the detector) is rounded
   outwards, so the crop never cuts into the box.
2. Crop preparation follows the project brief in its order: resize the colour crop by `scale` with cubic
   interpolation, convert it to grayscale, apply an optional 5 x 5 Gaussian blur, and apply an optional Otsu
   threshold to white text on black followed by bitwise_not to black text on white. An optional white
   border of `border` pixels goes around the result.
3. Tesseract reads each crop with the LSTM engine (--oem 1) and the English model, in page segmentation
   mode 7 (one line of text) or 6 (a block of lines). In the "tall6" mode, a box taller than TALL_FACTOR
   times the median box height of its class in the selection images is read in mode 6 and every other box
   in mode 7. A class without a limit, because the selection images hold none of its boxes, keeps the
   brief's mode 7.
4. A whitelist limits the characters that Tesseract may return. The whitelists come from the field
   formats (WHITELISTS) and reach Tesseract through a config file, so that the space and the micro sign
   (U+00B5) survive. A class without a whitelist can return any character of the model.
5. The text of a field is the words that Tesseract returns, joined by one space within a line and by a
   line break between lines. The confidence score of a field is the lowest word confidence that Tesseract
   gives; a field with no word gets NO_TEXT_CONFIDENCE. It is Tesseract's own score, not a probability.
   Saved readings are reused only when the reading key (every input that can change the text: reading
   settings, the whitelist characters in use, the model file, the reading code and constants, and the
   Tesseract, pytesseract and OpenCV versions) and the box record (image name and SHA-256, class and
   corners) are the same.
6. Text comparison changes whitespace only: every run of whitespace becomes one space, and the ends are
   trimmed. Case, symbols and characters such as U+00B5 stay exactly as they are; there is no Unicode
   normalisation.
7. The character error rate (CER) of a class is the summed edit distance divided by the summed length of
   the labelled text. The macro CER is the mean over the classes that have boxes. A class without boxes
   is missing (NaN), never zero.
8. Clean-up rules come from the field formats and run on the text after reading (CLEANUP_RULES). A rule
   is kept only if it lowers the edit distance of at least one field and raises it for none.
9. patient_info is split into name, age and sex only when the whole text matches PATIENT_PATTERN and the
   age is between 0 and MAX_AGE; otherwise all three parts stay empty and the raw text is kept. report_date
   gets an ISO date only for the printed format: day, three-letter English month in any letter case, four-digit
   year. The OCR text itself stays as read.
10. The confidence cut-off is the lowest value that flags at least FLAG_SHARE of the wrongly read fields;
    a field is flagged when its confidence score is at or below the cut-off. With no wrongly read field
    there is no cut-off, and no field is flagged.
"""

import datetime
import hashlib
import inspect
import itertools
import json
import math
import os
import re
import subprocess
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytesseract

from src.detector import CLASSES

BRIEF_SETTINGS = {"psm": "7", "scale": 3, "blur": True, "threshold": "otsu", "margin": 0, "border": 0,
                  "model": "apt", "whitelist_classes": [], "rules": []}
PSM_OPTIONS = ["7", "6", "tall6"]
GRID = {"scale": [2, 3, 4], "blur": [True, False], "threshold": ["otsu", "none"], "margin": [0, 2], "border": [0, 10]}
MODEL_OPTIONS = ["apt", "best"]
TALL_FACTOR = 1.6
BLUR_KERNEL = (5, 5)
NO_TEXT_CONFIDENCE = -1.0
MAX_AGE = 120
FLAG_SHARE = 0.8

UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LOWER = "abcdefghijklmnopqrstuvwxyz"
DIGITS = "0123456789"
MICRO = "µ"
# Classes whose text can hold more than one word have the space in the middle of the list.
WHITELISTS = {
    "value": DIGITS + ".,<>",
    "unit": UPPER + LOWER + DIGITS + MICRO + "/%^.()-",
    "patient_info": UPPER + " " + DIGITS + "()/.-'",
    "report_date": UPPER + LOWER + " " + DIGITS + "-/,.",
}

CONFUSABLE_DIGITS = {"S": "5", "$": "5", "O": "0", "B": "8", "l": "1", "I": "1"}
_NUMBER_RUN = re.compile(r"[0-9.,S$OBlI]+")
_AGE_SLOT = re.compile(r"\(([0-9S$OBlI]+)")
_LITRE_END = re.compile(r"(?<=[dm/])[Ii1]$")
PATIENT_PATTERN = re.compile(r"^(?P<name>[A-Z][A-Z .'-]*?) ?\( ?(?P<age>[0-9]{1,3}) ?Y ?/ ?(?P<sex>[MF]) ?\)$")
DATE_PATTERN = re.compile(r"^(?P<day>[0-9]{1,2}) (?P<month>[A-Za-z]{3}) (?P<year>[0-9]{4})$")
MONTHS = {name: number for number, name in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}


# ---------------------------------------------------------------- crop preparation and reading

def crop_bounds(box, margin, width, height):
    """Integer crop corners (x1, y1, x2, y2) for a box expanded by `margin` pixels on every side and clamped
    to an image of the given size. Fractional corners are rounded outwards."""
    x1, y1, x2, y2 = (float(v) for v in box)
    left = max(0, math.floor(x1 - margin))
    top = max(0, math.floor(y1 - margin))
    right = min(width, math.ceil(x2 + margin))
    bottom = min(height, math.ceil(y2 + margin))
    if right <= left or bottom <= top:
        raise ValueError(f"Box {box} has no area inside an image of {width} x {height}")
    return left, top, right, bottom


def prepare_crop(image, box, scale, blur, threshold, margin, border):
    """The prepared crop of one field: a single-channel uint8 image with dark text on a light background."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = crop_bounds(box, margin, width, height)
    crop = image[y1:y2, x1:x2]
    if scale != 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop.copy()
    if blur:
        gray = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)
    if threshold == "otsu":
        _, white_on_black = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        gray = cv2.bitwise_not(white_on_black)
    elif threshold != "none":
        raise ValueError(f"Unknown threshold option: {threshold}")
    if border:
        gray = cv2.copyMakeBorder(gray, border, border, border, border, cv2.BORDER_CONSTANT, value=255)
    return gray


def write_whitelist_configs(folder):
    """One Tesseract config file per whitelisted class; returns {class: path}. The files are UTF-8, and the
    whitelist is the rest of the line after the parameter name, so an inner space is kept."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, characters in WHITELISTS.items():
        path = folder / f"whitelist_{name}"
        path.write_text(f"tessedit_char_whitelist {characters}\n", encoding="utf-8")
        paths[name] = path
    return paths


def words_to_text(data):
    """Field text and confidence score from Tesseract's word table (pytesseract.image_to_data as a dict)."""
    lines, confidences = {}, []
    for i, level in enumerate(data["level"]):
        word = str(data["text"][i]).strip()
        if int(level) != 5 or not word:
            continue
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        lines.setdefault(key, []).append(word)
        confidences.append(float(data["conf"][i]))
    text = "\n".join(" ".join(words) for words in lines.values())
    return text, (min(confidences) if confidences else NO_TEXT_CONFIDENCE), len(confidences)


def read_crop(crop, psm, model=(None, "eng"), whitelist_config=None):
    """Read one prepared crop with Tesseract. `model` is (tessdata folder or None for the installed one,
    language name). Returns (text, confidence score, number of words)."""
    tessdata_dir, lang = model
    config = f"--oem 1 --psm {psm}"
    if tessdata_dir:
        config = f'--tessdata-dir "{tessdata_dir}" ' + config
    if whitelist_config:
        config += f' "{whitelist_config}"'
    data = pytesseract.image_to_data(crop, lang=lang, config=config, output_type=pytesseract.Output.DICT)
    return words_to_text(data)


def tall_limits(boxes):
    """Height above which a box of each class counts as tall: TALL_FACTOR times the class's median height."""
    heights = (boxes["y2"] - boxes["y1"]).groupby(boxes["class_name"]).median()
    return {name: round(TALL_FACTOR * float(h), 2) for name, h in heights.items()}


def box_psm(settings, class_name, height):
    """Page segmentation mode for one box under the given settings."""
    if settings["psm"] != "tall6":
        return settings["psm"]
    limit = settings["tall_limits"].get(class_name)
    if limit is None:
        return "7"
    return "6" if height > limit else "7"


READING_CONSTANTS = {"BLUR_KERNEL": BLUR_KERNEL, "NO_TEXT_CONFIDENCE": NO_TEXT_CONFIDENCE, "TALL_FACTOR": TALL_FACTOR}


def reading_code_sha256():
    """Fingerprint of the code that turns a box into text: every function in READING_FUNCTIONS."""
    return hashlib.sha256("".join(inspect.getsource(f) for f in READING_FUNCTIONS).encode()).hexdigest()


def installed_tessdata_dir(lang="eng"):
    """Folder of the language models that the installed Tesseract uses by default. Tesseract 5 names it in
    the output of --list-langs; for older versions the TESSDATA_PREFIX variable and the usual Linux folders
    are checked for the language file."""
    out = subprocess.run([pytesseract.pytesseract.tesseract_cmd, "--list-langs"], capture_output=True, text=True)
    match = re.search(r'"(.+?)"', out.stdout + out.stderr)
    if match:
        return Path(match.group(1))
    prefix = os.environ.get("TESSDATA_PREFIX")
    candidates = ([Path(prefix), Path(prefix) / "tessdata"] if prefix else []) + sorted(
        Path("/usr/share/tesseract-ocr").glob("*/tessdata")) + [Path("/usr/share/tessdata"), Path("/usr/local/share/tessdata")]
    for folder in candidates:
        if (folder / f"{lang}.traineddata").is_file():
            return folder
    raise RuntimeError("The tessdata folder of the installed Tesseract was not found")


def model_file(models, name):
    """Path of the traineddata file behind a model name in `models` ({name: (tessdata folder or None, lang)})."""
    tessdata_dir, lang = models[name]
    return (Path(tessdata_dir) if tessdata_dir else installed_tessdata_dir(lang)) / f"{lang}.traineddata"


def reading_fingerprint(settings, models):
    """Everything that can change the text read from a box: the reading settings (not the clean-up rules,
    which run on the saved raw text), the whitelist characters of the classes that use one, the SHA-256 of
    the model file, the reading code and constants, and the Tesseract, pytesseract and OpenCV versions."""
    reading = {k: v for k, v in settings.items() if k != "rules" and (k != "tall_limits" or settings["psm"] == "tall6")}
    reading["whitelist_classes"] = sorted(reading.get("whitelist_classes", []))
    return {"settings": reading, "whitelists": {c: WHITELISTS[c] for c in reading["whitelist_classes"]},
            "model_sha256": file_sha256(model_file(models, settings["model"])), "code": reading_code_sha256(),
            "constants": READING_CONSTANTS, "tesseract": str(pytesseract.get_tesseract_version()),
            "pytesseract": pytesseract.__version__, "opencv": cv2.__version__}


def reading_key(settings, models):
    """Full SHA-256 of the reading fingerprint; saved readings are reused only under the same key."""
    return hashlib.sha256(json.dumps(reading_fingerprint(settings, models), sort_keys=True, default=str).encode()).hexdigest()


def file_sha256(path):
    """SHA-256 hash of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _worker_setup():
    # Tesseract runs one thread per process; the pool already uses every CPU core.
    os.environ["OMP_THREAD_LIMIT"] = "1"


def _read_image_boxes(task):
    image_path, image_sha256, rows, settings, model, whitelist_paths = task
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Image not readable: {image_path}")
    results = []
    for row in rows:
        start = time.perf_counter()
        crop = prepare_crop(image, (row["x1"], row["y1"], row["x2"], row["y2"]), settings["scale"], settings["blur"],
                            settings["threshold"], settings["margin"], settings["border"])
        whitelist = whitelist_paths.get(row["class_name"]) if row["class_name"] in settings["whitelist_classes"] else None
        psm = box_psm(settings, row["class_name"], row["y2"] - row["y1"])
        text, confidence, words = read_crop(crop, psm, model, whitelist)
        results.append({"box_id": row["box_id"], "image": row["image"], "image_sha256": image_sha256,
                        "class_name": row["class_name"], "x1": row["x1"], "y1": row["y1"], "x2": row["x2"], "y2": row["y2"],
                        "text": text, "confidence": confidence, "words": words, "psm": psm,
                        "seconds": round(time.perf_counter() - start, 4)})
    return results


READ_COLUMNS = ["box_id", "image", "image_sha256", "class_name", "x1", "y1", "x2", "y2", "text", "confidence",
                "words", "psm", "seconds"]
RECORD_COLUMNS = ["image", "image_sha256", "class_name", "x1", "y1", "x2", "y2"]


def load_reads(path):
    """Saved readings, with empty text kept as an empty string."""
    if not Path(path).exists():
        return pd.DataFrame(columns=READ_COLUMNS)
    return pd.read_csv(path, keep_default_na=False, dtype={"box_id": str, "image": str, "image_sha256": str,
                                                           "class_name": str, "text": str, "psm": str})


def box_records(boxes, images_dir):
    """The record that a saved reading must match: box_id, image name, image SHA-256, class and corners."""
    hashes = {image: file_sha256(Path(images_dir) / image) for image in boxes["image"].unique()}
    records = boxes[["box_id", "image", "class_name", "x1", "y1", "x2", "y2"]].copy()
    records["box_id"] = records["box_id"].astype(str)
    records.insert(2, "image_sha256", records["image"].map(hashes))
    return records


def _same_records(saved, wanted):
    """For each wanted box_id: True when the latest saved reading has the same record."""
    latest = saved.drop_duplicates("box_id", keep="last").set_index("box_id")
    wanted = wanted.set_index("box_id")
    known = latest.reindex(wanted.index)
    same = pd.Series(True, index=wanted.index)
    for column in RECORD_COLUMNS:
        if column in ("x1", "y1", "x2", "y2"):
            same &= pd.to_numeric(known[column], errors="coerce").eq(wanted[column].astype(float))
        else:
            same &= known[column].astype(str).eq(wanted[column].astype(str))
    return same


def cached_reads(boxes, images_dir, settings, models, cache_dir, whitelist_dir, processes=2):
    """Readings of `boxes` (columns box_id, image, class_name, x1, y1, x2, y2) under `settings`. Readings are
    saved to cache_dir/<reading key>.csv image by image as they finish. A box whose latest saved reading has
    the same record (image name and SHA-256, class and corners) is read back instead of read again. Returns
    one row per box, in the order of `boxes`."""
    records = box_records(boxes, images_dir)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{reading_key(settings, models)}.csv"
    saved = load_reads(path)
    if len(saved):
        same = _same_records(saved, records)
        missing = records[~records["box_id"].isin(same[same].index)]
    else:
        missing = records
    if len(missing):
        whitelist_paths = {k: str(v) for k, v in write_whitelist_configs(whitelist_dir).items()}
        tasks = [(Path(images_dir) / image, group["image_sha256"].iloc[0], group.to_dict("records"), settings,
                  models[settings["model"]], whitelist_paths)
                 for image, group in missing.groupby("image", sort=True)]
        first = not path.exists()
        if processes > 1:
            with Pool(processes, initializer=_worker_setup) as pool:
                for results in pool.imap_unordered(_read_image_boxes, tasks):
                    pd.DataFrame(results, columns=READ_COLUMNS).to_csv(path, mode="a", header=first, index=False)
                    first = False
        else:
            for task in tasks:
                pd.DataFrame(_read_image_boxes(task), columns=READ_COLUMNS).to_csv(path, mode="a", header=first, index=False)
                first = False
        saved = load_reads(path)
    latest = saved.drop_duplicates("box_id", keep="last").set_index("box_id")
    out = records[["box_id"]].join(latest[["text", "confidence", "words", "psm", "seconds"]], on="box_id")
    out["confidence"] = out["confidence"].astype(float)
    return out.reset_index(drop=True)


# Every function on the path from a box to its text: the crop, its preparation, the whitelist files, the call to
# Tesseract and its word table, the page segmentation mode, the per-image reader that passes the settings to them,
# and cached_reads, which chooses the model and the whitelist files that the reader gets.
READING_FUNCTIONS = [crop_bounds, prepare_crop, write_whitelist_configs, words_to_text, read_crop, box_psm,
                     _read_image_boxes, cached_reads]


# ---------------------------------------------------------------- reading options

def grid_settings(base):
    """The 48 image-preparation combinations of GRID on top of `base`, in a fixed order."""
    names = list(GRID)
    return [{**base, **dict(zip(names, values))} for values in itertools.product(*(GRID[n] for n in names))]


def settings_changes(settings, reference):
    """Number of settings that differ from the reference settings."""
    return sum(settings.get(k) != reference.get(k) for k in set(settings) | set(reference))


def pick_lowest(scores, default, changes=None):
    """Option with the lowest score. A tie keeps `default`; among other tied options the one with the
    fewest `changes` wins, then the first in order. Missing scores (NaN) never win."""
    valid = {k: v for k, v in scores.items() if v is not None and not math.isnan(v)}
    if not valid:
        raise ValueError("No option has a score")
    best = min(valid.values())
    tied = [k for k, v in valid.items() if v == best]
    if default in tied:
        return default
    return min(tied, key=lambda k: ((changes or {}).get(k, 0), list(scores).index(k)))


def choose_whitelists(cer_without, cer_with):
    """Classes whose whitelist lowers their CER (both arguments: CER by class)."""
    return [c for c in WHITELISTS if c in cer_with.index and c in cer_without.index
            and not math.isnan(cer_with[c]) and not math.isnan(cer_without[c]) and cer_with[c] < cer_without[c]]


# ---------------------------------------------------------------- clean-up rules

def fix_letters_in_numbers(text):
    """Inside a run of number characters that already holds a digit, S or $ becomes 5, O becomes 0, B becomes 8,
    and l or I becomes 1. Runs without a digit, such as words, stay as they are."""
    def fix(match):
        run = match.group(0)
        if not re.search(r"[0-9]", run):
            return run
        return "".join(CONFUSABLE_DIGITS.get(c, c) for c in run)
    return _NUMBER_RUN.sub(fix, text)


def fix_letters_in_age(text):
    """The same swap as fix_letters_in_numbers, only for the age that follows the opening bracket."""
    def fix(match):
        run = match.group(1)
        if not re.search(r"[0-9]", run):
            return match.group(0)
        return "(" + "".join(CONFUSABLE_DIGITS.get(c, c) for c in run)
    return _AGE_SLOT.sub(fix, text)


def fix_litre(text):
    """An I, i or 1 that ends a unit straight after d, m or / becomes l, the litre of dl, ml and U/l."""
    return _LITRE_END.sub("l", text)


CLEANUP_RULES = {
    "letters_in_numbers": (("value", "reference_range"), fix_letters_in_numbers),
    "letters_in_age": (("patient_info",), fix_letters_in_age),
    "litre": (("unit",), fix_litre),
}


def apply_rules(text, class_name, rule_names):
    """Text after the named clean-up rules that cover the field's class, in the order of CLEANUP_RULES. The
    text is whitespace-normalised first."""
    text = normalise_whitespace(text)
    for name, (classes, rule) in CLEANUP_RULES.items():
        if name in rule_names and class_name in classes:
            text = rule(text)
    return text


def rule_effects(reads, rule_name):
    """Fields of the rule's classes whose edit distance to the label the rule lowers (fixed), raises (broken)
    or leaves equal. `reads` needs the columns class_name, text and truth."""
    classes, _ = CLEANUP_RULES[rule_name]
    rows = reads[reads["class_name"].isin(classes)]
    before = [edit_distance(normalise_whitespace(t), normalise_whitespace(g)) for t, g in zip(rows["text"], rows["truth"])]
    after = [edit_distance(apply_rules(t, c, [rule_name]), normalise_whitespace(g))
             for t, c, g in zip(rows["text"], rows["class_name"], rows["truth"])]
    fixed = sum(a < b for a, b in zip(after, before))
    broken = sum(a > b for a, b in zip(after, before))
    changed = sum(apply_rules(t, c, [rule_name]) != normalise_whitespace(t) for t, c in zip(rows["text"], rows["class_name"]))
    return {"rule": rule_name, "classes": ", ".join(classes), "fields": len(rows), "changed": changed,
            "fixed": fixed, "broken": broken, "kept": fixed >= 1 and broken == 0}


# ---------------------------------------------------------------- patient details and dates

def parse_patient_info(text):
    """Name, age and sex from a patient_info text such as 'ASHIM KR SENGUPTA (25Y/M)'. When the text does not
    match the printed format, or the age is above MAX_AGE, all three are None. Nothing is guessed."""
    match = PATIENT_PATTERN.match(normalise_whitespace(text))
    if match and int(match["age"]) <= MAX_AGE:
        return {"patient_name": match["name"].strip(), "age_years": int(match["age"]), "sex": match["sex"],
                "parsed": True}
    return {"patient_name": None, "age_years": None, "sex": None, "parsed": False}


def parse_report_date(text):
    """ISO date (YYYY-MM-DD) for the printed format '12 Feb 2020', with the month in any letter case ('12 feb 2020'
    and '12 FEB 2020' too); None for anything else or an impossible date."""
    match = DATE_PATTERN.match(normalise_whitespace(text))
    month = match["month"].title() if match else None
    if month not in MONTHS:
        return None
    try:
        return datetime.date(int(match["year"]), MONTHS[month], int(match["day"])).isoformat()
    except ValueError:
        return None


# ---------------------------------------------------------------- scoring

def normalise_whitespace(text):
    """Every run of whitespace becomes one space and the ends are trimmed. Nothing else changes."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    return " ".join(str(text).split())


def edit_distance(a, b):
    """Levenshtein distance between two strings: the fewest single-character insertions, deletions and
    substitutions that turn one into the other. Characters are compared as Unicode code points."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def score_reads(reads, text_column="text"):
    """Adds the edit distance, the label length and the exact-match columns to a table with the columns
    class_name, truth and `text_column`."""
    out = reads.copy()
    read = out[text_column].map(normalise_whitespace)
    truth = out["truth"].map(normalise_whitespace)
    out["edits"] = [edit_distance(r, t) for r, t in zip(read, truth)]
    out["length"] = truth.str.len()
    out["exact"] = read == truth
    out["exact_ignoring_spaces"] = read.str.replace(" ", "", regex=False) == truth.str.replace(" ", "", regex=False)
    return out


def class_cer(scored, classes=CLASSES):
    """CER of each class (summed edits / summed label length); NaN for a class without boxes."""
    sums = scored.groupby("class_name")[["edits", "length"]].sum().reindex(classes)
    return (sums["edits"] / sums["length"]).where(sums["length"] > 0).rename("cer")


def macro_cer(cer_by_class):
    """Mean CER over the classes that have boxes."""
    present = cer_by_class.dropna()
    return float(present.mean()) if len(present) else float("nan")


def summary_table(scored, classes=CLASSES):
    """Per-class table: boxes, CER, exact share and space-insensitive exact share; absent classes stay NaN."""
    grouped = scored.groupby("class_name")
    table = pd.DataFrame({"boxes": grouped.size(), "exact": grouped["exact"].mean(),
                          "exact_ignoring_spaces": grouped["exact_ignoring_spaces"].mean()}).reindex(classes)
    table.insert(1, "cer", class_cer(scored, classes))
    return table


# ---------------------------------------------------------------- confidence flag

def choose_cutoff(confidence, incorrect, share=FLAG_SHARE):
    """Lowest cut-off that flags at least `share` of the incorrect fields (flag: confidence <= cut-off).
    Returns None when no field is incorrect."""
    wrong = np.sort(np.asarray(confidence, dtype=float)[np.asarray(incorrect, dtype=bool)])
    if len(wrong) == 0:
        return None
    return float(wrong[math.ceil(round(share * len(wrong), 9)) - 1])


def flag_summary(scored, cutoff, classes=CLASSES):
    """Flagging at a cut-off, overall and by class: fields, incorrect fields, share of all fields flagged,
    share of incorrect fields flagged and share of correct fields flagged without need. A cut-off of None
    (no incorrect field to set it from) flags nothing."""
    flagged = scored["confidence"] <= cutoff if cutoff is not None else pd.Series(False, index=scored.index)
    data = scored.assign(flagged=flagged, incorrect=~scored["exact"])

    def row(d):
        correct = d[~d["incorrect"]]
        wrong = d[d["incorrect"]]
        return pd.Series({"fields": len(d), "incorrect": len(wrong), "flagged": d["flagged"].mean() if len(d) else np.nan,
                          "incorrect_flagged": wrong["flagged"].mean() if len(wrong) else np.nan,
                          "correct_flagged": correct["flagged"].mean() if len(correct) else np.nan})

    by_class = pd.DataFrame({c: row(data[data["class_name"] == c]) for c in classes}).T
    by_class.loc["all"] = row(data)
    return by_class
