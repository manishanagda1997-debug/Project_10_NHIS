"""Fine-tuning Tesseract's English LSTM model on line crops of the development images.

The rules are fixed before any training run:

1. Training lines are the single-line labelled boxes (no line break in the label) of the development images
   given to select_lines. A validation box, a final test box or a box of a held-out page is never a training line.
2. Each unique transcription gives at most CAP_PER_TEXT lines, drawn with SEED from its boxes sorted by box_id.
3. Each line is prepared with the chosen crop settings (ocr.prepare_crop) and saved as a PNG next to its label
   (.gt.txt) and a WordStr box file that covers the whole crop. The label is written exactly as labelled.
4. The character set of every fine-tuned model is the start model's LSTM character set plus ADDED_CHARACTERS
   (U+00B5 MICRO SIGN). It is declared here and never read from the labels.
5. The start model's word, punctuation and number lists go into the new model unchanged.
6. lstmtraining continues from the start model's LSTM with the new starter traineddata and the start model as
   --old_traineddata. It keeps the learning rates stored in the start model: lstmtraining applies --learning_rate
   to a model it continues from only together with --reset_learning_rate, and neither flag is given.
   --target_error_rate -1 means that only the iteration count ends training, and no eval list is given, so no
   validation line steers it. The training list is shuffled with SEED.
7. Each run starts from the start model in a cleared run folder (fresh_run_folder) and is trained on, without
   restarting, to each pass count in PASS_OPTIONS in turn; every pass count must end exactly at its target
   iteration (check_iterations). A pass is the number
   of files in the training list (each file holds one line), so n passes end at training iteration n times that
   number (--max_iterations -n); a line the trainer cannot use is not counted. After each pass count the latest
   checkpoint is converted to a model with --stop_training.
8. Pass count: the main run trains to every pass count in PASS_OPTIONS, and the pass count with the lowest
   macro CER on the boxes of the training photos that are not training lines (chosen reading settings and
   clean-up rules) is used; a tie goes to the fewer passes. The validation photos are not read for this choice;
   they are used once, for the keep decision of rule 9. Each fold run trains to that pass count. The micro sign
   is not a gate: the known-text check of src/known_text.py restores µ in units from the unit list of the
   training photos, which shows nothing about the model itself, so micro_in_place still reports how often the
   model writes µ.
9. The fine-tuned reader is kept only if its validation macro CER is lower than the stock configuration's, and,
   on every held-out page separately, its CER on the fields whose text never appears in that run's training
   lines is no higher than the stock reader's on the same fields. The pooled CER over the three pages is
   reported but cannot make up for a worse page.
"""

import re
import shutil
import subprocess
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import ocr

CAP_PER_TEXT = 10
SEED = 42
ADDED_CHARACTERS = "µ"
PASS_OPTIONS = [2, 4, 6, 8, 10]
TARGET_ERROR_RATE = -1
LANGDATA_URL = "https://raw.githubusercontent.com/tesseract-ocr/langdata_lstm/main/"
LANGDATA_FILES = ["radical-stroke.txt", "Latin.unicharset", "Greek.unicharset"]
_LOG_LINE = re.compile(r"At iteration (\d+)/(\d+)/(\d+).*?BCER train=([\d.]+)%.*?skip ratio=([\d.]+)%")


# ---------------------------------------------------------------- training lines

def select_lines(boxes, cap=CAP_PER_TEXT, seed=SEED):
    """Single-line boxes, at most `cap` per unique transcription, drawn with `seed`. `boxes` needs the columns
    box_id and truth; the result keeps every column and is sorted by box_id."""
    single = boxes[~boxes["truth"].str.contains("\n", regex=False)].sort_values("box_id")
    rng = np.random.default_rng(seed)
    chosen = []
    for _, group in single.groupby("truth", sort=True):
        if len(group) > cap:
            group = group.iloc[np.sort(rng.choice(len(group), size=cap, replace=False))]
        chosen.append(group)
    return pd.concat(chosen).sort_values("box_id").reset_index(drop=True)


def line_counts(single_lines, lines, held_out=None):
    """Counts that show how much text variety the training lines hold. `single_lines` are the single-line boxes
    before the cap, `lines` the training lines and `held_out` the boxes the model is scored on, if any."""
    texts = lines["truth"].value_counts()
    micro = lines[lines["truth"].str.contains(ADDED_CHARACTERS, regex=False)]
    counts = {"single_lines_before_cap": len(single_lines), "training_lines": len(lines), "unique_texts": len(texts),
              "texts_repeated": int((texts > 1).sum()), "lines_with_micro": len(micro),
              "unique_texts_with_micro": int(micro["truth"].nunique())}
    if held_out is not None:
        unseen = held_out[~held_out["truth"].isin(set(lines["truth"]))]
        counts.update({"held_out_boxes": len(held_out), "held_out_boxes_with_unseen_text": len(unseen),
                       "held_out_unseen_texts": int(unseen["truth"].nunique())})
    return counts


def wordstr_box(text, width, height):
    """Tesseract box file for one line image: the whole label on one WordStr line over the full image, then
    the end-of-line marker."""
    return f"WordStr 0 0 {width} {height} 0 #{text}\n\t 0 0 {width} {height} 0\n"


def expected_crop_size(box, settings, width, height):
    """(width, height) of the prepared crop of a box in an image of the given size."""
    x1, y1, x2, y2 = ocr.crop_bounds(box, settings["margin"], width, height)
    scale, border = settings["scale"], settings["border"]
    return round((x2 - x1) * scale) + 2 * border, round((y2 - y1) * scale) + 2 * border


def write_line_files(lines, images_dir, settings, out_dir):
    """PNG, .gt.txt and .box file for every training line, named by box_id. Returns one row per line with the
    PNG path and the crop size."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images, rows = {}, []
    for r in lines.itertuples():
        image = images.get(r.image)
        if image is None:
            image = images[r.image] = cv2.imread(str(Path(images_dir) / r.image))
        crop = ocr.prepare_crop(image, (r.x1, r.y1, r.x2, r.y2), settings["scale"], settings["blur"],
                                settings["threshold"], settings["margin"], settings["border"])
        stem = out_dir / r.box_id
        cv2.imwrite(str(stem.with_suffix(".png")), crop)
        stem.with_suffix(".gt.txt").write_text(r.truth + "\n", encoding="utf-8")
        stem.with_suffix(".box").write_text(wordstr_box(r.truth, crop.shape[1], crop.shape[0]), encoding="utf-8")
        rows.append({"box_id": r.box_id, "png": str(stem.with_suffix(".png")), "width": crop.shape[1],
                     "height": crop.shape[0], "image_width": image.shape[1], "image_height": image.shape[0]})
    return pd.DataFrame(rows)


def training_list_problems(list_path, lines, files, settings):
    """Differences between the training list and the training lines: the listed files must be exactly one
    .lstmf per training line, every box file must carry its label unchanged, and every crop must have the
    size that its labelled box, margin, scale and border give. An empty list means no difference."""
    problems = []
    listed = [Path(p) for p in Path(list_path).read_text(encoding="utf-8").split("\n") if p]
    stems = sorted(p.name[:-len(".lstmf")] for p in listed)
    if stems != sorted(lines["box_id"]):
        problems.append(f"training list holds {len(stems)} files for {len(lines)} training lines, or other names")
    for p in listed:
        if not p.is_file():
            problems.append(f"{p} is missing")
    merged = lines.merge(files, on="box_id", how="left", validate="one_to_one")
    for r in merged.itertuples():
        if not isinstance(r.png, str):
            problems.append(f"{r.box_id}: no line files were written")
            continue
        box = Path(r.png).with_suffix(".box").read_text(encoding="utf-8")
        if box != wordstr_box(r.truth, r.width, r.height):
            problems.append(f"{r.box_id}: box file does not carry the label unchanged")
        if (r.width, r.height) != expected_crop_size((r.x1, r.y1, r.x2, r.y2), settings, r.image_width, r.image_height):
            problems.append(f"{r.box_id}: crop size {r.width} x {r.height} differs from its labelled box")
    return problems


# ---------------------------------------------------------------- Tesseract training programs

def run(command, log=None):
    """Run one Tesseract program; its output is returned and, with `log`, added to that file. A failure stops."""
    out = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    text = out.stdout + out.stderr
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write("$ " + " ".join(str(c) for c in command) + "\n" + text + "\n")
    if out.returncode != 0:
        raise RuntimeError(f"{Path(str(command[0])).name} failed:\n{text[-2000:]}")
    return text


def make_lstmf(files, log=None):
    """One .lstmf file per line PNG, made by Tesseract's lstm.train config in raw-line mode (psm 13). Returns
    (made, failed) lists of paths. A .lstmf left from an earlier execution is removed first, so a line whose
    conversion fails now is never counted as made."""
    made, failed = [], []
    for png in files["png"]:
        png = Path(png)
        lstmf = png.with_suffix(".lstmf")
        lstmf.unlink(missing_ok=True)
        try:
            run(["tesseract", png, png.with_suffix(""), "--psm", "13", "lstm.train"], log)
        except RuntimeError:
            pass
        (made if lstmf.is_file() else failed).append(str(lstmf))
    return made, failed


def write_training_list(lstmf_files, list_path, seed=SEED):
    """Training list with the .lstmf files in an order shuffled with `seed`."""
    order = np.random.default_rng(seed).permutation(len(lstmf_files))
    Path(list_path).write_text("\n".join(lstmf_files[i] for i in order) + "\n", encoding="utf-8")
    return list_path


def unicharset_characters(path):
    """Characters of a Tesseract unicharset file (the first field of every entry line)."""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    return [line.split(" ")[0] for line in lines[1:] if line]


def download_langdata(folder):
    """The script files that combine_lang_model reads (LANGDATA_FILES from tesseract-ocr/langdata_lstm, Apache-2.0),
    downloaded once. Returns the folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in LANGDATA_FILES:
        if not (folder / name).is_file():
            urllib.request.urlretrieve(LANGDATA_URL + name, folder / name)
    return folder


def build_starter(start_traineddata, langdata_dir, work_dir, lang="lab", log=None):
    """Starter traineddata for fine-tuning: the start model's LSTM character set plus ADDED_CHARACTERS, with
    the start model's word, punctuation and number lists. Returns the paths of the start model's LSTM and of
    the starter traineddata."""
    work = Path(work_dir)
    parts = work / "start"
    parts.mkdir(parents=True, exist_ok=True)
    run(["combine_tessdata", "-u", start_traineddata, parts / "eng."], log)
    unicharset = parts / "eng.lstm-unicharset"
    lists = {}
    for kind in ["word", "punc", "number"]:
        dawg = parts / f"eng.lstm-{kind}-dawg"
        if dawg.is_file():
            lists[kind] = work / f"{lang}.{kind}s.txt"
            run(["dawg2wordlist", unicharset, dawg, lists[kind]], log)
    added_text = work / "added_characters.txt"
    added_text.write_text(ADDED_CHARACTERS + "\n", encoding="utf-8")
    run(["unicharset_extractor", "--output_unicharset", work / "added.unicharset", "--norm_mode", "2", added_text], log)
    merged = work / f"{lang}.unicharset"
    run(["merge_unicharsets", unicharset, work / "added.unicharset", merged], log)
    command = ["combine_lang_model", "--input_unicharset", merged, "--script_dir", langdata_dir,
               "--output_dir", work, "--lang", lang]
    for kind, flag in [("word", "--words"), ("punc", "--puncs"), ("number", "--numbers")]:
        if kind in lists:
            command += [flag, lists[kind]]
    run(command, log)
    return parts / "eng.lstm", work / lang / f"{lang}.traineddata"


def fresh_run_folder(out_dir, log=None):
    """Remove a run's checkpoints, converted pass models and log from an earlier execution, so that the run's
    first train_to_passes call starts from the start model. lstmtraining resumes from the checkpoint it finds in
    the run folder, so a checkpoint left from an earlier execution would otherwise be trained on, or past its
    target, instead of a new run."""
    out = Path(out_dir)
    shutil.rmtree(out / "checkpoints", ignore_errors=True)
    for folder in out.glob("passes_*"):
        shutil.rmtree(folder, ignore_errors=True)
    if log is not None:
        Path(log).unlink(missing_ok=True)


def check_iterations(summary):
    """Problems with a run summary: the run must end exactly at its target iteration (rule 7)."""
    if summary.get("training_iterations") is None or summary.get("target_iterations") is None:
        return ["the training log gives no iteration count, so the run cannot be checked against its target"]
    if summary["training_iterations"] != summary["target_iterations"]:
        return [f"training ended at iteration {summary['training_iterations']}, not at the target "
                f"{summary['target_iterations']}; a checkpoint from an earlier execution may have been resumed"]
    return []


def train_to_passes(passes, start_lstm, starter, start_traineddata, list_path, out_dir, lang="lab", log=None):
    """Train the run in out_dir on to `passes` passes and convert its latest checkpoint to
    out_dir/passes_<n>/<lang>.traineddata, which Tesseract loads with --tessdata-dir out_dir/passes_<n> and the
    language name. The first call starts from the start model; lstmtraining itself resumes every later call from
    the run's own checkpoint (<model_output>_checkpoint), which it loads before anything else."""
    out = Path(out_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    run(["lstmtraining", "--continue_from", start_lstm, "--traineddata", starter, "--old_traineddata", start_traineddata,
         "--model_output", out / "checkpoints" / lang, "--train_listfile", list_path, "--max_iterations", -passes,
         "--target_error_rate", TARGET_ERROR_RATE, "--debug_interval", 0], log)
    model_dir = out / f"passes_{passes}"
    model_dir.mkdir(parents=True, exist_ok=True)
    model = model_dir / f"{lang}.traineddata"
    run(["lstmtraining", "--stop_training", "--continue_from", out / "checkpoints" / f"{lang}_checkpoint",
         "--traineddata", starter, "--model_output", model], log)
    return model


def micro_in_place(read, truth):
    """True when every U+00B5 of the label is matched by a U+00B5 in the read text in an optimal (edit distance)
    alignment of the two texts. Matches are preferred when several alignments are optimal."""
    read, truth = ocr.normalise_whitespace(read), ocr.normalise_whitespace(truth)
    n, m = len(truth), len(read)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        cost[i][0] = i
    for j in range(m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(cost[i - 1][j] + 1, cost[i][j - 1] + 1, cost[i - 1][j - 1] + (truth[i - 1] != read[j - 1]))
    matched, i, j = set(), n, m
    while i > 0 and j > 0:
        if truth[i - 1] == read[j - 1] and cost[i][j] == cost[i - 1][j - 1]:
            matched.add(i - 1)
            i, j = i - 1, j - 1
        elif cost[i][j] == cost[i - 1][j - 1] + 1:
            i, j = i - 1, j - 1
        elif cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    wanted = [k for k, c in enumerate(truth) if c == ADDED_CHARACTERS]
    return bool(wanted) and all(k in matched for k in wanted)


def run_summary(log_text, list_path, failed_lines, passes):
    """Record of one training run up to `passes` passes: lines in the training list, lines whose .lstmf could not
    be made, the target and actual training iterations, samples the trainer skipped, and the training BCER at
    the end."""
    listed = len([p for p in Path(list_path).read_text(encoding="utf-8").split("\n") if p])
    progress = training_progress(log_text)
    last = progress.iloc[-1] if len(progress) else None
    return {"passes": passes, "training_lines": listed, "lines_without_lstmf": len(failed_lines),
            "target_iterations": passes * listed,
            "training_iterations": int(last["training_iteration"]) if last is not None else None,
            "samples_skipped": int(last["sample_iteration"] - last["training_iteration"]) if last is not None else None,
            "bcer_train_percent": float(last["bcer_train_percent"]) if last is not None else None}


def model_characters(traineddata, work_dir):
    """Characters of the LSTM character set inside a traineddata file."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    run(["combine_tessdata", "-u", traineddata, work / "model."])
    return unicharset_characters(work / "model.lstm-unicharset")


def training_progress(log_text):
    """Progress lines of lstmtraining: learning, training and sample iteration, training character error rate
    (BCER, %) and skip ratio (%)."""
    rows = [{"learning_iteration": int(a), "training_iteration": int(b), "sample_iteration": int(c),
             "bcer_train_percent": float(d), "skip_ratio_percent": float(e)}
            for a, b, c, d, e in _LOG_LINE.findall(log_text)]
    return pd.DataFrame(rows, columns=["learning_iteration", "training_iteration", "sample_iteration",
                                       "bcer_train_percent", "skip_ratio_percent"])


def training_tools_missing():
    """Names of the Tesseract training programs that this module needs but cannot find."""
    tools = ["tesseract", "combine_tessdata", "dawg2wordlist", "unicharset_extractor", "merge_unicharsets",
             "combine_lang_model", "lstmtraining"]
    return [t for t in tools if shutil.which(t) is None]


def keep_decision(validation_stock, validation_fine_tuned, unseen_by_page):
    """Keep rule 9. `validation_*` are macro CERs; `unseen_by_page` maps each held-out page to
    (stock CER, fine-tuned CER) on its unseen-text fields. Returns the decision with every part of it."""
    pages = {page: {"stock_cer": float(s), "fine_tuned_cer": float(f), "not_worse": bool(f <= s)}
             for page, (s, f) in unseen_by_page.items()}
    lower_on_validation = float(validation_fine_tuned) < float(validation_stock)
    not_worse_each_page = bool(pages) and all(p["not_worse"] for p in pages.values())
    return {"fine_tuned_kept": bool(lower_on_validation and not_worse_each_page),
            "validation_macro_cer": {"stock": float(validation_stock), "fine_tuned": float(validation_fine_tuned)},
            "lower_on_validation": bool(lower_on_validation), "unseen_by_page": pages,
            "not_worse_on_every_page": not_worse_each_page}
