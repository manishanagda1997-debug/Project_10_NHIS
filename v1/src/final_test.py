"""The final test run: its log lines, its input checks and its result manifests.

The rules are fixed before the test is run:

1. The final test log, results/final_test/test_run_log.csv, keeps the columns it was created with in
   03_splits.ipynb (LOG_COLUMNS). Every run adds a "started" line before any test photo is opened, and a
   "finished" or "failed" line at its end. Lines are only appended: each append is read back, and the bytes that
   were in the file before it must be unchanged.
2. Each line names one file in result_file (inputs_sha256.json for started, results_manifest.json for finished,
   partial_results_manifest.json for failed) and has a note of a fixed form:
   "<event> run <run_id>; file sha256 <hash of that file>", then "; earlier runs <n>" on a started line and
   "; error <type>: <message>" on a failed line. The run id is the UTC start time and six random hexadecimal
   characters. A note of any other form stops every reader of the log; its meaning is never guessed.
3. The expected SHA-256 of every test photo comes from data/splits/split_manifest.json, written in Stage 4, and
   never from the photos themselves. The photos are hashed only after the started line is written, and the run
   stops when any photo differs.
4. The results manifest lists every file of a run, with its path relative to the project folder, its size and
   its SHA-256. A failed run writes a partial manifest, marked incomplete.
5. A run writes only into its own folders, which must not exist before it starts.
"""

import csv
import hashlib
import io
import json
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import ocr
from src.utils import file_sha256

LOG_COLUMNS = ["run_utc", "split_manifest_sha256", "model_weights_sha256", "yolo_config_sha256",
               "tesseract_settings_sha256", "inference_code_sha256", "evaluation_code_sha256", "notebook_fingerprint",
               "result_file", "note"]
FIXED_COLUMNS = LOG_COLUMNS[1:8]
EVENTS = ["started", "finished", "failed"]
INFERENCE_CODE = ["src/pipeline.py", "src/ocr.py", "src/detector.py"]
EVALUATION_CODE = ["src/evaluation.py", "src/final_test.py"]
EVENT_FILES = {"started": "inputs_sha256.json", "finished": "results_manifest.json",
               "failed": "partial_results_manifest.json"}
RUN_ID_PATTERN = r"\d{8}T\d{6}Z-[0-9a-f]{6}"
NOTE_PATTERN = re.compile(r"^(?P<event>started|finished|failed) run (?P<run_id>" + RUN_ID_PATTERN + r"); file sha256 (?P<file_sha256>[0-9a-f]{64})"
                          r"(?:; earlier runs (?P<earlier_runs>\d+))?(?:; error (?P<error>.*))?$")
CELL_COLUMNS = ["test_name", "value", "unit", "reference_range", "technology"]


# ---------------------------------------------------------------- hashes

def combined_sha256(repo_dir, files):
    """One hash for a group of files: the SHA-256 of the lines "<file>:<its SHA-256>", in the given order."""
    lines = "\n".join(f"{name}:{file_sha256(Path(repo_dir) / name)}" for name in files)
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def table_sha256(table):
    """SHA-256 of a table written as CSV (UTF-8, no index, "\\n" line ends), for tables cut from a larger file."""
    return hashlib.sha256(table.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()


def new_run_id(now=None):
    """Run id: the UTC time and six random hexadecimal characters, for example 20261212T101500Z-3fa9c1, so that two
    runs started in the same second still differ."""
    return (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3)


# ---------------------------------------------------------------- the log

def note_text(event, run_id, file_hash, earlier_runs=None, error=None):
    """The note of a log line (rule 2)."""
    if event not in EVENTS:
        raise ValueError(f"unknown event {event!r}")
    note = f"{event} run {run_id}; file sha256 {file_hash}"
    if event == "started":
        note += f"; earlier runs {int(earlier_runs)}"
    if event == "failed":
        message = " ".join(str(error).split())[:300]
        note += f"; error {type(error).__name__}: {message}" if isinstance(error, BaseException) else f"; error {message}"
    return note


def parse_note(note):
    """run_id, event, file_sha256, earlier_runs and error from a note of rule 2. A note of any other form raises,
    and so does a started line without the count of earlier runs, a failed line without an error, or a finished
    line with either."""
    found = NOTE_PATTERN.match(str(note))
    if not found:
        raise ValueError(f"Log note not in the fixed form: {note!r}")
    parts = found.groupdict()
    event = parts["event"]
    if (parts["earlier_runs"] is None) == (event == "started") or (parts["error"] is None) == (event == "failed"):
        raise ValueError(f"Log note does not fit its event: {note!r}")
    parts["earlier_runs"] = int(parts["earlier_runs"]) if parts["earlier_runs"] is not None else None
    return parts


def read_log(log_path):
    """The log with every value as text, plus the parsed note: run_id, event, file_sha256, earlier_runs, error.
    A note that is not in the fixed form raises (parse_note)."""
    log = pd.read_csv(log_path, dtype=str, keep_default_na=False)
    if list(log.columns) != LOG_COLUMNS:
        raise ValueError(f"{log_path} does not have the columns of the final test log")
    parsed = pd.DataFrame([parse_note(n) for n in log["note"]],
                          columns=["event", "run_id", "file_sha256", "earlier_runs", "error"], index=log.index)
    return pd.concat([log, parsed], axis=1)


def run_history(log_path):
    """One row per run in the log: when it started and how it ended ("no end line" when the run stopped without
    writing one, for example when the runtime was disconnected)."""
    log = read_log(log_path)
    runs = []
    for run_id, part in log.groupby("run_id", sort=False):
        end = part[part["event"].isin(["finished", "failed"])]
        runs.append({"run_id": run_id, "started_utc": part.loc[part["event"] == "started", "run_utc"].min(),
                     "end": end["event"].iloc[-1] if len(end) else "no end line",
                     "end_utc": end["run_utc"].iloc[-1] if len(end) else "",
                     "error": end["error"].iloc[-1] if len(end) and end["event"].iloc[-1] == "failed" else ""})
    return pd.DataFrame(runs, columns=["run_id", "started_utc", "end", "end_utc", "error"])


def append_line(log_path, row):
    """Append one line to the log (rule 1) and return it as text. The file must have the log's header; after the
    write, the file must be its earlier bytes followed by exactly this line, and the line must read back with the
    same values."""
    log_path = Path(log_path)
    before = log_path.read_bytes()
    header = before.split(b"\n", 1)[0].rstrip(b"\r").decode("utf-8-sig")
    if next(csv.reader([header])) != LOG_COLUMNS:
        raise ValueError(f"{log_path} does not have the columns of the final test log")
    if not before.endswith(b"\n"):
        raise ValueError(f"{log_path} does not end with a line break")
    ending = "\r\n" if before.split(b"\n", 1)[0].endswith(b"\r") else "\n"
    values = [str(row[c]) for c in LOG_COLUMNS]
    if any("\n" in v or "\r" in v for v in values):
        raise ValueError("a log value contains a line break")
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator=ending).writerow(values)
    line = buffer.getvalue().encode("utf-8")
    with open(log_path, "ab") as handle:
        handle.write(line)
    after = log_path.read_bytes()
    if after != before + line:
        raise RuntimeError(f"{log_path} changed in an unexpected way while the line was written")
    last = pd.read_csv(log_path, dtype=str, keep_default_na=False).iloc[-1].tolist()
    if last != values:
        raise RuntimeError(f"The line read back from {log_path} differs from the line written")
    return line.decode("utf-8")


# ---------------------------------------------------------------- inputs

def test_images(split_lock, splits):
    """The test photos: the list in split_lock.json, which must equal the test rows of splits.csv."""
    locked = sorted(split_lock["test_images"])
    listed = sorted(splits.loc[splits["split"] == "test", "image"])
    if locked != listed:
        raise ValueError("The test photos of split_lock.json differ from the test rows of splits.csv")
    return locked


def expected_photo_hashes(split_manifest, images):
    """The SHA-256 of each test photo as recorded in the split manifest (rule 3); no photo is opened."""
    recorded = split_manifest["image_sha256"]
    missing = [i for i in images if i not in recorded]
    if missing:
        raise ValueError(f"The split manifest has no hash for {missing}")
    return {i: recorded[i] for i in images}


def photo_problems(expected, image_dir):
    """Differences between the photos in image_dir and their expected SHA-256; an empty list when all match."""
    problems = []
    for image, want in expected.items():
        path = Path(image_dir) / image
        if not path.is_file():
            problems.append(f"{image} is missing")
        elif file_sha256(path) != want:
            problems.append(f"{image} differs from the hash in the split manifest")
    return problems


def recorded_file_problems(repo_dir, recorded):
    """Files whose SHA-256 differs from `recorded` ({path in the repository: hash}); keys that are not file
    paths (such as notebook_cells) are skipped."""
    problems = []
    for name, want in recorded.items():
        if "/" not in name and "." not in name:
            continue
        path = Path(repo_dir) / name
        if not path.is_file():
            problems.append(f"{name} is missing")
        elif file_sha256(path) != want:
            problems.append(f"{name} differs from the version recorded when the reader was checked on validation")
    return problems


# ---------------------------------------------------------------- result manifests

def manifest_files(folders, base_dir, skip=()):
    """Every file under `folders`, with its path relative to base_dir, its size and its SHA-256, in path order."""
    base = Path(base_dir).resolve()
    rows = []
    for folder in folders:
        for path in sorted(Path(folder).rglob("*")):
            if path.is_file() and path.name not in skip:
                rows.append({"path": path.resolve().relative_to(base).as_posix(), "bytes": path.stat().st_size,
                             "sha256": file_sha256(path)})
    return sorted(rows, key=lambda r: r["path"])


def write_manifest(path, run_id, folders, base_dir, complete):
    """The results manifest of a run (rule 4); returns its SHA-256."""
    path = Path(path)
    files = manifest_files(folders, base_dir, skip={EVENT_FILES["finished"], EVENT_FILES["failed"]})
    manifest = {"run_id": run_id, "complete": bool(complete), "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "files": files}
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return file_sha256(path)


class TestRun:
    """One run of the final test. `fixed` holds the hash columns of the log (FIXED_COLUMNS); `results_dir` (in
    the repository) and `outputs_dir` (outside it) are the run's two folders; paths in the manifests are relative
    to `base_dir`, the project folder."""

    __test__ = False

    def __init__(self, log_path, run_id, fixed, results_dir, outputs_dir, base_dir):
        if not re.fullmatch(RUN_ID_PATTERN, run_id):
            raise ValueError(f"run id {run_id!r} is not of the form of new_run_id")
        missing = [c for c in FIXED_COLUMNS if not fixed.get(c)]
        if missing:
            raise ValueError(f"Hashes missing for the log columns {missing}")
        self.log_path, self.run_id, self.fixed = Path(log_path), run_id, dict(fixed)
        self.results_dir, self.outputs_dir, self.base_dir = Path(results_dir), Path(outputs_dir), Path(base_dir)
        self.lines = []
        self.ended = False

    def _line(self, event, file_name, extra):
        path = self.results_dir / file_name
        file_hash = file_sha256(path)
        row = {"run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), **self.fixed,
               "result_file": path.resolve().relative_to(self.base_dir.resolve()).as_posix(),
               "note": note_text(event, self.run_id, file_hash, **extra)}
        self.lines.append(append_line(self.log_path, row))
        return self.lines[-1]

    def start(self, inputs):
        """Create the run's folders, write inputs_sha256.json and append the started line. No photo is opened."""
        for folder in (self.results_dir, self.outputs_dir):
            folder.mkdir(parents=True, exist_ok=False)
        earlier = int((read_log(self.log_path)["event"] == "started").sum())
        record = {"run_id": self.run_id, **inputs}
        (self.results_dir / EVENT_FILES["started"]).write_text(json.dumps(record, indent=1, ensure_ascii=False),
                                                                encoding="utf-8")
        self.earlier_runs = earlier
        return self._line("started", EVENT_FILES["started"], {"earlier_runs": earlier})

    def check_photos(self, image_dir):
        """Hash the test photos and compare them with inputs_sha256.json (rule 3). Any difference ends the run as
        failed and raises."""
        expected = json.loads((self.results_dir / EVENT_FILES["started"]).read_text(encoding="utf-8"))["test_photos"]
        problems = photo_problems(expected, image_dir)
        if problems:
            error = RuntimeError("Test photos differ from the split manifest: " + "; ".join(problems))
            self.fail(error)
            raise error
        return len(expected)

    def finish(self):
        """Write the complete results manifest and append the finished line."""
        if self.ended:
            raise RuntimeError("This run already has an end line")
        write_manifest(self.results_dir / EVENT_FILES["finished"], self.run_id, [self.results_dir, self.outputs_dir],
                       self.base_dir, complete=True)
        self.ended = True
        return self._line("finished", EVENT_FILES["finished"], {})

    def fail(self, error):
        """Keep the partial outputs, write the partial manifest and append the failed line with the error."""
        if self.ended:
            return None
        write_manifest(self.results_dir / EVENT_FILES["failed"], self.run_id, [self.results_dir, self.outputs_dir],
                       self.base_dir, complete=False)
        self.ended = True
        return self._line("failed", EVENT_FILES["failed"], {"error": error})


# ---------------------------------------------------------------- reports

def wrong_cell_report(cells, truth_tests, predicted_tests, matched, predicted_fields):
    """Every wrong cell of the cell scores, with the label, the outcome of the labelled box, the value in the
    table and the raw and final OCR text of the box behind it. A missed field has an empty predicted cell and
    empty texts; a cell without a labelled box has the outcome "no label"."""
    rows = predicted_fields.set_index("box_id")["row"]
    names = matched[(matched["class_name"] == "test_name") & matched["outcome"].isin(["found", "loose"])]
    table_row = {(r.image, r.test_row_id): rows.get(r.box_id) for r in names.itertuples()}
    labels = matched.set_index(["image", "test_row_id", "class_name"])
    texts = predicted_fields.set_index("box_id")
    truth = truth_tests.set_index(["image", "test_row_id"])
    out = []
    for c in cells[~cells["correct"]].itertuples():
        row = table_row.get((c.image, c.test_row_id))
        part = predicted_tests[(predicted_tests["image"] == c.image) & (predicted_tests["row"] == row)] if row is not None else []
        key = (c.image, c.test_row_id, c.column)
        label = labels.loc[key] if key in labels.index else None
        box = label["box_id"] if label is not None and isinstance(label["box_id"], str) else None
        found = box is not None and label["outcome"] in ("found", "loose")
        out.append({"image": c.image, "test_row_id": c.test_row_id, "column": c.column,
                    "truth": truth.loc[(c.image, c.test_row_id), c.column],
                    "outcome": label["outcome"] if label is not None else "no label",
                    "predicted_cell": part[c.column].iloc[0] if len(part) else "",
                    "raw_text": texts.loc[box, "raw_text"] if found else "",
                    "text": texts.loc[box, "text"] if found else "",
                    "ocr_confidence": texts.loc[box, "ocr_confidence"] if found else None,
                    "flagged": bool(texts.loc[box, "flagged"]) if found else None})
    return pd.DataFrame(out, columns=["image", "test_row_id", "column", "truth", "outcome", "predicted_cell",
                                      "raw_text", "text", "ocr_confidence", "flagged"])


def per_photo_scores(scored, cells, recovery, timing):
    """One row per photo: labelled fields, fields found, end-to-end CER (summed edits / summed label length),
    fields exactly right, cells right, test rows complete and seconds."""
    found = scored["outcome"].isin(["found", "loose"])
    by_image = scored.assign(found=found).groupby("image").agg(fields=("class_name", "size"), found=("found", "sum"),
                                                                edits=("edits", "sum"), length=("length", "sum"),
                                                                exact=("exact", "mean"))
    by_image["cer"] = by_image["edits"] / by_image["length"]
    by_image["cells_right"] = cells.groupby("image")["correct"].mean()
    by_image["rows_complete"] = (recovery.assign(complete=recovery["status"] == "complete")
                                 .groupby("image")["complete"].mean())
    by_image["seconds"] = timing.set_index("image")["total"]
    return by_image.drop(columns=["edits", "length"]).reset_index()


def reader_scores(truth_fields, reads):
    """The reader view: labelled boxes scored on the reader's final text (ocr.score_reads)."""
    table = truth_fields.merge(reads[["box_id", "raw_text", "text", "ocr_confidence", "flagged"]],
                               left_on="annotation_id", right_on="box_id", how="left", validate="one_to_one")
    if table["text"].isna().any():
        raise ValueError("Some labelled boxes have no reading")
    return ocr.score_reads(table)
