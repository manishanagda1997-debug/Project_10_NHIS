"""Known-text check: every box the reader reads is compared with the text that can appear in its column.

On this report template, most columns can only hold a few known texts: the TECHNOLOGY column holds C.L.I.A,
PHOTOMETRY or CALCULATED, the unit column about a dozen units, the test names and reference ranges a fixed list.
Tesseract often misreads this small print (C.L.I.A as CLLA, C.LIA or C.L.1.A; µg/dl as ug/dl). This step puts
the right text back when the reading is close to exactly one known text, and marks every cell it cannot settle
for checking instead of showing a guess.

The known texts come from the training photos only (data/known_text.json, built by `python -m src.known_text`),
so the validation and test photos never shape them.

Each box gets one reading status:

- "read exactly": the OCR text is a known text, character for character.
- "corrected to known text": the OCR text is close to one known text and to no other; the known text is shown.
- "corrected using its test row": two known texts are equally close (ug/dl could be µg/dl or mg/dl); the one
  printed for the test name of the same row on the training photos decides.
- "cut at photo edge": the box touches the left or right edge of the photo and the OCR text matches the end (or
  the start) of a known text. Only the part that is visible is shown, from the first character that was read
  exactly, so a half-visible letter at the edge is never turned into a guessed letter.
- "read (no known list)": a value, patient line or date that has no list and passed its own checks, including
  three agreeing readings (`readings_agree`). Agreement shows that the readings are consistent; it does not prove
  that the text is right, because the same engine can make the same mistake three times.
- "check": nothing above applies. The OCR text is kept as read and the cell is marked for checking.

Matching rules:

- A unit is never corrected by edit distance alone, because a wrong unit changes the meaning of the value (mg/dl
  and µg/dl differ a thousand times). A unit that is not read exactly is corrected only through its test row: when
  the row's test name was read exactly and every training photo prints the same unit for that test. A change of
  prefix (m, µ, n or p, and u, which Tesseract writes for µ) gets its own reason.
- The test row decides a tie only when the row's test name was itself read exactly ("read exactly"). A corrected
  or cut test name never settles another cell, so one uncertain correction never justifies another.
- Every box keeps its original OCR text (`ocr_text`), and gets `reason`, a short explanation of its status.

- Edit distance with weights: 0.25 for a change of case, of punctuation or of a space; 0.5 for a pair of
  look-alike characters (1/I/l, 0/O, u/µ, S/5, B/8, ...); 1 for any other change. The score is the distance
  divided by the length of the known text. A match needs a score of at most MAX_SCORE, and the next different
  known text must score at least MARGIN higher; otherwise the cell is marked "check".
- In a column whose known texts hold digits (test names, reference ranges), no digit may change into another
  digit, and no digit may be added or dropped. A misread letter may become a digit (< SS -> < 55) and a misread
  digit may become a letter ((74) -> (T4)), but 60-200 never becomes 60-250.
- Values have no list. Each value box is read three times, with the chosen crop settings and the two settings of
  SECOND_READS, and the value is shown only when all three readings agree. It is also marked "check" when
  Tesseract's confidence is at or below the cut-off, when it is not a plain number (with an optional < or >), or
  when the number of characters does not fit the width of its box (VALUE_WIDTH), which catches a 551 read as 5.
- A patient line is marked "check" when it is not "NAME (<age>Y/<M or F>)", when its three readings differ or
  when Tesseract's confidence is at or below the cut-off
  (on the training photos this caught every misread name, such as ASMIM for ASHIM). A report date is "<day> <month>
  <year>" after brackets, bars and other marks at its two ends are removed (EDGE_MARKS); its month is matched to
  the twelve month names like a known text, and, like a value, it is read three times and marked "check" when the
  three readings give different dates or when Tesseract's confidence is at or below the cut-off. Agreement does
  not guarantee that a reading is correct.
"""

import difflib
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

KNOWN_CLASSES = ["test_name", "unit", "reference_range", "technology", "lab_comment"]
ROW_CONTEXT_CLASSES = ["unit", "reference_range", "technology"]
MAX_SCORE = 0.34
MARGIN = 0.1
ROW_SCORE = 0.5
EDGE_PIXELS = 10
VALUE_WIDTH = (0.35, 1.1)
SHORTLIST = 8
# Two extra readings of each value box (crop scale, blur, page segmentation mode), chosen on the training photos:
# with both, no wrong value of the training photos was shown without a check mark.
SECOND_READS = [{"scale": 3, "blur": True, "psm": "7"}, {"scale": 5, "blur": False, "psm": "8"}]
EDGE_NOTES = {"left": "cut at the left edge of the photo: the first letters are hidden or only half visible",
              "right": "cut at the right edge of the photo: the last letters are hidden or only half visible"}
SECOND_READ_CLASSES = ["value", "report_date", "patient_info"]
# Characters that a box edge or a table line adds at the start or end of a date, such as the ")" of "12 Feb 2020)".
EDGE_MARKS = "()[]{}|:;,.'\"`!"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

READ_EXACTLY = "read exactly"
CORRECTED = "corrected to known text"
CORRECTED_ROW = "corrected using its test row"
CUT = "cut at photo edge"
FREE = "read (no known list)"
CHECK = "check"

DIGITS = set("0123456789")
UNIT_PREFIXES = set("mµnpu")
LIGHT = set(" .,:;-'`")
LOOK_ALIKE = [set("1IlL|i!"), set("0OoQD"), set("uµpmv"), set("5S$"), set("8B"), set("2Z"), set("6G"), set("qg9a"),
              set("rnm"), set("ce")]
VALUE_PATTERN = re.compile(r"[<>]?\s?\d+(\.\d+)?")
PATIENT_PATTERN = re.compile(r"[A-Z][A-Z .'-]* \(\d{1,3}Y/[MF]\)")
DATE_PATTERN = re.compile(r"(\d{1,2}) (\S+) (\d{4})")


def norm(text):
    """Text with runs of spaces made single and empty lines dropped; None and NaN become ""."""
    if text is None or (isinstance(text, float) and text != text):
        return ""
    return "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in str(text).split("\n") if line.strip())


def sub_cost(a, b):
    if a == b:
        return 0.0
    if a.lower() == b.lower() or (a in LIGHT and b in LIGHT):
        return 0.25
    if any(a in group and b in group for group in LOOK_ALIKE):
        return 0.5
    return 1.0


def gap_cost(ch):
    return 0.25 if ch in LIGHT else 1.0


def align(read, known, mode):
    """Weighted alignment of `read` against `known`. mode "whole": all of known; "suffix": read is the end of
    known (cut on the left); "prefix": read is the start of known (cut on the right). Returns (cost, the part of
    known that matches, the list of (read character, known character) pairs)."""
    n, m = len(read), len(known)
    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        D[i][0] = D[i - 1][0] + gap_cost(read[i - 1])
    for j in range(1, m + 1):
        D[0][j] = 0.0 if mode == "suffix" else D[0][j - 1] + gap_cost(known[j - 1])
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j - 1] + sub_cost(read[i - 1], known[j - 1]),
                          D[i - 1][j] + gap_cost(read[i - 1]), D[i][j - 1] + gap_cost(known[j - 1]))
    j = min(range(m + 1), key=lambda k: (D[n][k], -k)) if mode == "prefix" else m
    end, cost, i, ops = j, D[n][j], n, []
    while i > 0 or (j > 0 and mode != "suffix"):
        if i > 0 and j > 0 and abs(D[i][j] - (D[i - 1][j - 1] + sub_cost(read[i - 1], known[j - 1]))) < 1e-9:
            ops.append((read[i - 1], known[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and abs(D[i][j] - (D[i - 1][j] + gap_cost(read[i - 1]))) < 1e-9:
            ops.append((read[i - 1], ""))
            i -= 1
        else:
            ops.append(("", known[j - 1]))
            j -= 1
    start, ops = j, ops[::-1]
    if mode in ("suffix", "prefix"):
        # On the cut side, the shown text starts (or ends) at a character that was read exactly.
        exact, k = [], start
        for a, b in ops:
            if b:
                if a == b:
                    exact.append(k)
                k += 1
        if exact:
            if mode == "suffix":
                start = exact[0]
            else:
                end = exact[-1] + 1
    return cost, known[start:end], ops


def digits_safe(ops):
    """No digit changes into another digit, and no digit is added or dropped."""
    for a, b in ops:
        if a != b and (a in DIGITS or b in DIGITS):
            if (a in DIGITS and b in DIGITS) or a == "" or b == "":
                return False
    return True


class Vocabulary:
    """The known texts of one column, most frequent first."""

    def __init__(self, texts):
        counts = Counter(t for t in (norm(x) for x in texts) if t)
        self.words = [w for w, _ in counts.most_common()]
        self.freq = counts
        self.strict_digits = any(ch in DIGITS for w in self.words for ch in w)

    def candidates(self, read, modes=("whole", "prefix", "suffix")):
        """Every acceptable alignment of `read` with a known text, best first: (score, cost, mode, known, part).
        A text of several lines matches line by line, against a known text with the same number of lines."""
        text = norm(read)
        if not text:
            return []
        lines = text.split("\n")
        shortlist = sorted(self.words, key=lambda w: -difflib.SequenceMatcher(None, text.lower(), w.lower()).ratio())
        found = []
        for word in shortlist[:SHORTLIST]:
            word_lines = word.split("\n")
            if len(word_lines) != len(lines):
                continue
            for mode in modes:
                total, parts, ok = 0.0, [], True
                for a, b in zip(lines, word_lines):
                    cost, part, ops = align(a, b, mode)
                    if self.strict_digits and not digits_safe(ops):
                        ok = False
                        break
                    total += cost
                    parts.append(part)
                if ok:
                    part = "\n".join(parts)
                    found.append((total / max(1, len(part)), total, mode, word, part))
        found.sort(key=lambda x: (x[0], x[2] != "whole", -self.freq[x[3]]))
        return found


def build(repo_dir, exclude_images=()):
    """Known texts from the training photos only: for each column, the texts of the fully visible boxes; and for
    each test name, the unit, reference range and technology printed in its row, kept only when every training
    photo prints the same text there. `exclude_images` leaves photos out: when a training photo itself is
    evaluated, its own labels are left out of the lists that check it (leave one photo out)."""
    repo = Path(repo_dir)
    truth = pd.read_csv(repo / "data" / "ground_truth" / "fields.csv", encoding="utf-8-sig")
    labels = pd.read_csv(repo / "data" / "labels" / "annotations.csv", encoding="utf-8-sig")
    splits = pd.read_csv(repo / "data" / "splits" / "splits.csv", encoding="utf-8-sig")
    train = set(splits.loc[splits["split"] == "train", "image"]) - set(exclude_images)
    visible = labels.set_index("annotation_id")["visibility_status"]
    truth = truth[truth["image"].isin(train)]
    truth = truth[truth["annotation_id"].map(visible) == "visible_complete"]
    known = {c: sorted({norm(t) for t in truth.loc[truth["class_name"] == c, "truth"] if norm(t)})
             for c in KNOWN_CLASSES}
    rows = {}
    complete = truth[truth["test_row_id"].notna()]
    for (_, _), part in complete.groupby(["image", "test_row_id"]):
        names = part.loc[part["class_name"] == "test_name", "truth"]
        if not len(names):
            continue
        entry = rows.setdefault(norm(names.iloc[0]), {c: Counter() for c in ROW_CONTEXT_CLASSES})
        for c in ROW_CONTEXT_CLASSES:
            for t in part.loc[part["class_name"] == c, "truth"]:
                entry[c][norm(t)] += 1
    row_known = {name: {c: next(iter(counts)) for c, counts in entry.items() if len(counts) == 1}
                 for name, entry in sorted(rows.items())}
    counts = Counter()
    for t in truth.itertuples():
        counts[(t.class_name, norm(t.truth))] += 1
    frequency = {c: {w: counts[(c, w)] for w in known[c]} for c in KNOWN_CLASSES}
    return {"source": "training photos of data/splits/splits.csv, fully visible boxes of data/ground_truth/fields.csv",
            "training_photos": len(train), "excluded_photos": sorted(exclude_images), "known": frequency,
            "row_known": row_known,
            "settings": {"MAX_SCORE": MAX_SCORE, "MARGIN": MARGIN, "ROW_SCORE": ROW_SCORE, "EDGE_PIXELS": EDGE_PIXELS,
                         "VALUE_WIDTH": list(VALUE_WIDTH), "SECOND_READS": SECOND_READS,
                         "SECOND_READ_CLASSES": SECOND_READ_CLASSES, "UNIT_PREFIXES": sorted(UNIT_PREFIXES)}}


class KnownText:
    """The check of one photo's fields, loaded once from data/known_text.json."""

    def __init__(self, record):
        self.vocab = {}
        for c, words in record["known"].items():
            v = Vocabulary([])
            v.words = sorted(words, key=lambda w: -words[w])
            v.freq = Counter(words)
            v.strict_digits = any(ch in DIGITS for w in v.words for ch in w)
            self.vocab[c] = v
        self.row_known = record["row_known"]
        self.months = Vocabulary(MONTHS)

    @classmethod
    def load(cls, repo_dir):
        path = Path(repo_dir) / "data" / "known_text.json"
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def known_text(self, class_name, text, left_edge, right_edge, expected=None):
        """(text to show, status, the full known text or None, reason) for one box of a column with known texts.
        `expected` is the text this column holds for the row's test on every training photo, given only when the
        row's test name was read exactly."""
        found = self.vocab[class_name].candidates(text)

        def allowed(x):
            return x[2] == "whole" or (x[2] == "suffix" and left_edge) or (x[2] == "prefix" and right_edge)

        def prefix_change(x):
            if class_name != "unit" or not text or not x[4]:
                return False
            a, b = text[0], x[4][0]
            # U/l read as u/l is a change of case, not of prefix.
            return a.lower() != b.lower() and (a in UNIT_PREFIXES or b in UNIT_PREFIXES)

        def by_row(why):
            for x in found:
                if x[3] == expected and x[2] == "whole" and x[0] <= ROW_SCORE:
                    if x[1] == 0:
                        return x[3], READ_EXACTLY, x[3], "matches a known text exactly"
                    return x[3], CORRECTED_ROW, x[3], (f"{why}; the test name of this row was read exactly, and every "
                                                       f"training photo prints this {class_name.replace('_', ' ')} for that test")
            return text, CHECK, None, why

        found = [x for x in found if allowed(x)]
        if left_edge or right_edge:
            found.sort(key=lambda x: x[2] == "whole")
        if not found or found[0][0] > MAX_SCORE:
            why = "no known text is close enough"
            return by_row(why) if expected else (text, CHECK, None, why)
        best = found[0]
        rivals = [x for x in found if x[3].lower() != best[3].lower() and x[0] - best[0] < MARGIN]
        if rivals:
            why = f"{len(rivals) + 1} known texts are about equally close"
            return by_row(why) if expected else (text, CHECK, None, why)
        if prefix_change(best):
            why = "the nearest known unit has a different prefix (m, µ, n or p), which edit distance alone may not change"
            return by_row(why) if expected else (text, CHECK, None, why)
        if best[2] != "whole":
            side = "start" if best[2] == "prefix" else "end"
            return best[4], CUT, best[3], f"matches the {side} of a known text; the field touches the photo edge"
        if best[1] == 0:
            return best[3], READ_EXACTLY, best[3], "matches a known text exactly"
        if class_name == "unit":
            why = "a unit is corrected only through its test row, because a wrong unit changes the meaning of the value"
            return by_row(why) if expected else (text, CHECK, None, why)
        return best[3], CORRECTED, best[3], "one known text is close and no other is"

    def free_text(self, class_name, text, flagged, width, height, second_reads=None):
        """(text to show, status, reason, readings_agree) for a value, patient line or report date.
        readings_agree is None when the field is not read three times."""
        agree = None if second_reads is None else all(norm(t) == text for t in second_reads)
        if class_name == "value":
            ratio = width / (max(height, 1) * max(1, len(text)))
            if not text or not VALUE_PATTERN.fullmatch(text):
                return text, CHECK, "not a plain number", agree
            if not VALUE_WIDTH[0] <= ratio <= VALUE_WIDTH[1]:
                return text, CHECK, "the number of characters does not fit the width of the box", agree
            if agree is False:
                return text, CHECK, "the three readings differ", agree
            if flagged:
                return text, CHECK, "low OCR confidence", agree
            return text, FREE, "the three readings agree" if agree else "passed the value checks", agree
        if class_name == "patient_info":
            if not PATIENT_PATTERN.fullmatch(text):
                return text, CHECK, "not in the form NAME (<age>Y/<M or F>)", agree
            if agree is False:
                return text, CHECK, "the three readings differ", agree
            if flagged:
                return text, CHECK, "low OCR confidence", agree
            return text, FREE, "the three readings agree" if agree else "passed the patient line checks", agree
        if class_name == "report_date":
            stripped = text.strip(EDGE_MARKS + " ")
            m = DATE_PATTERN.fullmatch(stripped)
            if not m:
                return text, CHECK, "not in the form <day> <month> <year>", agree
            if second_reads is not None:
                agree = all(norm(t).strip(EDGE_MARKS + " ") == stripped for t in second_reads)
                if not agree:
                    return text, CHECK, "the three readings differ", agree
            if flagged:
                return text, CHECK, "low OCR confidence", agree
            found = self.months.candidates(m.group(2), modes=("whole",))
            if not found or found[0][0] > MAX_SCORE or any(x[3] != found[0][3] and x[0] - found[0][0] < MARGIN
                                                           for x in found[1:]):
                return text, CHECK, "the month is not clearly one month name", agree
            shown = f"{m.group(1)} {found[0][3]} {m.group(3)}"
            if shown == text:
                return shown, READ_EXACTLY, "the three readings agree" if agree else "a well-formed date", agree
            return shown, CORRECTED, "marks at the ends removed or the month name corrected", agree
        return text, (CHECK if flagged else FREE), ("low OCR confidence" if flagged else "no check for this field"), agree

    def check(self, fields, width, height):
        """The fields table of one photo with the check applied. `text` becomes the text to show, `ocr_text` keeps
        the text before this step, `reading` holds the status, `known_full_text` the full known text (for a box cut
        at the photo edge, the whole text it is part of), `reason` explains the status, `readings_agree` says
        whether the three readings of a value, date or patient line agree, `note` says when the box touches the left or right edge of the
        photo (so its first or last letters may be hidden or only half visible), and `flagged` is True exactly for
        the "check" status."""
        out = fields.copy()
        out["ocr_text"] = out["text"]
        shown, status, full, reasons, agreement = [], [], [], [], []
        names = {}
        for r in out.itertuples():
            if r.class_name == "test_name":
                left, right = r.x1 <= EDGE_PIXELS, r.x2 >= width - EDGE_PIXELS
                names[r.Index] = self.known_text("test_name", norm(r.text), left, right)
        row_name = {}
        for i, (s, st, f, why) in names.items():
            row = out.at[i, "row"] if "row" in out.columns else None
            if st == READ_EXACTLY and row is not None and pd.notna(row):
                row_name[int(row)] = f
        for r in out.itertuples():
            text = norm(r.text)
            agree = None
            if r.Index in names:
                s, st, f, why = names[r.Index]
            elif r.class_name in self.vocab:
                row = getattr(r, "row", None)
                expected = None
                if r.class_name in ROW_CONTEXT_CLASSES and row is not None and pd.notna(row):
                    expected = self.row_known.get(row_name.get(int(row)), {}).get(r.class_name)
                left, right = r.x1 <= EDGE_PIXELS, r.x2 >= width - EDGE_PIXELS
                s, st, f, why = self.known_text(r.class_name, text, left, right, expected)
            else:
                second = getattr(r, "second_reads", None)
                second = str(second).split(" | ") if isinstance(second, str) and second else None
                s, st, why, agree = self.free_text(r.class_name, text, bool(r.flagged), r.x2 - r.x1, r.y2 - r.y1, second)
                f = None
            shown.append(s if st != CHECK else text)
            status.append(st)
            full.append(f if st == CUT else None)
            reasons.append(why)
            agreement.append(agree)
        out["text"] = shown
        out["note"] = [EDGE_NOTES["left"] if r.x1 <= EDGE_PIXELS else EDGE_NOTES["right"] if r.x2 >= width - EDGE_PIXELS else ""
                       for r in out.itertuples()]
        out["reading"] = status
        out["known_full_text"] = full
        out["reason"] = reasons
        out["readings_agree"] = agreement
        out["flagged"] = [st == CHECK for st in status]
        return out


if __name__ == "__main__":
    import sys

    repo = Path(__file__).resolve().parents[1]
    record = build(repo)
    path = repo / "data" / "known_text.json"
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {path}: " + ", ".join(f"{c} {len(w)}" for c, w in record["known"].items())
          + f"; {len(record['row_known'])} test names with their rows")
    sys.exit(0)
