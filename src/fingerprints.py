"""Fingerprints of notebook code.

code_cells_fingerprint covers every code cell of a notebook, run or not, in order: the number of code cells, and
for each cell its position and its exact source text. Markdown cells, outputs, execution counts and metadata are
not part of it, so the written findings of a notebook can change without changing the fingerprint, and any
change to the code changes it.
"""

import hashlib
import json
from pathlib import Path


def code_cells(notebook_path):
    """The source text of every code cell of a notebook, in order."""
    cells = json.loads(Path(notebook_path).read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in cells if c["cell_type"] == "code"]


def code_cells_fingerprint(notebook_path):
    """SHA-256 of the code cells of a notebook (see the module text)."""
    sources = code_cells(notebook_path)
    text = f"code cells: {len(sources)}\n" + "".join(f"--- code cell {i}\n{s}\n" for i, s in enumerate(sources, start=1))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def code_cell_fingerprint(notebook_path, marker):
    """SHA-256 of the source text of the one code cell with a line that starts with `marker`, for example
    "def train_run("; an error when no cell or more than one cell has such a line."""
    found = [s for s in code_cells(notebook_path) if any(line.startswith(marker) for line in s.splitlines())]
    if len(found) != 1:
        raise ValueError(f"{len(found)} code cells have a line starting with {marker!r}; exactly one is needed")
    return hashlib.sha256(found[0].encode("utf-8")).hexdigest()
