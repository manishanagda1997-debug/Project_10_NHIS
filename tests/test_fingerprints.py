"""Tests for the notebook code fingerprints in src/fingerprints.py.

Run from the project folder:  python -m pytest tests
"""

import json

import pytest

from src.fingerprints import code_cell_fingerprint, code_cells_fingerprint


def write(tmp_path, cells, name="nb.ipynb"):
    """A notebook file with the given (kind, source) cells, written as plain JSON."""
    def cell(kind, source):
        if kind == "code":
            return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}
        return {"cell_type": "markdown", "metadata": {}, "source": source}

    nb = {"cells": [cell(k, s) for k, s in cells], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    path = tmp_path / name
    path.write_text(json.dumps(nb), encoding="utf-8")
    return path


BASE = [("md", "# Title"), ("code", "x = 1"), ("md", "Some text"), ("code", "def train_run():\n    return x")]


def test_text_outputs_and_counts_leave_the_fingerprint_unchanged(tmp_path):
    first = code_cells_fingerprint(write(tmp_path, BASE))
    findings = write(tmp_path, BASE[:3] + [("md", "The run shows ...")] + BASE[3:], "findings.ipynb")
    assert code_cells_fingerprint(findings) == first
    nb = json.loads(findings.read_text(encoding="utf-8"))
    nb["cells"][1]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": ["1\n"]}]
    nb["cells"][1]["execution_count"] = 7
    nb["cells"][1]["metadata"] = {"colab": {"base_uri": "x"}}
    nb["cells"][1]["source"] = ["x = 1"]
    findings.write_text(json.dumps(nb), encoding="utf-8")
    assert code_cells_fingerprint(findings) == first


def test_any_code_change_changes_the_fingerprint(tmp_path):
    first = code_cells_fingerprint(write(tmp_path, BASE))
    assert code_cells_fingerprint(write(tmp_path, [BASE[0], ("code", "x = 2"), *BASE[2:]], "a.ipynb")) != first
    assert code_cells_fingerprint(write(tmp_path, [BASE[3], BASE[1]], "b.ipynb")) != first, "order"
    assert code_cells_fingerprint(write(tmp_path, BASE + [("code", "")], "c.ipynb")) != first, "an empty code cell"
    merged = write(tmp_path, [("code", "x = 1\ndef train_run():\n    return x")], "d.ipynb")
    assert code_cells_fingerprint(merged) != first, "two cells merged into one"


def test_one_cell_is_found_by_its_marker(tmp_path):
    path = write(tmp_path, BASE)
    assert len(code_cell_fingerprint(path, "def train_run(")) == 64
    with pytest.raises(ValueError, match="0 code cells"):
        code_cell_fingerprint(path, "def missing(")
    with pytest.raises(ValueError, match="2 code cells"):
        code_cell_fingerprint(write(tmp_path, BASE + [("code", "def train_run(): pass")], "e.ipynb"), "def train_run(")
    mention = write(tmp_path, BASE + [("code", 'KEY = code_cell_fingerprint(NB, "def train_run(")')], "f.ipynb")
    assert code_cell_fingerprint(mention, "def train_run(") == code_cell_fingerprint(path, "def train_run("), \
        "a cell that only mentions the marker counts"
