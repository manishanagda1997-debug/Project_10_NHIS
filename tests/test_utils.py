"""Tests for the helper functions in src/utils.py.

Run from the project folder:  python -m pytest tests
"""

import hashlib
import json

from src.utils import check_split_lock


def test_split_lock_finds_a_changed_or_missing_file(tmp_path):
    (tmp_path / "data" / "splits").mkdir(parents=True)
    split_file = tmp_path / "data" / "splits" / "splits.csv"
    split_file.write_text("image,split\na.jpg,test\n")
    lock = {"sha256": {"data/splits/splits.csv": hashlib.sha256(split_file.read_bytes()).hexdigest(),
                       "data/splits/split_manifest.json": "0" * 64}}
    (tmp_path / "data" / "splits" / "split_lock.json").write_text(json.dumps(lock))
    assert check_split_lock(tmp_path) == ["data/splits/split_manifest.json is missing"]
    split_file.write_text("image,split\na.jpg,train\n")
    assert "data/splits/splits.csv differs from the locked version" in check_split_lock(tmp_path)


def test_split_lock_is_missing():
    assert check_split_lock("/nonexistent_folder") == ["data/splits/split_lock.json is missing"]
