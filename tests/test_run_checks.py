"""Tests for the training-session checks in src/run_checks.py, on made-up files.

Run from the project folder:  python -m pytest tests
"""

from src.run_checks import preparation_problems, pretrained_problems, run_key, saved_run_problems, sha256_of

SETTINGS = {"imgsz": 1088, "batch": 8, "mosaic": 0.0}
VERSIONS = {"ultralytics": "8.4.215", "torch": "2.14.1+cu130"}


def make_repo(tmp_path):
    files = {"src/detector.py": "code", "data/labels/annotations.csv": "boxes",
             "data/splits/split_lock.json": "{}", "results/detector/dataset_manifest.csv": "files"}
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    preparation = {"code_sha256": {"src/detector.py": sha256_of(tmp_path / "src/detector.py")},
                   "inputs_sha256": {n: sha256_of(tmp_path / n) for n in files if n != "src/detector.py"},
                   "train_settings": dict(SETTINGS), "preflight_ok": True, **VERSIONS}
    return preparation


def test_an_unchanged_session_passes(tmp_path):
    preparation = make_repo(tmp_path)
    assert preparation_problems(preparation, tmp_path, VERSIONS, SETTINGS) == []


def test_changed_detector_code_and_annotations_are_found(tmp_path):
    preparation = make_repo(tmp_path)
    (tmp_path / "src/detector.py").write_text("changed code")
    (tmp_path / "data/labels/annotations.csv").write_text("changed boxes")
    problems = preparation_problems(preparation, tmp_path, VERSIONS, SETTINGS)
    assert any("src/detector.py differs" in p for p in problems)
    assert any("annotations.csv differs" in p for p in problems)


def test_changed_versions_settings_and_a_failed_gpu_check_are_found(tmp_path):
    preparation = make_repo(tmp_path)
    preparation["preflight_ok"] = None
    problems = preparation_problems(preparation, tmp_path, {"ultralytics": "8.4.216", "torch": "2.15.0"},
                                    {**SETTINGS, "mosaic": 0.5})
    assert any(p.startswith("ultralytics 8.4.216 differs") for p in problems)
    assert any(p.startswith("torch 2.15.0 differs") for p in problems)
    assert "TRAIN_SETTINGS differ from the settings that 04_detector.ipynb checked" in problems
    assert "the GPU check in 04_detector.ipynb did not pass" in problems


def test_missing_or_changed_pretrained_weights_are_found(tmp_path):
    (tmp_path / "a.pt").write_bytes(b"weights")
    preparation = {"pretrained_sha256": {"a.pt": sha256_of(tmp_path / "a.pt"), "b.pt": "0" * 64}}
    assert pretrained_problems(preparation, tmp_path) == ["b.pt is missing"]
    (tmp_path / "a.pt").write_bytes(b"other weights")
    assert "a.pt differs from the recorded pretrained weights" in pretrained_problems(preparation, tmp_path)


def test_run_key_changes_with_code_and_versions():
    code = {"src/detector.py": "abc", "training_code": "def", **VERSIONS}
    key = run_key("yolo26n.pt", "sha", "data", {**SETTINGS, "seed": 42}, code)
    assert key == run_key("yolo26n.pt", "sha", "data", {**SETTINGS, "seed": 42}, dict(code))
    assert key != run_key("yolo26n.pt", "sha", "data", {**SETTINGS, "seed": 42}, {**code, "src/detector.py": "abd"})
    assert key != run_key("yolo26n.pt", "sha", "data", {**SETTINGS, "seed": 42}, {**code, "torch": "2.15.0"})
    assert key != run_key("yolo26n.pt", "sha", "data", {**SETTINGS, "seed": 1}, code)


def test_corrupted_or_missing_saved_weights_are_found(tmp_path):
    (tmp_path / "best.pt").write_bytes(b"trained")
    recorded = sha256_of(tmp_path / "best.pt")
    assert saved_run_problems(recorded, tmp_path) == []
    (tmp_path / "best.pt").write_bytes(b"trained, then damaged")
    assert saved_run_problems(recorded, tmp_path)[0].endswith("differs from the weights recorded in runs.csv")
    (tmp_path / "best.pt").unlink()
    assert "is missing" in saved_run_problems(recorded, tmp_path)[0]
