"""Checks that a training session uses exactly the code, inputs, software and settings that
04_detector.ipynb checked, and that a saved training run is still the one that was recorded."""

import hashlib
import json
from pathlib import Path


def sha256_of(path):
    """SHA-256 hash of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preparation_problems(preparation, repo_dir, versions, train_settings):
    """Differences between this session and the record of 04_detector.ipynb (preparation.json): the
    detector code and the recorded inputs must have the same SHA-256 hashes, Ultralytics and PyTorch the
    same versions, the training settings must be equal and the GPU check must have passed. An empty list
    means that nothing differs."""
    repo = Path(repo_dir)
    problems = []
    files = {"src/detector.py": preparation["code_sha256"]["src/detector.py"], **preparation["inputs_sha256"]}
    for name, expected in files.items():
        path = repo / name
        if not path.exists():
            problems.append(f"{name} is missing")
        elif sha256_of(path) != expected:
            problems.append(f"{name} differs from the version that 04_detector.ipynb checked")
    for library in ("ultralytics", "torch"):
        if versions.get(library) != preparation.get(library):
            problems.append(f"{library} {versions.get(library)} differs from {preparation.get(library)} in 04_detector.ipynb")
    if preparation.get("train_settings") != train_settings:
        problems.append("TRAIN_SETTINGS differ from the settings that 04_detector.ipynb checked")
    if preparation.get("preflight_ok") is not True:
        problems.append("the GPU check in 04_detector.ipynb did not pass")
    return problems


def pretrained_problems(preparation, pretrained_dir):
    """Pretrained weight files that are missing or differ from their recorded SHA-256 hashes."""
    problems = []
    for name, expected in preparation["pretrained_sha256"].items():
        path = Path(pretrained_dir) / name
        if not path.exists():
            problems.append(f"{name} is missing")
        elif sha256_of(path) != expected:
            problems.append(f"{name} differs from the recorded pretrained weights")
    return problems


def run_key(model_file, pretrained_sha256, dataset_fingerprint, settings, code):
    """Fingerprint of one training run: the model and its pretrained weights, the dataset, the settings
    with the seed, and `code` (the detector code hash, the training code fingerprint and the Ultralytics
    and PyTorch versions). A finished run is reused only when its key is the same."""
    content = {"model": model_file, "pretrained_sha256": pretrained_sha256, "dataset": dataset_fingerprint,
               "settings": settings, "code": code}
    return hashlib.sha256(json.dumps(content, sort_keys=True, default=str).encode()).hexdigest()[:16]


def saved_run_problems(recorded_sha256, store):
    """Problems with the saved weights of a finished run: best.pt must exist and have the SHA-256 hash
    recorded in runs.csv."""
    best = Path(store) / "best.pt"
    if not best.exists():
        return [f"{best} is missing although runs.csv records the run as finished"]
    if sha256_of(best) != recorded_sha256:
        return [f"{best} differs from the weights recorded in runs.csv"]
    return []
