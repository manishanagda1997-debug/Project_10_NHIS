"""Small helper functions used across the notebooks."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import IMAGE_EXTENSIONS, PAGE_GROUPS_BY_SIZE


def set_seed(seed):
    """Fix the seeds of Python, NumPy and PyTorch (CPU and GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def list_images(folder):
    """Return the image files in a folder, sorted by name."""
    folder = Path(folder)
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def page_group(image_path):
    """Return the page group (thyroid, liver or vitamin) from the image size."""
    with Image.open(image_path) as image:
        return PAGE_GROUPS_BY_SIZE.get(image.size, "unknown")


def file_sha256(path):
    """Return the SHA-256 hash of a file, used to confirm which file version runs."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_split_lock(repo_dir):
    """Problems with the locked split; an empty list means that every file listed in
    data/splits/split_lock.json is present and matches its locked SHA-256 hash."""
    repo_dir = Path(repo_dir)
    lock_file = repo_dir / "data" / "splits" / "split_lock.json"
    if not lock_file.exists():
        return ["data/splits/split_lock.json is missing"]
    lock = json.loads(lock_file.read_text(encoding="utf-8"))
    problems = []
    for name, expected in lock["sha256"].items():
        path = repo_dir / name
        if not path.exists():
            problems.append(f"{name} is missing")
        elif file_sha256(path) != expected:
            problems.append(f"{name} differs from the locked version")
    return problems
