"""Project folders for Colab and local runs."""

import importlib.util
from pathlib import Path


def running_in_colab():
    """Return True when the code runs on a Google Colab machine."""
    try:
        return importlib.util.find_spec("google.colab") is not None
    except (ImportError, ValueError):
        return False


def is_repo_dir(folder):
    """Return True when the folder is the root of this repository."""
    folder = Path(folder)
    return (folder / "src" / "paths.py").is_file() and (folder / "requirements.txt").is_file()


IN_COLAB = running_in_colab()

# The repository root is the parent of the src/ folder that holds this file.
REPO_DIR = Path(__file__).resolve().parents[1]
if not is_repo_dir(REPO_DIR):
    raise FileNotFoundError(f"Repository root not found above {Path(__file__).resolve()}")

# Files that belong to the repository.
LABELS_DIR = REPO_DIR / "data" / "labels"
GROUND_TRUTH_DIR = REPO_DIR / "data" / "ground_truth"
SPLITS_DIR = REPO_DIR / "data" / "splits"
PROVENANCE_DIR = REPO_DIR / "data" / "provenance"
MODEL_DIR = REPO_DIR / "model"
RESULTS_DIR = REPO_DIR / "results"

# The report photos and the hand-made labelling inputs are part of the repository.
RAW_IMAGES_DIR = REPO_DIR / "data" / "raw"
LABELLING_DIR = REPO_DIR / "labelling"

# Large generated files (training runs, downloaded OCR models, run outputs) go next to
# the repository folder, wherever it is: on Colab or on a laptop.
WORK_DIR = REPO_DIR.parent
NEW_CAPTURES_DIR = WORK_DIR / "new_captures"
CHECKPOINTS_DIR = WORK_DIR / "checkpoints"
RUN_OUTPUTS_DIR = WORK_DIR / "run_outputs"
