"""Prepare a computer to run app.py.

    python setup_app.py

It checks that Tesseract is installed, that the detector matches its record and that a test read works. When the OCR settings use the
tessdata_best English model (Apache-2.0) and it is not yet on this computer, it downloads the model once and keeps
it only when its SHA-256 equals the one recorded in results/ocr/ocr_settings.json. The app itself never downloads
anything.
"""

import sys
import tempfile
import urllib.request
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))


def download_checked(url, target, sha256):
    """Download url to target through a temporary file that is kept only when its SHA-256 is the expected one."""
    from src.utils import file_sha256

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        part = Path(folder) / target.name
        urllib.request.urlretrieve(url, part)
        found = file_sha256(part)
        if found != sha256:
            raise RuntimeError(f"The downloaded model has SHA-256 {found[:16]}..., not the recorded {sha256[:16]}...; it is not kept")
        part.replace(target)


def main():
    from src import app_helpers as ah, paths, pipeline

    best_dir = paths.CHECKPOINTS_DIR / "tessdata_best"
    problems = []
    try:
        import pytesseract

        print("Tesseract", pytesseract.get_tesseract_version())
    except Exception as error:  # the Tesseract program is missing or not on the PATH
        problems.append(f"Tesseract is not available ({error})")
    model, want = ah.ocr_model_path(REPO_DIR, best_dir)
    if not model.is_file() and model.parent == best_dir:
        print(f"Downloading the tessdata_best English model to {model} ...")
        download_checked(pipeline.TESSDATA_BEST_URL, model, want)
        print("Downloaded; SHA-256 matches the record.")
    problems += ah.model_problems(REPO_DIR, best_dir)
    if not problems:
        with tempfile.TemporaryDirectory() as folder:
            problem = ah.reader_self_test(best_dir, folder, model=(str(model.parent), model.stem))
        if problem:
            problems.append(problem)
        else:
            print(f"Test read with the OCR model {model.name} and a whitelist: right")
    if not problems:
        note = ah.tesseract_note(REPO_DIR)
        if note:
            print("Note:", note)
    if problems:
        print("Not ready:\n" + "\n".join(f"- {p}" for p in problems))
        return 1
    print("Ready. Start the app with: streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
