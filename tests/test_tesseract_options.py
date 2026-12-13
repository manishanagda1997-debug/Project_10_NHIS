import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import pytesseract.pytesseract as pt

from src import tesseract_options

REPO_DIR = Path(__file__).resolve().parents[1]
WINDOWS_DIR = r"C:\Users\manis\My Drive\project_10\checkpoints\tessdata_best"
WHITELIST = r"C:\Users\manis\AppData\Local\Temp\tmp1\value.cfg"


@pytest.fixture
def windows(monkeypatch):
    """pytesseract running as on Windows, with the command it would start captured instead of run."""
    monkeypatch.setattr(pt, "shlex", shlex)
    monkeypatch.setattr(sys, "platform", "win32")
    seen = {}

    class Stop(Exception):
        pass

    def fake_popen(args, **kwargs):
        seen["args"] = list(args)
        raise Stop

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(pt.subprocess, "Popen", fake_popen)
    return seen, Stop


def run(config, seen, stop):
    with pytest.raises(stop):
        pt.run_tesseract("in.png", "out", "tsv", "eng", config=config)
    return seen["args"]


def test_windows_split_keeps_quotes_without_the_fix(windows):
    seen, stop = windows
    args = run(f'--tessdata-dir "{WINDOWS_DIR}" --oem 1 --psm 6', seen, stop)
    assert f'"{WINDOWS_DIR}"' in args


def test_windows_split_gives_clean_paths_with_the_fix(windows):
    seen, stop = windows
    assert tesseract_options.use_posix_split()
    args = run(f'--tessdata-dir "{WINDOWS_DIR}" --oem 1 --psm 6 "{WHITELIST}"', seen, stop)
    assert WINDOWS_DIR in args and WHITELIST in args
    assert not any('"' in a for a in args)


def test_fix_is_safe_to_call_twice(windows):
    assert tesseract_options.use_posix_split() and tesseract_options.use_posix_split()


def test_no_change_off_windows(monkeypatch):
    monkeypatch.setattr(pt, "shlex", shlex)
    assert tesseract_options.use_posix_split("linux") is False
    assert pt.shlex is shlex


def test_same_arguments_as_linux_for_the_saved_settings(windows, monkeypatch):
    """The config strings read_crop builds give Tesseract the same arguments on Windows (fixed) and Linux."""
    seen, stop = windows
    config = '--tessdata-dir "/content/checkpoints/tessdata_best" --oem 1 --psm 7 "/tmp/w/unit.cfg"'
    tesseract_options.use_posix_split()
    win_args = run(config, seen, stop)
    monkeypatch.setattr(pt, "shlex", shlex)
    monkeypatch.setattr(sys, "platform", "linux")
    assert run(config, seen, stop) == win_args


def test_network_path_keeps_its_backslashes(windows):
    seen, stop = windows
    tesseract_options.use_posix_split()
    share = r"\\server\share\tessdata_best"
    args = run(f'--tessdata-dir "{share}" --psm 7', seen, stop)
    assert args[args.index("--tessdata-dir") + 1] == share


def test_importing_src_turns_the_fix_on_under_windows():
    """The mechanism the app and Custom_OCR.py rely on: importing the src package on Windows."""
    # pytesseract and the standard library load first, as Windows modules cannot load on Linux.
    code = ("import sys, shlex, types, pytesseract.pytesseract as pt; sys.platform = 'win32'; import src; "
            "print(getattr(pt.shlex, 'posix_split_for_windows', False))")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_DIR, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"


def test_importing_src_changes_nothing_off_windows():
    code = "import shlex, src, pytesseract.pytesseract as pt; print(pt.shlex is shlex)"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_DIR, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"
