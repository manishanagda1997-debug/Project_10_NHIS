"""Option splitting for pytesseract on Windows.

pytesseract splits the config string with shlex in Windows mode on Windows. That mode keeps the double quotes
around a quoted path, so a folder such as "C:\\Users\\name\\My Drive\\...\\tessdata_best" reaches Tesseract with the
quotes inside the path, and the model or a whitelist file cannot be opened. On Linux and macOS, pytesseract
splits in POSIX mode, which removes the quotes. Every notebook and the final test run on Linux.

use_posix_split() makes pytesseract split in POSIX mode on Windows too, so quotes group a path and are then
removed, as on Linux. Backslashes are doubled before the split, so every backslash in a Windows path, including the
two at the start of a network path, reaches Tesseract unchanged. The change applies only when sys.platform is
"win32", and the src package turns it on when it is imported.
"""

import shlex
import sys
import types

import pytesseract.pytesseract as _pt


def _posix_split(text, comments=False, posix=True):
    # Each backslash is doubled first, so that POSIX mode keeps every backslash as it is, as Windows does. This
    # keeps the leading double backslash of a network path such as \\server\share.
    return shlex.split(text.replace("\\", "\\\\"), comments=comments, posix=True)


def use_posix_split(platform=None):
    """On Windows, make pytesseract split its config string in POSIX mode. Returns True when the change applies."""
    if (platform or sys.platform) != "win32":
        return False
    if getattr(_pt.shlex, "posix_split_for_windows", False):
        return True
    _pt.shlex = types.SimpleNamespace(split=_posix_split, quote=shlex.quote, posix_split_for_windows=True)
    return True
