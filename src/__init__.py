"""Lab report OCR. On Windows, importing the package makes pytesseract split its options as on Linux."""

from src.tesseract_options import use_posix_split

use_posix_split()
