"""Read photos of lab reports into editable CSV files.

Usage:
    python Custom_OCR.py --image report.jpg
    python Custom_OCR.py --image first.jpg --image second.jpg --output my_results

For every photo the output folder gets <name>_tests.csv (one row per test, the editable file),
<name>_fields.csv (one row per detected box) and <name>_boxes.jpg (the photo with its boxes).
"""

import argparse
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))


def parse_args(argv=None):
    from src import paths

    parser = argparse.ArgumentParser(description="Read photos of lab reports into editable CSV files.")
    parser.add_argument("--image", action="append", required=True, help="photo of a report; repeat for more photos")
    parser.add_argument("--output", default="output", help="folder for the CSV files and box pictures (default: output)")
    parser.add_argument("--models", default=str(paths.CHECKPOINTS_DIR / "tessdata_best"),
                        help="folder of the tessdata_best English model, downloaded there when the reader needs it")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from src.pipeline import load_reader

    reader = load_reader(REPO_DIR, args.models)
    for image in args.image:
        result = reader(image, args.output)
        tests = result["tests"]
        print(f"\n{image}: {len(tests)} test rows in {result['times']['total']:.1f} s")
        if len(tests):
            first = tests.iloc[0]
            print(f"Patient: {first['patient_name'] or first['patient_info_text']} | age {first['age_years']} | sex {first['sex']}"
                  f" | report date {first['report_date'] or '-'}")
            print(tests[["row", "test_name", "value", "unit", "reference_range", "needs_check"]].to_string(index=False))
        from src.app_helpers import photo_advice
        for message in photo_advice(result["fields"]):
            print("Note:", message)
        for kind, path in result["files"].items():
            print(f"{kind}: {path}")


if __name__ == "__main__":
    main()
