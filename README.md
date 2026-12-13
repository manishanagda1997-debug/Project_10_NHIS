# Lab Report OCR

This project reads a photo of a lab report and turns it into a table you can edit. For every test on the page you
get the test name, the result, the unit, the reference range and the method, plus the patient's name, age, sex and
the report date. The table is saved as a CSV file.

It marks the readings that need checking. Cells that are not marked have not been verified and may still contain
errors. The tool reads printed text; it does not interpret the results or provide a medical assessment. Always
check the extracted information against the original report.

```bash
python Custom_OCR.py --image report.jpg
```

There is also a small app where you upload photos, check the results, fix anything that is wrong and download
the table.

The project presentation (15 slides) is in [docs/Lab_Report_OCR.pptx](docs/Lab_Report_OCR.pptx). On GitHub, open it and click "View raw" to download it.

![The fields found on a vitamin report page (a validation photo)](docs/images/example_boxes.jpg)

## How it works

The photo goes through five steps:

1. **Find the fields.** A YOLO model (YOLO26n) draws a box around each important field: the patient line, the
   report date, each test name, value, unit, reference range and method, and the lab's comment.
2. **Clean each box.** Each box is cut out, made 4 times bigger and turned into clean black text on a white
   background. This follows the steps in the project brief, and each step was kept only if it made the reading
   better on the training photos.
3. **Read the text.** Tesseract 5.3.4 reads the text in each box with a model fine-tuned on line crops from the
   training photos (notebook 08). The fine-tuned model was kept because it read better than the stock model on the
   validation photos and was no worse on any page left out of training (`results/ocr/finetune_record.json`).
4. **Check the reading.** Many columns on this report can only hold a few different texts. For example, the
   method column only ever says C.L.I.A, PHOTOMETRY or CALCULATED. When Tesseract reads "CLLA", the app may correct
   it to "C.L.I.A" if the known-text list gives one clear match. Otherwise it keeps the original reading and marks
   it for checking. The lists come from the training photos only, and the original reading is always kept. No
   digit is changed into another digit. A unit is corrected only when the test name in the same row was read
   exactly and every training photo prints the same unit for that test. Values, dates and patient lines are read
   three times with different settings. A field is marked for checking when the readings differ or when it fails
   its format or confidence check. Agreement does not guarantee that the reading is correct.
5. **Build the table.** The boxes are joined into one row per test, based on where they sit on the page.

Every cell gets a review status, with the reason next to it. The status helps you decide what to check; it is not
a measured probability of being right.

| Review status | What it means | Validation fields | Exactly right |
|---|---|---|---|
| read exactly | Tesseract read a known text, letter for letter | 226 | 226 |
| read (no known list) | a value, date or patient line that passed its checks | 78 | 78 |
| corrected using its test row | the test name in the same row was read exactly, and every training photo prints this text for that test | 8 | 8 |
| corrected to known text | the reading was close to one known text, so that text is shown | 2 | 2 |
| cut at photo edge | part of the field is outside the photo, so only the visible part is shown | 26 | 21 |
| check | the app is not sure; the text is shown as read, for you to check | 12 | 2 |

The last two columns come from the 15 validation photos (`results/pipeline/validation_reading_status.csv`). They
show how the statuses behaved on those photos, not a guarantee for new photos.

## The data

We got 100 phone photos of Thyrocare lab reports, with no labels. When we looked closely, we found they all come
from just **3 pages** of 2 reports: a thyroid page (51 photos), a liver page (21) and a vitamin page (28). Many of
the photos show highly similar views of the same printed page.

We created 2,379 field records across the 100 photos, each with a box and the exact printed text. We labelled one
base photo of each page by hand (85 boxes), moved those boxes to the other photos, and checked every photo box by
box; 1,987 of the moved boxes were corrected by hand. The labelling rules are in `docs/labelling_guide.md`. Then we
split the photos into three groups and locked the split (`data/splits/split_lock.json`):

- **Training (65 photos):** for training the models and building the known-text lists.
- **Validation (15 photos):** for choosing settings and checking each improvement.
- **Final test (20 photos):** for one final evaluation of the first version of the reader (V1).

Image similarity was reviewed when creating the split. One visually indistinguishable group still spans the
training and validation sets, so validation results on the thyroid page may be optimistic.

The photos and the files created from them are included for this project with the internship manager's
permission. They are not covered by the code licence and must not be reused or shared outside this project without
permission from the dataset owner. See `DATA_TERMS.md`.

## Results

Every number below comes from a file in `results/`, `model/` or `v1/` that the notebooks write.

**Finding the fields.** Five detectors were trained the same way and compared on the validation photos: YOLOv3u
(the YOLOv3 named in the brief), YOLO26n, YOLO26s, YOLO11n and YOLO11s (`results/detector/candidates.csv`). The
rule, fixed before training, picks the smallest model within 0.01 mAP50-95 of the best.

| Model | Parameters | Validation mAP50-95 | Validation mAP50 | Training time (T4) |
|---|---|---|---|---|
| YOLOv3u | 103.8 M | 0.830 | 0.995 | 115 min |
| **YOLO26n (chosen)** | **2.6 M** | **0.832** | **0.995** | **9 min** |
| YOLO26s | 10.0 M | 0.831 | 0.995 | 16 min |
| YOLO11n | 2.6 M | 0.836 | 0.995 | 8 min |
| YOLO11s | 9.5 M | 0.830 | 0.995 | 11 min |

All five were within 0.01 of the best, so the smallest one, YOLO26n, was chosen. Training it again with two other
seeds moved its mAP50-95 by 0.016 at most. Its confidence threshold is 0.46: every tested threshold from 0.23 to 0.70
gave the same, highest F1 on the validation photos, and 0.46 is the middle of that range (`results/detector/threshold.json`).

**Reading the text.** Fields read exactly right on the validation photos, using the labelled boxes
(`results/ocr/chosen_versus_brief.csv` and `results/ocr/finetune_validation_comparison.csv`):

| Reader | Fields exactly right | Macro character error rate (CER) |
|---|---|---|
| Tesseract with the brief's settings | 59.9% | 0.161 |
| Tesseract with the chosen settings | 69.3% | 0.060 |
| Fine-tuned Tesseract with the chosen settings | 92.3% | 0.012 |

This comparison measures OCR on labelled boxes. The complete pipeline also applies field checks and corrections,
so its final result is measured separately below.

**The whole reader.** From detection to the final table, on the 15 validation photos
(`results/pipeline/pipeline_record.json`):

| Measure | Result |
|---|---|
| Fields found | 352 of 352 |
| Fields exactly right | 95.7% |
| Macro character error rate (CER) | 0.010 |
| Table cells right | 96.0% (312 of 325) |
| Test rows complete (every field placed in its row) | 65 of 65 |
| Test rows with every cell right | 53 of 65 (81.5%) |

All 65 rows are complete, but only 53 have every cell right: a complete row can still hold a misread unit or
range. Most remaining errors are in reference ranges and units.

These validation results are not an independent estimate: the detector threshold and the OCR confidence cut-off
were chosen on the validation photos, and the other OCR settings were chosen on the training photos and checked on
validation.

**The final test (V1).** The first version of the reader (V1) was evaluated once on the 20 locked test photos
(`v1/results/final_test/`). V1 used the stock Tesseract model and a detector threshold of 0.70. Its detector found
463 of 466 labelled fields with no false boxes (mAP50-95 0.852); 73.4% of fields were exactly right, 71.6% of
table cells were right and 26.7% of test rows had every cell right. The reader described above was improved after
that test and has been evaluated on the validation photos only, so the two sets of numbers are not a comparison.
Notebook 10 reproduces the V1 test from the `v1/` folder; the reproduction gave the same 40 recorded measures
as the original (`results/final_test/v1_reproductions/`).

The final test measures new photos of the three report pages. It does not measure other reports, laboratories
or layouts.

Three logs record the test runs, each with its own purpose:

- `v1/results/final_test/test_run_log.csv`: the original V1 final test, with one "started" and one "finished"
  line.
- `results/final_test/test_run_log.csv`: an identical copy of that original log, kept with the project's results.
- `results/final_test/v1_reproductions/reproduction_log.csv`: one line for each reproduction by notebook 10.

## The app

![The app after reading one photo](docs/images/app_overview.png)

You can upload one photo or many. For each photo the app shows the table, the detected boxes and every reading,
and it warns you when the photo is cut at the edge or the print is small. You can fix any cell before you
download. The app runs on your own computer. Uploaded photos are stored temporarily while they are being read,
and the temporary files are deleted when reading finishes, also when it fails. They are not securely erased.

![The tables you can check and correct](docs/images/app_results.png)

## How to run it

1. Install **Tesseract 5.3.4**, and check that `tesseract --version` works in a terminal.
2. Install the Python libraries (Python 3.11 or newer) and check the setup:

   ```bash
   pip install -r requirements_app.txt
   python setup_app.py
   ```

3. Read photos from the command line:

   ```bash
   python Custom_OCR.py --image report.jpg
   python Custom_OCR.py --image first.jpg --image second.jpg --output my_results
   ```

   For each photo you get `<name>_tests.csv` (one row per test), `<name>_fields.csv` (one row per box, with the
   raw reading and its mark) and `<name>_boxes.jpg` (the photo with its boxes).

4. Or start the app from the project folder:

   ```bash
   streamlit run app.py
   ```

**Running the notebooks again.** Open the notebooks in Google Colab (or Jupyter) and run them in order, from `00`
to `10`. The project folder can be anywhere: in Google Drive, cloned into `/content`, or on your own computer.
Notebooks `04`, `05` and `07` train detectors and need a GPU (a T4 is enough); the others run on a CPU. Large
files that the notebooks make, such as training runs and the stock OCR model, are saved in folders next to the
project folder. The split and the original V1 test have safeguards against accidental changes:

- Notebook `03` checks the locked split against the photos and labels instead of writing it again
  (`results/splits/split_verification.json`).
- Notebook `10` reproduces the V1 final test in a separate copy of `v1/` and saves each run in a new folder.
- On a local computer, notebook `10` also needs `nbformat`, `nbclient` and `ipykernel`.

## What is in this repository

```
app.py, Custom_OCR.py, setup_app.py   the app, the command-line script and the setup check
src/                                  all the project code
notebooks/                            the notebooks, 00 to 10, run in this order
data/raw/                             the 100 report photos (see DATA_TERMS.md)
data/labels/                          the boxes we drew
data/ground_truth/                    the true text of every field
data/splits/                          which photo is in training, validation or test, and the split lock
data/known_text.json                  the known texts of each column, from the training photos
labelling/                            the hand-typed texts and review decisions behind the labels
model/                                the YOLO model and the fine-tuned Tesseract model
results/                              every result table the notebooks write
v1/                                   the first version of the reader and its final test, kept unchanged
tests/                                automatic tests for the code (python -m pytest)
docs/                                 the presentation (Lab_Report_OCR.pptx), the labelling guide and the README images
```

## Limitations and future work

- **Only 3 pages from one lab.** All 100 photos come from 3 Thyrocare pages, so the results show how well the
  reader handles new photos of these pages. It has not been evaluated on other laboratories or report layouts.
  When one page was left out of detector training, F1 on that page fell to between 0.17 and 0.59
  (`model/detector_record.json`).
- **New text on a new layout.** When the vitamin page was left out of the OCR fine-tuning, about 55% of the
  characters in its never-seen text were read wrongly, by both the stock and the fine-tuned model
  (`results/ocr/finetune_unseen_texts.csv`). Its reference ranges are printed over several lines, which the other
  pages never do. A new layout needs its own labelled photos.
- **Small print.** A whole page is about 635 pixels wide, so letters are only 6 to 7 pixels tall. Small print is
  one source of errors; reference ranges, units and similar-looking characters are others.
- **Validation is not a fresh test.** Settings were chosen on the validation photos, and one group of
  near-identical photos spans training and validation.
- **Future work:** collect reports from other labs and pages, retrain the detector and the OCR model on them,
  widen the known-text lists, test whether sharper photos read better, and flag values outside the printed
  reference range for human review, without interpreting them.

## Author

Manisha Nagda
