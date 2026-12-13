# Labelling guide

Each report photo gets a box around every field the tool reads, and each field gets the exact text printed in it. The boxes train and test the field detector. The text is the reference for measuring how well the reading step works.

## Field classes

The class numbers are fixed and always used in this order.

| No. | Class | What the box covers | Where it appears | Example text |
|---|---|---|---|---|
| 0 | `patient_info` | The text after "NAME :" on one line: the patient's name and the age and sex in brackets | All three pages, once | `ASHIM SENGUPTA (58Y/M)` |
| 1 | `report_date` | The date on the report-released line (RRT) in the footer, without the time | Vitamin page only, once | the date as printed |
| 2 | `test_name` | The name of one test | Once per test row | `BILIRUBIN - TOTAL` |
| 3 | `value` | The result of one test | Once per test row | `0.57` |
| 4 | `unit` | The unit of one result | Once per test row | the unit as printed |
| 5 | `reference_range` | The normal or reference range of one test | Once per test row | the range as printed |
| 6 | `technology` | The measuring method of one test, from the TECHNOLOGY column | Once per test row | `C.L.I.A` |
| 7 | `lab_comment` | The laboratory's interpretation after "Comments :", without the label; one box even when it runs over several lines | Thyroid page only, once | `SUGGESTING THYRONORMALCY` |

Fields that a doctor does not need are not labelled: the processing and sample collection addresses, contact details, the package name after "TEST ASKED", "REF. BY", the times on the footer lines and the explanation paragraphs. The "Method :" lines are not labelled either, because they spell out the same measuring method as the TECHNOLOGY column in longer free text. The line "Please correlate with clinical conditions." is a fixed line printed on every page, not an interpretation of the result, so it is not a `lab_comment`.

## Box rules

1. **The box covers the field only, never its printed label.** For example, the `patient_info` box starts after "NAME :", the `report_date` box starts after "RRT", and a value box does not include the column heading "VALUE".
2. **The box is tight.** Every character and every visible part of the field is inside the box, with about one pixel of paper between the dark strokes of the characters and each edge. No text from a neighbouring field is inside the box. Boxes belonging to different fields in the same image never overlap. Where two fields sit close together, their boxes meet in the blank space between them. A box edge never cuts through the dark part of a character.
3. **One box per field.** When a field runs over two lines (for example, a long test name), one box covers both lines.
4. **A reference range printed as several lines forms one box.** The four Vitamin D bands (deficiency, insufficiency, sufficiency, toxicity) together are the reference range of that test, so one `reference_range` box covers the whole block. Band names such as "DEFICIENCY" or "Normal" belong to the range and sit inside the box; a heading such as "Reference Range" does not.
5. **Text cut by the image edge.** When part of a field lies outside the photo, the box covers the visible part of the field up to the image edge, including a character that the edge cuts through, so every visible part of the field stays inside the box. The text holds only complete, reliably readable characters, so an incomplete character stays out of the text. The box and the text can therefore differ by a partly visible character.
6. **Ruled lines.** Table lines and underlines stay outside the box wherever at least one row of paper separates them from the characters. On a tilted photograph, a ruled line can rise or fall across the width of an upright box and enter one corner. When no upright box can contain all the characters while excluding that line, the box retains every character and only the unavoidable part of the line remains inside. This is recorded as a corner of a tilted line and checked visually.

## Coordinates

Box corners are in original image pixels, with the origin at the top-left corner of the image. For an image of width W and height H, every box satisfies 0 ≤ x1 < x2 ≤ W and 0 ≤ y1 < y2 ≤ H. The right and bottom edges are exclusive, so the box covers the pixel columns x1 to x2 − 1 and the rows y1 to y2 − 1. A crop of the image with `image[y1:y2, x1:x2]` gives exactly the box.

## Expected fields

`data/labels/expected_fields.csv` lists, for each page, every field that the page prints or could print: one `patient_info`, one `report_date` on the vitamin page, one `lab_comment` on the thyroid page, and the five fields of every test row (`test_name`, `technology`, `value`, `unit`, `reference_range`). It comes from the three base images. Test rows are numbered from the top of the base page (`T01`, `T02`, …), and a row keeps the same number in every image of that page. For example, the third test of the liver page is `P2-T03` in all 21 liver images.

## Field records

Every image has exactly one row in `data/labels/annotations.csv` for each of its page's expected fields, including fields that have no box. A field is therefore never silently missing: it has a box, or a state that explains why it has none. This file is the single source of all labels. The YOLO label files are generated from it and are never edited by hand.

| Column | Meaning |
|---|---|
| `annotation_id` | Unique ID of the field in this image, for example `thyrocare_0_7635-P2-T03-value` |
| `image` | Image file name |
| `page_id` | `P1` thyroid, `P2` liver or `P3` vitamin |
| `class_id`, `class_name` | Class from the table above |
| `test_row_id` | The test row the field belongs to, as listed in `expected_fields.csv` (for example `P2-T03`); empty for `patient_info`, `report_date` and `lab_comment` |
| `x1`, `y1`, `x2`, `y2` | Box corners as defined under Coordinates; empty when the field has no box |
| `raw_text` | The text exactly as printed and visible in this image |
| `visibility_status` | One of the five states below |
| `transcription_status` | `certain`, `uncertain`, or `not_applicable` when the field has no box |
| `uncertainty_note` | Which character or box edge is unclear and why; empty when both are certain |
| `box_status` | `certain` when the box edges are clear, `uncertain` when the field's position or extent cannot be judged with confidence, `not_applicable` when the field has no box |
| `box_source` | `manual` (drawn by hand), `transferred` (moved from the base image and accepted) or `corrected` (moved, then adjusted by hand); empty when the field has no box |

### Visibility states

| State | Meaning | Box | Text |
|---|---|---|---|
| `visible_complete` | The whole field is inside the photo | Yes | All characters |
| `edge_truncated_readable` | Part of the field is cut off by the image edge, and the visible characters can all be read | Yes, visible part | Only the visible characters |
| `edge_truncated_unreadable` | Part of the field is cut off, and some visible characters cannot be read | Yes, visible part | The readable characters, with the status `uncertain` |
| `outside_image` | The field is printed on the report but lies completely outside this photo | No | Empty, status `not_applicable` |
| `not_present` | The report does not print this field at all (for example, a test without a unit) | No | Empty, status `not_applicable` |

A field with the state `outside_image` or `not_present` is never counted as a missed detection.

## Text rules

1. The text is written exactly as printed: the same capital letters, spaces, punctuation, brackets and symbols. For example, `(58Y/M)` stays `(58Y/M)`.
2. The text follows the printed page, never what the value "should" be. A printed typing mistake stays in the text.
3. Spaces follow the print: one space for each visible gap, and no space where the print has none. For example, the liver page prints `0.3-1.2` but `45 - 129`.
4. A field printed on several lines keeps its line breaks, in printed order. In the base text files, the printed lines are typed on one line with ` // ` between them.
5. A character that the image edge cuts through is left out. The text never guesses what lies outside the photo.
6. When a character cannot be read with certainty, `raw_text` keeps the best reading, `transcription_status` is `uncertain`, and `uncertainty_note` names the character and the reason. No marker is ever written into `raw_text` itself. A field with uncertain text but a clear box still trains the detector; its text is kept out of the strict character-level reading score and reported separately.
7. A box whose position or extent cannot be judged with confidence gets `box_status` `uncertain` and a note. An image with an uncertain box stays out of detector training, and the uncertain box is left out of the detector scores, so an unclear box never counts as trusted ground truth.

## How the labels are made

1. The three base images (one per page: `thyrocare_0_5074.jpg` thyroid, `thyrocare_0_7635.jpg` liver, `thyrocare_0_532.jpg` vitamin) are labelled by hand, box by box, and their text is typed in.
2. For every other image, the homography from its base image into that image is measured again and saved with its alignment checks. The transfer is first tried on one image per page, and those three images are checked before the rest are moved. The four corners of each base box are moved through it, the smallest upright box around them becomes the new box, and that box is clipped to the image border. A box that ends up with no area, an unusual shape or a large overlap with another box is flagged. A box that the border clips gets an edge state.
3. The text of each moved box starts as the base text. Every image is then checked by eye, with its numbered boxes drawn on it. A moved box keeps the gap of the hand-drawn base box, so it stays as it is unless it misses part of the field, includes text of another field, or sits in the wrong place; only then is it corrected by hand. A box that already holds the whole field is never tightened further, because a tighter box can cut the edges of characters. Each flagged or edge-cut field gets its own text and state for that image.
4. All labels are checked a second time, field by field, against the original image, not against the first check. A pixel check on every box edge flags places where an edge may cut through a character; each flag is checked in the photo and either corrected or accepted with its reason in the log. Every disagreement is recorded in `data/labels/label_review_log.csv` with the issue, the values before and after the change, and the final decision, and the original entry is never overwritten without a log line. Where two boxes overlap, the overlapping edges move into the blank space between the two fields until the boxes no longer overlap. Both boxes can be fitted again to their characters. Apart from this, a box that already contains the complete field becomes smaller only to exclude non-target printed content, such as a neighbouring field, heading, underline or ruled line, when a clear paper gap allows its removal. The moved edge always keeps paper between it and the characters. If no safe boundary exists, the field is flagged for manual review rather than reducing the box through printed text.
5. A reconciliation report closes the labelling. For every page and class it confirms that every expected field has a record, every visible field has a box, no `outside_image` or `not_present` field has a box, every uncertain text has a note, no box edge cuts through a character of its field, no two boxes overlap, no ruled line stays inside a box where a row of paper allows its removal, every corner of a tilted line has a review decision, the YOLO files match `annotations.csv`, and there are no duplicate IDs, invalid boxes or unreviewed records.
