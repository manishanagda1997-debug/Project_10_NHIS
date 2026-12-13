"""Streamlit app: upload photos of lab reports, check and correct what the reader found, and download the tables.

Start it from the project folder, so that .streamlit/config.toml applies:

    streamlit run app.py

The models must be in place first (python setup_app.py checks them and downloads the English OCR model once).
"""

import os

# An extra safeguard only: the setting that switches off Ultralytics' usage events is settings["sync"], set below.
os.environ.setdefault("YOLO_OFFLINE", "1")

import sys
import threading
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import streamlit as st

from src import app_helpers as ah, paths

BEST_DIR = paths.CHECKPOINTS_DIR / "tessdata_best"
MAX_MB = ah.MAX_BYTES // (1024 * 1024)
CONFIG = {"browser.gatherUsageStats": False, "server.address": "localhost", "server.maxUploadSize": MAX_MB,
          "client.toolbarMode": "minimal"}
PRIVACY = f"""
- The app runs on the computer that starts it and listens only on that computer (localhost).
- Each photo is written to a temporary folder for reading, under a name the app chooses, and the folder is deleted
  when the reading ends, also when it fails. Deleted files are removed, not securely erased.
- The tables and box pictures stay in the memory of this browser session until **Clear everything** is pressed or the
  tab is closed. The app keeps no copy of the uploaded files.
- Photos, tables and text are processed locally by the app on this computer. They are not intentionally sent to any
  outside service. Ultralytics' usage events and Streamlit's usage statistics are switched off.
- Report photos carry personal health details. Read only reports you are allowed to process.
"""

st.set_page_config(page_title="Lab report reader", layout="wide")


@st.cache_resource
def telemetry_off():
    """Switch off Ultralytics' usage events once per app process, before the detector is loaded."""
    return ah.disable_telemetry()


@st.cache_resource(max_entries=1, show_spinner="Loading the detector and the OCR settings...")
def load_reader(hashes):
    """The reader, loaded once for each set of model hashes; a changed model or record gives a new reader."""
    return ah.load_checked_reader(REPO_DIR, BEST_DIR, dict(hashes))


@st.cache_resource
def reading_lock():
    """One lock for the whole app process: two photos are never read at the same time."""
    return threading.Lock()


state = st.session_state
for key, value in {"uploads": {}, "errors": {}, "seen": {}, "failed": {}, "next_number": 1, "version": 0, "uploader": 0}.items():
    state.setdefault(key, value)

st.title("Lab report reader")
st.write("Upload one or more photos of lab reports. The app finds the fields on each photo, reads them and groups "
         "them into test rows. Each photo is read on its own, and results are never joined across photos, even when "
         "photos come from the same report. The column cells_to_check names the cells that need checking; correct any cell and "
         "download the results as CSV files.")
with st.expander("How to read the results"):
    st.markdown("""Every box the app reads gets a review status (column **Review status** in *Detailed reading*),
with the reason in the column next to it. The status is a review aid, not a measured probability of being right;
the OCR and detector confidence scores are separate measures.

| Review status | Meaning |
|---|---|
| read exactly | the reading is a known text of that column, letter for letter |
| corrected to known text | the reading was close to exactly one known text, which is shown (for example CLLA → C.L.I.A); the original reading is kept next to it |
| corrected using its test row | the test name of the same row was read exactly, and every training photo prints this text for that test; units are only ever corrected this way |
| read (no known list) | a value, patient line or date that passed its checks; it is read three times, and the three readings agree |
| cut at photo edge | the field is cut by the edge of the photo, so only the visible part is shown (for example "IN B-12" for "VITAMIN B-12") |
| check | the reader could not settle the reading; it is shown as read and named in cells_to_check |

Three agreeing readings show that the readings are consistent, not that they are right: the same engine can make the
same mistake three times. The column **Note** says when a field touches the left or right edge of the photo: its first
or last letters may be hidden or only half visible, and Tesseract can read a half letter as a whole wrong one (half an
E as B). The known texts come from the Thyrocare report pages of the training photos only.""")
with st.expander("Privacy"):
    st.markdown(PRIVACY)

# Checks before any photo is read.
if telemetry_off() is not False:
    st.error("Ultralytics' usage events could not be switched off, so the app does not read photos.")
    st.stop()
wrong_config = [k for k, v in CONFIG.items() if st.get_option(k) != v]
if wrong_config:
    st.error("The app's settings in .streamlit/config.toml are not in force (" + ", ".join(wrong_config) + "). "
             "Start the app from the project folder with: streamlit run app.py")
    st.stop()
problems = ah.model_problems(REPO_DIR, BEST_DIR)
if problems:
    st.error("The reader is not ready:\n\n" + "\n".join(f"- {p}" for p in problems))
    st.code("python setup_app.py", language="bash")
    st.stop()
note = ah.tesseract_note(REPO_DIR)
if note:
    st.warning(note)
reader = load_reader(tuple(sorted(ah.model_hashes(REPO_DIR, BEST_DIR).items())))
if ah.events_enabled():
    st.error("Ultralytics' usage events are on, so the app does not read photos.")
    st.stop()

# Uploads.
files = st.file_uploader("Photos of lab reports", type=["jpg", "jpeg", "png"], accept_multiple_files=True,
                         max_upload_size=MAX_MB, key=f"uploader_{state.uploader}",
                         help=f"JPEG or PNG, at most {MAX_MB} MB each. Several photos can be selected at once.")
new_files = [f for f in files or [] if f.file_id not in state.seen]
if files:
    st.caption(f"{len(files)} photo{'s' if len(files) != 1 else ''} selected, "
               f"{ah.size_text(sum(f.size for f in files))} in total; {len(new_files)} not read yet.")
read_col, clear_col = st.columns([1, 5])
if read_col.button("Read the photos", type="primary", disabled=not new_files):
    progress = st.progress(0.0, text="Reading...")
    for i, upload in enumerate(new_files):
        number, name = state.next_number, ah.safe_name(upload.name)
        state.next_number += 1
        # A photo that failed before is read again: its old failure is replaced by this attempt.
        earlier = state.failed.pop(upload.file_id, None)
        if earlier is not None:
            state.errors.pop(earlier, None)
        state.seen[upload.file_id] = number
        try:
            state.uploads[number] = {"name": name, **ah.read_upload(upload.getvalue(), number, reader, reading_lock())}
        except Exception as error:  # one failed photo does not stop the others
            message = f"The file {error}." if isinstance(error, ah.UploadError) else f"{type(error).__name__}: {error}"
            state.errors[number] = {"name": name, "message": message + " Press Read the photos to try it again."}
            # A failed photo is not marked as read, so it can be tried again without clearing everything.
            del state.seen[upload.file_id]
            state.failed[upload.file_id] = number
        progress.progress((i + 1) / len(new_files), text=f"Read {i + 1} of {len(new_files)}")
    state.version += 1
    st.rerun()
if clear_col.button("Clear everything"):
    for key in ["uploads", "errors", "seen", "failed"]:
        state[key] = {}
    state.uploader += 1
    state.version += 1
    st.rerun()

if not state.uploads and not state.errors:
    st.stop()

# Overview of the batch.
st.header("Overview")
status = ah.photo_status(state.uploads, state.errors)
for column, (label, number) in zip(st.columns(5), ah.overview(status).items()):
    column.metric(label, number)
st.dataframe(ah.status_view(status), hide_index=True)

# Each photo on its own.
st.header("Each photo")
for line in status.itertuples():
    number = int(line.upload)
    with st.container(border=True):
        st.subheader(f"Upload {number:03d}: {line.image}")
        if line.status == "Reading failed":
            st.error(f"Reading failed. {line.message}")
            continue
        upload = state.uploads[number]
        st.caption(f"{line.status}. {line.test_rows} test rows, {line.seconds} s.")
        for message in ah.photo_advice(upload["fields"]):
            st.warning(message)
        st.dataframe(ah.details_card(upload).rename(columns={"detail": "Detail", "read": "As read", "check": "Check"}),
                     hide_index=True)
        if not line.test_rows:
            st.warning("No test rows are found on this photo.")
        with st.expander("Photo with the detected boxes"):
            if upload["picture"]:
                st.image(upload["picture"], caption="Detected boxes with their row numbers", width=760)
        with st.expander("Detailed reading"):
            st.dataframe(ah.evidence(upload).rename(columns=ah.EVIDENCE_LABELS), hide_index=True)

if not state.uploads:
    st.warning("No photo of this batch could be read. The photo status can still be downloaded.")
    st.download_button("Download the photo status (ZIP)", ah.status_only_zip(state.errors), file_name="lab_report_status.zip",
                       mime="application/zip", on_click="ignore")
    st.stop()

# Each editor has a read-only copy above it, with a cells_to_check column first.
st.header("Check and correct")
st.write("The column cells_to_check names the cells the reader asks you to check. The search and the filter change only the "
         "read-only tables; the editable tables always show every row. The downloads keep the reader's flags in "
         "needs_check and list every changed cell in edited_cells; the fields file keeps the reader's own text unchanged.")
search_col, filter_col = st.columns([3, 2])
search = search_col.text_input("Search the read-only tables", placeholder="Test name, value or photo name")
needs_only = filter_col.radio("Show", ["All rows", "Rows to check"], horizontal=True) == "Rows to check"
report_table, tests_table = ah.edit_tables(state.uploads)
# Every editable cell is text, so that values such as "<0.5" or "4.5-12" can be typed as they are printed.
text_columns = {c: st.column_config.TextColumn(c) for c in ah.REPORT_COLUMNS + ah.ROW_COLUMNS}
st.subheader("Report details")
st.dataframe(ah.check_view(ah.filter_view(report_table, search, needs_only)), hide_index=True)
edited_report = st.data_editor(report_table, key=f"report_{state.version}", hide_index=True, num_rows="fixed",
                               disabled=["upload", "image", "patient_info_text", "needs_check"], column_config=text_columns)
st.subheader("Tests")
if len(tests_table):
    st.dataframe(ah.check_view(ah.filter_view(tests_table, search, needs_only)), hide_index=True)
edited_tests = st.data_editor(tests_table, key=f"tests_{state.version}", hide_index=True, num_rows="fixed",
                              disabled=["upload", "image", "row", "row_kind", "needs_check", "cut_at_edge"], column_config=text_columns)

st.info("Cells not named in cells_to_check have not been verified and may still contain errors. Always check "
        "extracted information against the original report.")

# Downloads.
final = ah.final_tests(state.uploads, edited_report, edited_tests)
fields = ah.combined_fields(state.uploads)
st.caption(f"Changed cells: {ah.edited_cell_count(final)}")
left, middle, right = st.columns(3)
left.download_button("Download the tests CSV", ah.csv_bytes(final), file_name="lab_report_tests.csv", mime="text/csv",
                     on_click="ignore", type="primary")
middle.download_button("Download the fields CSV", ah.csv_bytes(fields), file_name="lab_report_fields.csv",
                       mime="text/csv", on_click="ignore")
right.download_button("Download everything (ZIP)", ah.results_zip(state.uploads, state.errors, final, fields),
                      file_name="lab_report_results.zip", mime="application/zip", on_click="ignore",
                      help="tests.csv, fields.csv, photo_status.csv and one tests file per photo")
