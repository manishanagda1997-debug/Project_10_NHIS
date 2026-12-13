# Third-party notices

This project uses the following components. Their licences apply to them; the project itself is under AGPL-3.0 (see `LICENSE`).

| Component | Version or source | Licence | Role |
|---|---|---|---|
| Ultralytics | 8.4.215 | AGPL-3.0 | YOLO training and detection |
| YOLOv3u, YOLO26 and YOLO11 pretrained weights (the chosen one: YOLO26n) | `yolo26n.pt` from the Ultralytics assets release v8.4.0 (github.com/ultralytics/assets); SHA-256 `9b09cc8b…` in `results/detector/pretrained_weights.csv` | AGPL-3.0, as stated by Ultralytics for its models | starting point of the detector |
| Tesseract OCR engine | 5.3.4 | Apache-2.0 | reads the text in each field |
| tessdata_best English model | `eng.traineddata` from github.com/tesseract-ocr/tessdata_best (main); SHA-256 `8280aed0…` in `results/ocr/finetune_record.json` (start model) | Apache-2.0 | downloaded by `setup_app.py`; the starting point of the fine-tuning in `08_ocr_finetune.ipynb` |
| langdata_lstm files | `radical-stroke.txt`, `Latin.unicharset` and `Greek.unicharset` from github.com/tesseract-ocr/langdata_lstm (main); SHA-256 of each in `results/ocr/finetune_record.json` | Apache-2.0 | used only for the fine-tuning in `08_ocr_finetune.ipynb` |
| Fine-tuned OCR model | `model/ocr/lab.traineddata`, fine-tuned in `08_ocr_finetune.ipynb` from the tessdata_best English model (10 passes, kept by rule 9); SHA-256 in `results/ocr/ocr_settings.json` | Apache-2.0, as a modification of tessdata_best (see `model/ocr/NOTICE.txt`) | the OCR model used by the reader and the app |
| pytesseract | 0.3.13 | Apache-2.0 | Python link to Tesseract |
| OpenCV (opencv-python) | 4.14.0.94 | Apache-2.0 | image preparation |
| Streamlit | 1.68.0 | Apache-2.0 | the app |
| PyTorch | 2.14.1 | BSD-3-Clause | runs YOLO |
| NumPy | 2.4.6 | BSD-3-Clause | arrays |
| pandas | 2.2.3 | BSD-3-Clause | tables |
| SciPy | 1.16.3 | BSD-3-Clause | row matching |
| Pillow | 11.3.0 | MIT-CMU | image files |
| Matplotlib | 3.10.0 | Matplotlib licence (PSF-based) | figures |
| ImageHash | 4.3.2 | BSD-2-Clause | photo similarity checks |

The licence texts and notices come with each package or source download, at the sources named above.
