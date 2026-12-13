# Version 1 snapshot

This folder keeps Version 1 of the project: the code, models, records and results of the first complete run of
notebooks 00 to 10, including the one-time final test (`results/final_test/run_20261211T062610Z-e90036`).
Version 2 (the known-text check, the reading marks, the threshold rule, the YOLOv3u candidate and the new
fine-tuning selection) lives in the main project folder.

Every file below that a Version 1 record fingerprints was checked against that fingerprint when this folder was
made:

- `results/final_test/run_20261211T062610Z-e90036/inputs_sha256.json`: Custom_OCR.py, data/*, model/detector.pt,
  model/detector_record.json, requirements.txt, results/ocr/ocr_settings.json, results/pipeline/pipeline_record.json
  and src/{detector,evaluation,final_test,fingerprints,ocr,paths,pipeline,utils}.py match byte for byte; the code
  cells of notebooks/10_final_test.ipynb match `code_cells_fingerprint`.
- `results/detector/preparation.json` and `training_record.json`: notebooks 04 and 05.
- `model/detector_record.json` (`code_cells_06`): notebook 06.
- `results/ocr/finetune_record.json`: notebook 08 and src/ocr_finetune.py.
- `results/pipeline/pipeline_record.json`: notebook 09.

`app.py`, `src/app_helpers.py` and `setup_app.py` are the Version 1 app as reviewed in stage 9; the other files
were not changed between the versions. The report photos are not included.
