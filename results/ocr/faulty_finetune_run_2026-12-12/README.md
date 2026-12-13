# Faulty fine-tuning run (12 December 2026) — historical evidence only

These files are from a run of `08_ocr_finetune.ipynb` that is **not valid** and is **not** the final fine-tuning
result. The main run's folder still held the checkpoint of an execution on 10 December, and `lstmtraining` resumed
from it, so every pass count of the main run ended at training iteration 6800 (see `finetune_runs.csv`) instead of
its target (1360 for 2 passes). The model recorded as "2 passes" was therefore the earlier 10-pass model, while the
three page-held-out runs were trained fresh to 2 passes, so the keep decision in `finetune_record.json` compared
mismatched models.

The fix clears each run's checkpoints, pass models and log before its first pass (`fresh_run_folder` in
`src/ocr_finetune.py`) and stops the notebook unless every pass count ends exactly at its target iteration
(`check_iterations`). The valid records are the ones in `results/ocr/` from the corrected run.
