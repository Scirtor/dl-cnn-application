# Operation Night Shift

This project scores phishing URLs and HDFS log event sequences. URLs are treated as strings and are never visited.

## Setup

Use Python 3.13 and install the pinned packages in a virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Run from the project directory. The saved models in `models/` are sufficient for prediction.

```powershell
python predict.py redteam_urls.csv redteam_predictions.csv
python predict.py hdfs_sample.csv hdfs_predictions.csv
```

Input CSVs must contain exactly one of the columns `url` or `events`. Events are space-separated IDs such as `E5 E22 E5`. Other columns are preserved. The output adds `score` and `alert` using the validation threshold saved with the model.

## Reproduction

Run the executed notebooks in order. Raw datasets are excluded from the submission. For a full rebuild, put the PhiUSIIL CSV at `data/phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv` and the HDFS preprocessed files `Event_traces.csv`, `anomaly_label.csv`, and `HDFS.log_templates.csv` in `data/hdfs/`. Notebook 01 creates the URL split, and notebook 04 creates the held-out log file. Training is CPU intensive.

```powershell
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 01_urls_baseline.ipynb 02_char_cnn.ipynb 03_redteam.ipynb 04_hdfs_rnn.ipynb 05_handover.ipynb
```

Sources in `nb_src/` use `#%%` cell delimiters. Run `python build_nb.py NAME` to regenerate a notebook before execution. Rebuilding overwrites its existing outputs. Notebook 03 depends on 02 and notebook 05 depends on 04.

## Notes

The URL split follows the supplied Domain field. Removing the www prefix reveals some host overlap. Log splits use distinct block IDs and may share event sequences. Scores and thresholds reflect the supplied datasets and require validation on current traffic.

The CNN notebook reuses the saved checkpoint by default. Set `REUSE_CHECKPOINT = False` in the notebook to train again. The saved learning curves came from the completed training run. The initial evaluation encountered a scikit-learn serialization incompatibility. The supplied baselines were migrated to the pinned version and their predictions checked for equivalence. Original copies remain in the local ignored models/original_supplied directory and are excluded from the submission.
