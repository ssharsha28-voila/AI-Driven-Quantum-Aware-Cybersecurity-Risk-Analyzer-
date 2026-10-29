# Exact filename changes for `app.py`

You only need to make the filename changes below. Do not change the
model prediction logic or the Top 20 feature list as part of this
filename-only update.

## 1. Keep these files in the project folder

Put these files in the same folder as `app.py` (unless your code already
points to a separate folder):

``` text
your-project/
├── app.py
├── rf_model.pkl
├── cic_test_stream.csv
├── feature_importance_deduplicated.csv
└── label_encoder.pkl   # only if your training code created/uses this file
```

## 2. In `app.py`, update the feature-importance CSV filename

Find the existing line that points to `feature_importance.csv`.

Change:

``` python
FEATURE_IMPORTANCE_FILE = BASE_DIR / "feature_importance.csv"
```

to:

``` python
FEATURE_IMPORTANCE_FILE = BASE_DIR / "feature_importance_deduplicated.csv"
```

If your code uses a different variable name, keep that variable name and
change only the filename string to
`"feature_importance_deduplicated.csv"`.

## 3. Check the other filenames

Make sure the file paths in `app.py` use these exact filenames:

``` python
MODEL_PATH = BASE_DIR / "rf_model.pkl"
DATASET_PATH = BASE_DIR / "cic_test_stream.csv"
ENCODER_PATH = BASE_DIR / "label_encoder.pkl"  # only if used
```

If the code already has these paths and filenames, leave them unchanged.
If your variable names differ, do not create duplicate variables; update
the existing filename strings instead.

## That's all for the filename update

The only confirmed filename change from the information provided is:

-   `feature_importance.csv` → `feature_importance_deduplicated.csv`

Keep `rf_model.pkl` and `cic_test_stream.csv` as they are if those are
the names of the files you actually have. `label_encoder.pkl` is
optional and should only be referenced if it exists and matches the
training model.

**Important:** Changing the feature-importance CSV filename only changes
which CSV the app reads. It does not retrain the Random Forest or prove
that the model expects exactly the Top 20 features.
