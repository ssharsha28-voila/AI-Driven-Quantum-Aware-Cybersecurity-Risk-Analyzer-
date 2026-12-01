
import json
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

folder = Path("../CIC_IDS_PROJECT/results/demo_model_top20")

metadata = json.loads(
    (folder / "metadata.json").read_text()
)

data = pd.read_csv("cic_test_stream.csv", low_memory=False)

y_true = data["Label"].astype(str).str.strip()

X = data[metadata["features"]].apply(
    pd.to_numeric, errors="coerce"
)
X = X.replace([np.inf, -np.inf], np.nan)

imputer = joblib.load(folder / "imputer.joblib")
scaler = joblib.load(folder / "scaler.joblib")
model = joblib.load(folder / "model.joblib")

X = scaler.transform(imputer.transform(X))
y_pred = model.predict(X)

# Standardize whitespace and capitalization in labels.
def normalize_label(label):
    return re.sub(r"\s+", "", str(label)).casefold()

y_true_normalized = y_true.map(normalize_label)
y_pred_normalized = pd.Series(y_pred).map(normalize_label)

labels = sorted(
    set(y_true_normalized) | set(y_pred_normalized)
)

print("\n=== TOP-20 MODEL: CORRECTED EVALUATION ===")
print(f"Accuracy: {accuracy_score(y_true_normalized, y_pred_normalized):.4f}")

print(
    "Macro precision:",
    precision_score(
        y_true_normalized, y_pred_normalized,
        average="macro", zero_division=0
    ),
)

print(
    "Macro recall:",
    recall_score(
        y_true_normalized, y_pred_normalized,
        average="macro", zero_division=0
    ),
)

print(
    "Macro F1:",
    f1_score(
        y_true_normalized, y_pred_normalized,
        average="macro", zero_division=0
    ),
)

print(
    "Weighted F1:",
    f1_score(
        y_true_normalized, y_pred_normalized,
        average="weighted", zero_division=0
    ),
)

print("\n=== PER-CLASS REPORT ===")
print(
    classification_report(
        y_true_normalized,
        y_pred_normalized,
        labels=labels,
        zero_division=0,
    )
)

print("\n=== CONFUSION MATRIX ===")
print(
    confusion_matrix(
        y_true_normalized,
        y_pred_normalized,
        labels=labels,
    )
)
print("Normalized class order:", labels)