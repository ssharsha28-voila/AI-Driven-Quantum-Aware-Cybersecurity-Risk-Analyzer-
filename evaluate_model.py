
import json
from pathlib import Path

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

folder = Path("results/demo_model")
metadata = json.loads((folder / "metadata.json").read_text())
data = pd.read_csv("cic_test_stream.csv", low_memory=False)

y_true = data["Label"].astype(str).str.strip()
X = data[metadata["features"]].apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

imputer = joblib.load(folder / "imputer.joblib")
scaler = joblib.load(folder / "scaler.joblib")
model = joblib.load(folder / "model.joblib")

X = scaler.transform(imputer.transform(X))
y_pred = model.predict(X)

print("\n=== OVERALL METRICS ===")
print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
print(f"Macro precision: {precision_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
print(f"Macro recall: {recall_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
print(f"Macro F1: {f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
print(f"Weighted F1: {f1_score(y_true, y_pred, average='weighted', zero_division=0):.4f}")

print("\n=== PER-CLASS REPORT ===")
print(classification_report(y_true, y_pred, zero_division=0))

print("\n=== CONFUSION MATRIX ===")
print(confusion_matrix(y_true, y_pred, labels=model.classes_))
print("Class order:", list(model.classes_))
