import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

folder = Path("results/demo_model")
metadata = json.loads((folder / "metadata.json").read_text())

df = pd.read_csv("cic_test_stream.csv")
features = metadata["features"]

X = df[features].apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

imputer = joblib.load(folder / "imputer.joblib")
scaler = joblib.load(folder / "scaler.joblib")
model = joblib.load(folder / "model.joblib")

X_scaled = scaler.transform(imputer.transform(X))
predictions = model.predict(X_scaled)

print("MODEL TEST PASSED")
print("Rows tested:", len(df))
print("Predictions produced:", len(predictions))
print("\nFirst 10 predictions:")
for actual, predicted in zip(df["Label"].head(10), predictions[:10]):
    print(f"Actual: {actual} | Predicted: {predicted}")

print("\nPrediction counts:")
print(pd.Series(predictions).value_counts().to_string())

if hasattr(model, "predict_proba"):
    print("\nFirst-row model confidence:",
          round(float(model.predict_proba(X_scaled[:1]).max()) * 100, 2), "%")
