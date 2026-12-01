
from pathlib import Path
import pandas as pd

folder = Path("cleaned data")
files = sorted(folder.glob("*.csv"))

# First pass: identify feature hashes associated with multiple labels.
feature_labels = {}

for file in files:
    print(f"Pass 1 — {file.name}")

    for chunk in pd.read_csv(file, chunksize=50_000, low_memory=False):
        labels = chunk["Label"].astype("string").str.strip()
        features = chunk.drop(columns=["Label"])

        hashes = pd.util.hash_pandas_object(features, index=False)

        for row_hash, label in zip(hashes, labels):
            key = int(row_hash)
            feature_labels.setdefault(key, set()).add(str(label))

conflict_hashes = {
    key for key, labels in feature_labels.items()
    if len(labels) > 1
}

print(f"\nConflicting feature hashes: {len(conflict_hashes):,}")

# Second pass: save matching rows with labels and source filenames.
output = Path("label_conflict_rows.csv")
first_write = True
matched_rows = 0

for file in files:
    print(f"Pass 2 — {file.name}")

    for chunk in pd.read_csv(file, chunksize=50_000, low_memory=False):
        labels = chunk["Label"].astype("string").str.strip()
        features = chunk.drop(columns=["Label"])
        hashes = pd.util.hash_pandas_object(features, index=False)

        mask = hashes.map(lambda value: int(value) in conflict_hashes)

        if mask.any():
            result = chunk.loc[mask].copy()
            result["Label"] = labels.loc[mask]
            result["source_file"] = file.name
            result["feature_hash"] = hashes.loc[mask].map(int).astype("string")

            result.to_csv(
                output,
                mode="w" if first_write else "a",
                header=first_write,
                index=False
            )

            matched_rows += len(result)
            first_write = False

print(f"\nRows saved for inspection: {matched_rows:,}")
print(f"Report: {output}")
