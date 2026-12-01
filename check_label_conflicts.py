
from pathlib import Path
import pandas as pd

folder = Path("cleaned data")
files = sorted(folder.glob("*.csv"))

# Store each feature vector and the labels associated with it.
feature_labels = {}
total_rows = 0

for file in files:
    print(f"Checking: {file.name}")

    for chunk in pd.read_csv(file, chunksize=50_000, low_memory=False):
        # Exclude the target label; compare only the 78 features.
        features = chunk.drop(columns=["Label"])
        labels = chunk["Label"].astype("string").str.strip()

        # Hash the feature columns to compare identical feature vectors.
        hashes = pd.util.hash_pandas_object(features, index=False)

        for row_hash, label in zip(hashes, labels):
            key = int(row_hash)
            total_rows += 1

            if key not in feature_labels:
                feature_labels[key] = set()

            feature_labels[key].add(str(label))

print("\nChecking complete.")
print(f"Total rows examined: {total_rows:,}")

conflicts = {
    key: labels
    for key, labels in feature_labels.items()
    if len(labels) > 1
}

print(f"Feature hashes with conflicting labels: {len(conflicts):,}")

if conflicts:
    print("Example conflicting label sets:")
    for labels in list(conflicts.values())[:10]:
        print(sorted(labels))
