import json
from pathlib import Path
import pandas as pd

source = Path("..") / "CIC_IDS_PROJECT" / "cleaned data" / "cic_ids2017_conflict_free.csv"
metadata_path = Path("results") / "demo_model" / "metadata.json"
output = Path("cic_test_stream.csv")

with metadata_path.open(encoding="utf-8") as f:
    metadata = json.load(f)

features = metadata["features"]
needed = features + ["Label"]
collected = []

print("Reading dataset in chunks...")

for chunk in pd.read_csv(source, usecols=needed, chunksize=100_000, low_memory=False):
    chunk = chunk.replace([float("inf"), -float("inf")], float("nan"))
    for label, group in chunk.groupby("Label", dropna=True):
        already = sum(len(part) for part in collected if len(part) and part["Label"].iloc[0] == label)
        remaining = max(0, 20 - already)
        if remaining:
            collected.append(group.head(remaining))
    counts = {}
    for part in collected:
        if len(part):
            label = part["Label"].iloc[0]
            counts[label] = counts.get(label, 0) + len(part)
    if len(counts) >= len(metadata["classes"]) and all(counts.get(label, 0) >= 20 for label in metadata["classes"]):
        break

if not collected:
    raise SystemExit("No labelled rows were found. Check the CSV's Label column.")

sample = pd.concat(collected, ignore_index=True)
sample = sample.drop_duplicates()
sample.to_csv(output, index=False)

print(f"Saved {len(sample)} rows to {output.resolve()}")
print("Labels included:")
print(sample["Label"].value_counts().to_string())
