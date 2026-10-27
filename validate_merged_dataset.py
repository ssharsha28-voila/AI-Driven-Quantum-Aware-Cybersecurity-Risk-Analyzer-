
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

file_path = Path("cleaned data") / "cic_ids2017_merged.csv"
chunk_size = 50_000
expected_rows = 2_572_527
expected_columns = 81

if not file_path.is_file():
    raise FileNotFoundError(f"Merged dataset not found: {file_path}")

# Read the header without loading the dataset.
columns = pd.read_csv(file_path, nrows=0).columns.tolist()

if len(columns) != expected_columns:
    raise ValueError(f"Expected {expected_columns} columns, found {len(columns)}")

if "Label" not in columns or "source_file" not in columns:
    raise ValueError("Required Label or source_file column is missing.")

feature_columns = [
    col for col in columns
    if col not in {"Label", "source_file", "feature_hash"}
]

# --------------------------------------------------
# 2. Inspect the dataset chunk by chunk
# --------------------------------------------------

total_rows = 0
missing_cells = 0
infinite_values = 0
non_numeric_chunks = 0
hash_mismatches = 0

label_counts = Counter()
source_counts = Counter()

for chunk_number, chunk in enumerate(
    pd.read_csv(
        file_path,
        chunksize=chunk_size,
        dtype={
            "Label": "str",
            "source_file": "str",
            "feature_hash": "uint64",
        },
        low_memory=False,
    ),
    start=1,
):
    total_rows += len(chunk)

    # Count missing values across all columns.
    missing_cells += int(chunk.isna().sum().sum())

    # Count rows by label and original source file.
    label_counts.update(chunk["Label"].value_counts().to_dict())
    source_counts.update(chunk["source_file"].value_counts().to_dict())

    # Check that all 78 features are numeric and finite.
    try:
        numeric_features = chunk[feature_columns].astype("float64")
        infinite_values += int(
            np.isinf(numeric_features.to_numpy()).sum()
        )
    except (ValueError, TypeError):
        non_numeric_chunks += 1
        continue

    # Recalculate feature hashes and compare with saved hashes.
    recalculated_hashes = pd.util.hash_pandas_object(
        numeric_features,
        index=False,
    ).to_numpy(dtype="uint64")

    saved_hashes = chunk["feature_hash"].to_numpy(dtype="uint64")

    hash_mismatches += int(
        np.count_nonzero(recalculated_hashes != saved_hashes)
    )

    if chunk_number % 10 == 0:
        print(f"Validated {total_rows:,} rows...")

# --------------------------------------------------
# 3. Report results
# --------------------------------------------------

print("\n" + "=" * 55)
print("MERGED DATASET VALIDATION")
print("=" * 55)

print(f"Rows found: {total_rows:,}")
print(f"Expected rows: {expected_rows:,}")
print(f"Columns found: {len(columns)}")
print(f"Missing cells: {missing_cells:,}")
print(f"Infinite feature values: {infinite_values:,}")
print(f"Chunks with non-numeric features: {non_numeric_chunks}")
print(f"Feature-hash mismatches: {hash_mismatches:,}")

print("\nLABEL DISTRIBUTION")
for label, count in sorted(label_counts.items()):
    print(f"{label}: {count:,}")

print("\nROWS PER SOURCE FILE")
for source, count in sorted(source_counts.items()):
    print(f"{source}: {count:,}")

checks = {
    "Row count": total_rows == expected_rows,
    "Column count": len(columns) == expected_columns,
    "No missing cells": missing_cells == 0,
    "No infinite features": infinite_values == 0,
    "All feature chunks numeric": non_numeric_chunks == 0,
    "Feature hashes consistent": hash_mismatches == 0,
    "Source counts sum correctly": sum(source_counts.values()) == total_rows,
    "Label counts sum correctly": sum(label_counts.values()) == total_rows,
}

print("\nVALIDATION CHECKS")
for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

if all(checks.values()):
    print("\nALL CHECKS PASSED")
else:
    print("\nVALIDATION NEEDS INVESTIGATION")
