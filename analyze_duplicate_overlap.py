
from pathlib import Path
from collections import defaultdict

import pandas as pd

folder = Path("cleaned data")
files = sorted(folder.glob("*.csv"))

# Map each row hash to the set of files where it occurs.
hash_to_files = defaultdict(set)

# Count rows and unique hashes in each file.
rows_per_file = defaultdict(int)

for file in files:
    print(f"Processing: {file.name}")

    for chunk in pd.read_csv(file, chunksize=50_000, low_memory=False):
        hashes = pd.util.hash_pandas_object(chunk, index=False)

        for value in hashes:
            key = int(value)
            rows_per_file[file.name] += 1
            hash_to_files[key].add(file.name)

print("\nRows per file:")
for name, count in rows_per_file.items():
    print(f"{name}: {count:,}")

print("\nHashes found in multiple files:")
overlap_count = 0

for row_hash, source_files in hash_to_files.items():
    if len(source_files) > 1:
        overlap_count += 1
        print(f"Hash {row_hash}: {', '.join(sorted(source_files))}")

print(f"\nUnique hashes occurring in multiple files: {overlap_count:,}")
