
from pathlib import Path
import pandas as pd

folder = Path("cleaned data")
files = sorted(folder.glob("*.csv"))

seen = set()
total_rows = 0
cross_file_duplicates = 0

for file in files:
    print(f"Checking: {file.name}")

    # Read only the label and feature values, one file at a time.
    for chunk in pd.read_csv(file, chunksize=50_000, low_memory=False):
        # Hash each complete row, including its label.
        row_hashes = pd.util.hash_pandas_object(
            chunk, index=False
        )

        for value in row_hashes:
            key = int(value)
            total_rows += 1

            if key in seen:
                cross_file_duplicates += 1
            else:
                seen.add(key)

print("\nCross-file duplicate check complete.")
print(f"Rows examined: {total_rows:,}")
print(f"Repeated row hashes: {cross_file_duplicates:,}")
