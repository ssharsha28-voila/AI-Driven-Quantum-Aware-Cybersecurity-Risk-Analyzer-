
import pandas as pd
from pathlib import Path

# Input and output files
input_path = (
    Path("cleaned data")
    / "cic_ids2017_merged.csv"
)

output_path = (
    Path("cleaned data")
    / "cic_ids2017_merged_normalized.csv"
)

# Only correct the three known corrupted label names.
label_mapping = {
    "Web Attack \uFFFD Brute Force": "Web Attack - Brute Force",
    "Web Attack \uFFFD XSS": "Web Attack - XSS",
    "Web Attack \uFFFD Sql Injection": "Web Attack - Sql Injection",
}

# Process the large dataset in chunks to limit RAM usage.
chunk_size = 50_000
total_rows = 0
changed_rows = 0

with pd.read_csv(input_path, chunksize=chunk_size) as reader:
    first_chunk = True

    for chunk in reader:
        # Count affected rows before replacing the labels.
        affected = chunk["Label"].isin(label_mapping)
        changed_rows += int(affected.sum())

        # Replace label names only; feature values remain untouched.
        chunk["Label"] = chunk["Label"].replace(label_mapping)

        # Write the first chunk with headers, then append later chunks.
        chunk.to_csv(
            output_path,
            index=False,
            mode="w" if first_chunk else "a",
            header=first_chunk,
        )

        total_rows += len(chunk)
        first_chunk = False

print(f"Rows processed: {total_rows:,}")
print(f"Labels normalized: {changed_rows:,}")
print(f"Output saved to: {output_path}")
