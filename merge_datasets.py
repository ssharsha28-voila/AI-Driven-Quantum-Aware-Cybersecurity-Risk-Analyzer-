
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. Define the input files and output location
# --------------------------------------------------

data_dir = Path("cleaned data")
output_file = data_dir / "cic_ids2017_merged.csv"

input_files = [
    "Friday-WorkingHours-Afternoon-DDos_cleaned.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX_cleaned.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX_cleaned.csv",
    "Monday-WorkingHours.pcap_ISCX_cleaned.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX_cleaned.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX_cleaned.csv",
    "Tuesday-WorkingHours.pcap_ISCX_cleaned.csv",
    "Wednesday-workingHours.pcap_ISCX_cleaned.csv",
]

input_paths = [data_dir / name for name in input_files]

# --------------------------------------------------
# 2. Check that all input files exist
# --------------------------------------------------

missing_files = [str(path) for path in input_paths if not path.is_file()]

if missing_files:
    raise FileNotFoundError(
        "The following input files were not found:\n"
        + "\n".join(missing_files)
    )

# --------------------------------------------------
# 3. Check that all files have the same schema
# --------------------------------------------------

reference_columns = pd.read_csv(
    input_paths[0], nrows=0, encoding="utf-8-sig"
).columns.tolist()

if "Label" not in reference_columns:
    raise ValueError("The input files must contain a 'Label' column.")

for path in input_paths[1:]:
    columns = pd.read_csv(
        path, nrows=0, encoding="utf-8-sig"
    ).columns.tolist()

    if columns != reference_columns:
        raise ValueError(
            f"Schema mismatch detected in {path.name}"
        )

# All original columns except Label are measured features.
feature_columns = [
    column for column in reference_columns if column != "Label"
]

# Force consistent numeric types so feature hashes are comparable.
feature_dtypes = {column: "float64" for column in feature_columns}
feature_dtypes["Label"] = "str"

# --------------------------------------------------
# 4. Merge one file at a time, using chunks
# --------------------------------------------------

chunk_size = 50_000
total_rows = 0
rows_per_file = {}

print(f"Input files: {len(input_paths)}")
print(f"Original features: {len(feature_columns)}")
print(f"Chunk size: {chunk_size:,}")
print("Starting merge...\n")

for file_number, path in enumerate(input_paths, start=1):
    file_rows = 0

    print(f"[{file_number}/{len(input_paths)}] Processing {path.name}")

    for chunk in pd.read_csv(
        path,
        chunksize=chunk_size,
        dtype=feature_dtypes,
        encoding="utf-8-sig",
        low_memory=False,
    ):
        # Identify the original file for every row.
        chunk["source_file"] = path.name

        # Hash the features only, excluding Label and source_file.
        # Identical feature vectors should receive the same hash.
        chunk["feature_hash"] = pd.util.hash_pandas_object(
            chunk[feature_columns],
            index=False,
        ).astype("uint64")

        # Write the first chunk with a header; append all later chunks.
        chunk.to_csv(
            output_file,
            mode="w" if total_rows == 0 else "a",
            header=(total_rows == 0),
            index=False,
            encoding="utf-8",
        )

        rows_written = len(chunk)
        file_rows += rows_written
        total_rows += rows_written

    rows_per_file[path.name] = file_rows
    print(f"    Rows processed: {file_rows:,}")

# --------------------------------------------------
# 5. Verify the merged output
# --------------------------------------------------

expected_columns = (
    reference_columns + ["source_file", "feature_hash"]
)

actual_columns = pd.read_csv(
    output_file, nrows=0, encoding="utf-8-sig"
).columns.tolist()

if actual_columns != expected_columns:
    raise ValueError("The merged output has an unexpected schema.")

expected_rows = sum(rows_per_file.values())

if total_rows != expected_rows:
    raise ValueError("The merge row count does not match the input totals.")

print("\n" + "=" * 55)
print("MERGE COMPLETED")
print("=" * 55)
print(f"Output file: {output_file}")
print(f"Original feature columns: {len(feature_columns)}")
print("Label column: 1")
print("Metadata columns: source_file, feature_hash")
print(f"Total output columns: {len(expected_columns)}")
print(f"Total rows written: {total_rows:,}")
print(f"Schema verification: PASSED")
print(f"Output size: {output_file.stat().st_size / (1024**2):,.2f} MB")
print("\nRows processed per input file:")

for filename, count in rows_per_file.items():
    print(f"  {filename}: {count:,}")

print("\nOriginal input files were not modified.")
