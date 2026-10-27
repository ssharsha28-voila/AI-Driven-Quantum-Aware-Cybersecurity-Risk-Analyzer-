
from pathlib import Path
import pandas as pd
import numpy as np

# Folder containing the eight cleaned CIC-IDS2017 CSV files
DATA_FOLDER = Path("cleaned data")

files = sorted(DATA_FOLDER.glob("*.csv"))

if not files:
    raise FileNotFoundError(
        "No CSV files found inside the 'cleaned data' folder."
    )

print(f"Datasets found: {len(files)}")

for file in files:
    print("\n" + "=" * 75)
    print(f"FILE: {file.name}")

    try:
        # Load one dataset at a time to limit memory usage.
        df = pd.read_csv(file, low_memory=False)

        print(f"Rows: {len(df):,}")
        print(f"Columns: {len(df.columns)}")

        # Check the expected target column.
        if "Label" not in df.columns:
            print("ERROR: Label column is missing!")
            continue

        # Check missing values.
        missing_cells = int(df.isna().sum().sum())
        print(f"Missing cells: {missing_cells:,}")

        # Check duplicate rows.
        duplicate_rows = int(df.duplicated().sum())
        print(f"Duplicate rows: {duplicate_rows:,}")

        # Inspect labels across the entire dataset.
        print("\nLabel distribution:")
        print(df["Label"].astype("string").str.strip().value_counts(
            dropna=False
        ).to_string())

        # Check whether numeric columns contain infinity.
        numeric = df.select_dtypes(include=np.number)
        infinite_cells = int(
            np.isinf(numeric.to_numpy()).sum()
        )
        print(f"\nInfinite numeric values: {infinite_cells:,}")

        # Check numeric columns for non-numeric values.
        non_numeric_columns = [
            col for col in df.columns
            if col != "Label"
            and not pd.api.types.is_numeric_dtype(df[col])
        ]
        print(
            "Non-numeric feature columns:",
            non_numeric_columns
        )

    except Exception as error:
        print(f"ERROR while validating file: {error}")

print("\nValidation complete. No files were modified.")
