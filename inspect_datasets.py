
from pathlib import Path
import pandas as pd

folder = Path("cleaned data")
files = sorted(folder.glob("*.csv"))

print(f"CSV files found: {len(files)}")

reference_columns = None

for file in files:
    print("\n" + "=" * 70)
    print("FILE:", file.name)

    try:
        # Read only 5 rows to inspect the schema without loading
        # the entire large CSV into memory.
        sample = pd.read_csv(file, nrows=5, low_memory=False)

        columns = list(sample.columns)
        print("Columns:", len(columns))
        print("Has Label column:", "Label" in columns)
        print("First 10 columns:", columns[:10])

        if "Label" in sample.columns:
            print("Sample labels:", sample["Label"].unique().tolist())

        if reference_columns is None:
            reference_columns = columns
            print("This is the reference schema.")
        elif columns == reference_columns:
            print("Schema: MATCHES the first file exactly.")
        else:
            missing = sorted(set(reference_columns) - set(columns))
            extra = sorted(set(columns) - set(reference_columns))

            print("Schema: DIFFERENT from the first file.")
            print("Columns missing compared with first file:", missing)
            print("Additional columns:", extra)

    except Exception as error:
        print("ERROR:", error)

print("\nInspection complete.")
