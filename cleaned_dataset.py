import pandas as pd
import numpy as np
import sys
import os

# --------------------------------------------------
# 1. Get input filename
# --------------------------------------------------

if len(sys.argv) < 2:
    print("ERROR: Please provide the CSV filename.")
    print('Example:')
    print('python cleaned_dataset.py "your_file.csv"')
    sys.exit()

filename = sys.argv[1]

input_file = os.path.join("raw_data", filename)

# Create output folder if it doesn't exist
os.makedirs("cleaned data", exist_ok=True)

# Create cleaned filename
base_name = os.path.splitext(filename)[0]
output_file = os.path.join(
    "cleaned data",
    base_name + "_cleaned.csv"
)

# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

print("\nLoading dataset...")
df = pd.read_csv(input_file)

print("Dataset loaded successfully!")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# --------------------------------------------------
# 3. Clean column names
# --------------------------------------------------

df.columns = df.columns.str.strip()

print("\nColumn names cleaned.")

# --------------------------------------------------
# 4. Clean labels
# --------------------------------------------------

df["Label"] = df["Label"].astype(str).str.strip()

print("\nLabel distribution:")
print(df["Label"].value_counts())

# --------------------------------------------------
# 5. Remove duplicate rows
# --------------------------------------------------

duplicate_count = df.duplicated().sum()

print("\nDuplicate rows:", duplicate_count)

df = df.drop_duplicates()

print("Rows after removing duplicates:", len(df))

# --------------------------------------------------
# 6. Replace infinity values with NaN
# --------------------------------------------------

infinity_count = np.isinf(
    df.select_dtypes(include=np.number)
).sum().sum()

print("\nInfinity values before handling:", infinity_count)

df.replace([np.inf, -np.inf], np.nan, inplace=True)

# --------------------------------------------------
# 7. Check missing values
# --------------------------------------------------

print("\nMissing values after replacing infinity:")

missing_values = df.isnull().sum()
print(missing_values[missing_values > 0])

# --------------------------------------------------
# 8. Remove rows containing missing values
# --------------------------------------------------

rows_with_missing = df.isnull().any(axis=1).sum()

print("\nRows containing missing values:", rows_with_missing)

df = df.dropna()

print(
    "Rows after removing missing/invalid values:",
    len(df)
)

# --------------------------------------------------
# 9. Check negative Flow Duration
# --------------------------------------------------

negative_duration_rows = df[df["Flow Duration"] < 0]

print("\nRows with negative Flow Duration:")
print(negative_duration_rows)

# Remove physically invalid negative Flow Duration
df = df[df["Flow Duration"] >= 0]

print(
    "\nRows after removing invalid Flow Duration values:",
    len(df)
)

# --------------------------------------------------
# 10. Check constant features
# --------------------------------------------------

constant_features = df.nunique()

print("\nConstant features:")
print(constant_features[constant_features == 1])

# NOTE:
# Constant features are NOT removed here.
# We will decide which features to remove after
# combining all CIC-IDS2017 datasets.

# --------------------------------------------------
# 11. Final sanity checks
# --------------------------------------------------

print("\n========== FINAL SANITY CHECK ==========")

print("\nMissing values remaining:")
print(df.isnull().sum().sum())

print("\nInfinity values remaining:")
print(
    np.isinf(
        df.select_dtypes(include=np.number)
    ).sum().sum()
)

print("\nDuplicate rows remaining:")
print(df.duplicated().sum())

print("\nFinal dataset shape:")
print(df.shape)

print("\nFinal label distribution:")
print(df["Label"].value_counts())

# --------------------------------------------------
# 12. Save cleaned dataset
# --------------------------------------------------

df.to_csv(output_file, index=False)

print("\nCleaned dataset saved successfully!")
print("Saved to:", output_file)