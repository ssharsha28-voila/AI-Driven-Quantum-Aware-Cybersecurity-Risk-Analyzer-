
import pandas as pd
from pathlib import Path

file_path = Path("cleaned data") / "cic_ids2017_merged.csv"

labels = pd.read_csv(
    file_path,
    usecols=["Label"],
    dtype={"Label": "str"},
    encoding="utf-8",
)["Label"]

print("UNIQUE LABELS AND COUNTS")
print("-" * 50)

for label, count in labels.value_counts().items():
    print(f"{label!r}: {count:,}")

print("\nWEB ATTACK LABEL CHARACTER INSPECTION")
print("-" * 50)

for label in labels.unique():
    if "Web Attack" in label:
        print(f"\nLabel: {label!r}")
        print(f"Unicode code points: {[f'U+{ord(c):04X}' for c in label]}")
