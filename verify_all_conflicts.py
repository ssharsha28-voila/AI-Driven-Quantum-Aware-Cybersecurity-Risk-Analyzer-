
import pandas as pd

df = pd.read_csv("label_conflict_rows.csv", low_memory=False)

metadata = {"Label", "source_file", "feature_hash"}
feature_cols = [col for col in df.columns if col not in metadata]

exact_groups = 0
multiple_vector_groups = []

for feature_hash, group in df.groupby("feature_hash", sort=False):
    distinct_vectors = group[feature_cols].drop_duplicates()

    if len(distinct_vectors) == 1:
        exact_groups += 1
    else:
        multiple_vector_groups.append(feature_hash)

print(f"Conflicting hashes examined: {df['feature_hash'].nunique():,}")
print(f"Groups with exactly identical features: {exact_groups:,}")
print(f"Groups with multiple distinct feature vectors: {len(multiple_vector_groups):,}")

if multiple_vector_groups:
    print("\nHashes needing further investigation:")
    for feature_hash in multiple_vector_groups[:10]:
        print(feature_hash)
else:
    print("\nAll reported conflict groups have identical feature vectors.")
