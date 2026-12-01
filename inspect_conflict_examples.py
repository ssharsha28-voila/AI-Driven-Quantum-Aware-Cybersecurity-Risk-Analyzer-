
import pandas as pd

df = pd.read_csv("label_conflict_rows.csv", low_memory=False)

# Select 10 feature hashes to inspect.
sample_hashes = df["feature_hash"].drop_duplicates().head(10)

for feature_hash in sample_hashes:
    group = df[df["feature_hash"] == feature_hash]

    print("\n" + "=" * 70)
    print("Feature hash:", feature_hash)
    print(group[["Label", "source_file"]].to_string(index=False))

    features = group.drop(
        columns=["Label", "source_file", "feature_hash"]
    )

    # Show the feature values once if the rows are identical.
    unique_features = features.drop_duplicates()

    print("\nDistinct feature vectors:", len(unique_features))
    print(unique_features.iloc[0].to_string())
