import numpy as np
import pandas as pd
from ripser import ripser
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

DATA_PATH = "cleaned data/cic_ids2017_conflict_free.csv"
SAMPLE_PER_CLASS = 100
POINTS_PER_CLOUD = 80
SEED = 42

print("Reading a small sample from the dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)

# Sample rows per class so rare attacks are represented when available.
sample = (
    df.groupby("Label", group_keys=False)
      .apply(lambda g: g.sample(min(len(g), SAMPLE_PER_CLASS), random_state=SEED))
      .reset_index(drop=True)
)

drop_cols = ["Label", "source_file", "feature_hash"]
X = sample.drop(columns=[c for c in drop_cols if c in sample.columns])
X = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median()).astype(np.float32)

# Remove constant and duplicate columns.
X = X.loc[:, X.nunique(dropna=False) > 1]
X = X.loc[:, ~X.T.duplicated()]

X_scaled = StandardScaler().fit_transform(X)
X_reduced = PCA(n_components=min(5, X_scaled.shape[1]), random_state=SEED).fit_transform(X_scaled)

rng = np.random.default_rng(SEED)
if len(X_reduced) > POINTS_PER_CLOUD:
    indices = rng.choice(len(X_reduced), POINTS_PER_CLOUD, replace=False)
    cloud = X_reduced[indices]
else:
    cloud = X_reduced

print(f"Sample rows: {len(sample)}")
print(f"Classes: {df['Label'].nunique()}")
print(f"Point-cloud shape: {cloud.shape}")
print("Computing persistent homology...")
diagrams = ripser(cloud, maxdim=1)["dgms"]

features = []
for dim, diagram in enumerate(diagrams):
    finite = diagram[np.isfinite(diagram[:, 1])]
    lifetimes = finite[:, 1] - finite[:, 0] if len(finite) else np.array([])
    features.extend([
        len(diagram),
        float(lifetimes.max()) if len(lifetimes) else 0.0,
        float(lifetimes.mean()) if len(lifetimes) else 0.0,
        float(lifetimes.sum()) if len(lifetimes) else 0.0,
    ])

out = pd.DataFrame([features], columns=[
    f"H{dim}_{stat}"
    for dim in range(len(diagrams))
    for stat in ["count", "max_lifetime", "mean_lifetime", "total_lifetime"]
])
out.to_csv("results/tda_smoke_test_features.csv", index=False)
print("Saved results/tda_smoke_test_features.csv")
print(out.to_string(index=False))



