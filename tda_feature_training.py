
from pathlib import Path

import numpy as np
import pandas as pd
from ripser import ripser
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score

DATA = Path("cleaned data/cic_ids2017_conflict_free.csv")
OUT = Path("results")
OUT.mkdir(exist_ok=True)

SEED = 42
PER_CLASS = 100
NEIGHBOURHOOD = 40

print("Loading a stratified sample...")
df = pd.read_csv(DATA)
parts = [
    group.sample(n=min(PER_CLASS, len(group)), random_state=SEED)
    for _, group in df.groupby("Label")
]
df = pd.concat(parts, ignore_index=True)

y = df["Label"].astype(str).to_numpy()
excluded = ["Label", "source_file", "feature_hash"]
X = df.drop(columns=[c for c in excluded if c in df.columns])
X = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)

# Split before fitting imputation, scaling, or PCA.
indices = np.arange(len(df))
train_idx, test_idx = train_test_split(
    indices, test_size=0.25, random_state=SEED, stratify=y
)

prep = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    PCA(n_components=5, random_state=SEED),
)
X_train = prep.fit_transform(X.iloc[train_idx])
X_test = prep.transform(X.iloc[test_idx])

# TDA is calculated from nearby training flows only.
# Each test flow remains the item being classified.
def tda_features(query_points, reference_points, k=NEIGHBOURHOOD):
    result = []
    for i, point in enumerate(query_points):
        distances = np.linalg.norm(reference_points - point, axis=1)
        nearest = np.argsort(distances)[:min(k, len(distances))]
        cloud = reference_points[nearest]

        diagrams = ripser(cloud, maxdim=1)["dgms"]
        features = []
        for diagram in diagrams:
            finite = diagram[np.isfinite(diagram[:, 1])]
            if len(finite):
                life = finite[:, 1] - finite[:, 0]
                features.extend([
                    len(finite), life.max(), life.mean(), life.sum()
                ])
            else:
                features.extend([0.0, 0.0, 0.0, 0.0])
        result.append(features)

        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(query_points)} flows")

    return np.asarray(result, dtype=float)


print("Calculating training TDA features...")
F_train = tda_features(X_train, X_train)

print("Calculating test TDA features...")
F_test = tda_features(X_test, X_train)

model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=SEED,
    n_jobs=-1,
)
model.fit(F_train, y[train_idx])
pred = model.predict(F_test)

report = classification_report(
    y[test_idx], pred, zero_division=0
)
score = f1_score(y[test_idx], pred, average="macro", zero_division=0)

print("\nTDA neighbourhood baseline")
print(report)
print(f"Macro F1: {score:.4f}")

np.savez_compressed(
    OUT / "tda_neighbourhood_features.npz",
    X_train=F_train,
    X_test=F_test,
    y_train=y[train_idx],
    y_test=y[test_idx],
)
(OUT / "tda_neighbourhood_report.txt").write_text(
    report + f"\nMacro F1: {score:.4f}\n",
    encoding="utf-8",
)
print("Saved TDA features and report in results/")
