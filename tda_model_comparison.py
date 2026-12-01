
from pathlib import Path

import numpy as np
import pandas as pd
from ripser import ripser
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA = Path("cleaned data/cic_ids2017_conflict_free.csv")
OUT = Path("results")
OUT.mkdir(exist_ok=True)

SEED = 42
PER_CLASS = 100
K = 40

# 1. Recreate the same reproducible stratified sample.
print("Loading sample...")
df = pd.read_csv(DATA)

df = pd.concat([
    g.sample(n=min(PER_CLASS, len(g)), random_state=SEED)
    for _, g in df.groupby("Label")
], ignore_index=True)

y = df["Label"].astype(str).to_numpy()
excluded = ["Label", "source_file", "feature_hash"]
X = df.drop(columns=[c for c in excluded if c in df.columns])
X = X.select_dtypes(include=[np.number])
X = X.replace([np.inf, -np.inf], np.nan)

# 2. Split before fitting preprocessing.
from sklearn.model_selection import GroupShuffleSplit

splitter = GroupShuffleSplit(
    n_splits=1, test_size=0.25, random_state=SEED
)

train_idx, test_idx = next(
    splitter.split(df, y, groups=df["feature_hash"])
)

train_hashes = set(df.iloc[train_idx]["feature_hash"])
test_hashes = set(df.iloc[test_idx]["feature_hash"])

print("Train rows:", len(train_idx))
print("Test rows:", len(test_idx))
print("Hash overlap:", len(train_hashes & test_hashes))
print("Classes in train:", len(set(y[train_idx])))
print("Classes in test:", len(set(y[test_idx])))

imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X.iloc[train_idx])
X_test = imputer.transform(X.iloc[test_idx])

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# PCA is used only to construct manageable TDA point clouds.
pca = PCA(n_components=5, random_state=SEED)
P_train = pca.fit_transform(X_train)
P_test = pca.transform(X_test)

# 3. Build TDA summaries from nearest training points.
def summarize(diagram):
    if len(diagram) == 0:
        return [0.0, 0.0, 0.0, 0.0]

    finite = diagram[np.isfinite(diagram[:, 1])]
    if len(finite) == 0:
        return [0.0, 0.0, 0.0, 0.0]

    lifetimes = finite[:, 1] - finite[:, 0]
    return [
        float(len(lifetimes)),
        float(np.max(lifetimes)),
        float(np.mean(lifetimes)),
        float(np.sum(lifetimes)),
    ]


def make_tda(query, reference, exclude_self=False):
    output = []
    for i, point in enumerate(query):
        distances = np.linalg.norm(reference - point, axis=1)

        # Prevent a training point from using itself as a neighbour.
        if exclude_self:
            distances[i] = np.inf

        nearest = np.argsort(distances)[:min(K, len(reference))]
        diagrams = ripser(reference[nearest], maxdim=1)["dgms"]
        output.append(summarize(diagrams[0]) + summarize(diagrams[1]))

        if (i + 1) % 100 == 0:
            print(f"TDA: {i + 1}/{len(query)}")

    return np.asarray(output, dtype=float)


print("Computing training TDA features...")
T_train = make_tda(P_train, P_train, exclude_self=True)

print("Computing test TDA features...")
T_test = make_tda(P_test, P_train)

y_train, y_test = y[train_idx], y[test_idx]

# 4. Compare all models on exactly the same held-out flows.
experiments = {
    "Original features": (X_train, X_test),
    "TDA features": (T_train, T_test),
    "Hybrid features": (
        np.hstack([X_train, T_train]),
        np.hstack([X_test, T_test]),
    ),
}

summary = []
reports = []

for name, (A_train, A_test) in experiments.items():
    print(f"\nTraining: {name}")
    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(A_train, y_train)
    pred = model.predict(A_test)

    macro_f1 = f1_score(
        y_test, pred, average="macro", zero_division=0
    )
    accuracy = accuracy_score(y_test, pred)

    summary.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro_F1": macro_f1,
    })
    reports.append(
        f"\n{'=' * 60}\n{name}\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"Macro F1: {macro_f1:.4f}\n\n"
        + classification_report(y_test, pred, zero_division=0)
    )
    print(f"Accuracy: {accuracy:.4f} | Macro F1: {macro_f1:.4f}")

results = pd.DataFrame(summary)
print("\nFINAL COMPARISON")
print(results.to_string(index=False))

results.to_csv(OUT / "tda_model_comparison.csv", index=False)
(OUT / "tda_model_comparison_report.txt").write_text(
    "\n".join(reports), encoding="utf-8"
)

print("\nSaved comparison CSV and detailed report in results/")
