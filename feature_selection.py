import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

# --------------------------------------------------
# 1. Load the validated, normalized dataset
# --------------------------------------------------

DATA_PATH = "cleaned data/cic_ids2017_conflict_free.csv"

print("\nLoading normalized CIC-IDS2017 dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)

print("Dataset shape:", df.shape)
print("Number of rows:", len(df))
print("Number of labels:", df["Label"].nunique())

# --------------------------------------------------
# 2. Keep metadata separate from model features
# --------------------------------------------------

y = df["Label"]

# feature_hash is used for grouping, not as a predictor.
# source_file is metadata, not a predictor.
groups = df["feature_hash"]

X = df.drop(
    columns=["Label", "source_file", "feature_hash"],
    errors="ignore"
)

# Remove constant predictor columns only.
constant_features = [
    column for column in X.columns
    if X[column].nunique() <= 1
]

print("\nConstant predictor features:", constant_features)

X = X.drop(columns=constant_features)

# Remove verified duplicate columns, keeping the original columns.
duplicate_features = [
    "Bwd URG Flags",
    "SYN Flag Count",
    "CWE Flag Count",
    "Fwd Header Length.1",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets",
    "Subflow Bwd Packets",
]

X = X.drop(columns=duplicate_features, errors="ignore")

print("Duplicate columns removed:", duplicate_features)
print("Final predictor count:", X.shape[1])

# Remove a verified duplicate feature column
if (
    "Fwd Header Length" in X.columns
    and "Fwd Header Length.1" in X.columns
):
    X = X.drop(columns=["Fwd Header Length.1"])
    print("Removed duplicate feature: Fwd Header Length.1")

print("Number of model features:", X.shape[1])

# --------------------------------------------------
# 3. Encode class labels
# --------------------------------------------------

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\nLabel mapping:")
for number, label in enumerate(label_encoder.classes_):
    print(number, "=", label)

# --------------------------------------------------
# 4. Split by feature groups to reduce data leakage
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y_encoded, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y_encoded[train_idx]
y_test = y_encoded[test_idx]

print("\nTraining rows:", len(train_idx))
print("Testing rows:", len(test_idx))

train_classes = set(y_train)
test_classes = set(y_test)
all_classes = set(range(len(label_encoder.classes_)))

print("Classes in training:", len(train_classes))
print("Classes in testing:", len(test_classes))

missing_train = all_classes - train_classes
if missing_train:
    print("\nERROR: Some classes are absent from training:")
    for class_id in sorted(missing_train):
        print("-", label_encoder.classes_[class_id])
    raise SystemExit(
        "Training stopped. We need to review the group split first."
    )

# --------------------------------------------------
# 5. Train a preliminary Random Forest
# --------------------------------------------------

print("\nTraining Random Forest. This may take a while...")

rf = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced",
    max_samples=0.5
)

rf.fit(X_train, y_train)

print("Random Forest training completed.")

# --------------------------------------------------
# 6. Evaluate the model
# --------------------------------------------------

predictions = rf.predict(X_test)

print("\n========== CLASSIFICATION REPORT ==========")
print(
    classification_report(
        y_test,
        predictions,
        labels=list(range(len(label_encoder.classes_))),
        target_names=label_encoder.classes_,
        zero_division=0
    )
)

print("\n========== CONFUSION MATRIX ==========")
print(
    confusion_matrix(
        y_test,
        predictions,
        labels=list(range(len(label_encoder.classes_)))
    )
)

# --------------------------------------------------
# 7. Rank features
# --------------------------------------------------

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
}).sort_values(
    by="Importance",
    ascending=False
)

print("\n========== TOP 20 FEATURES ==========")
print(feature_importance.head(20).to_string(index=False))

feature_importance.to_csv(
    "feature_importance_deduplicated.csv",
    index=False
)

print("Feature ranking saved to feature_importance_deduplicated.csv")