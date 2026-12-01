
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from ripser import ripser

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout, Concatenate
)
from tensorflow.keras.callbacks import EarlyStopping


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SEED = 42
PER_CLASS = 100
K_NEIGHBORS = 40
EPOCHS = 8
BATCH_SIZE = 64

DATA_PATH = "cleaned data/cic_ids2017_conflict_free.csv"
OUT = Path("results/tda_lstm_hybrid")
OUT.mkdir(parents=True, exist_ok=True)

np.random.seed(SEED)
tf.random.set_seed(SEED)


# --------------------------------------------------
# 1. LOAD AND BALANCE DATA
# --------------------------------------------------

print("\nLoading CIC-IDS2017 dataset...")

df = pd.read_csv(DATA_PATH, low_memory=False)

df["Label"] = df["Label"].astype(str).str.strip()

parts = []

for label, group in df.groupby("Label"):
    parts.append(
        group.sample(
            n=min(PER_CLASS, len(group)),
            random_state=SEED
        )
    )

df = pd.concat(parts, ignore_index=True)

print("Sample shape:", df.shape)
print("\nClass distribution:")
print(df["Label"].value_counts())


# --------------------------------------------------
# 2. PREPARE FEATURES AND LABELS
# --------------------------------------------------

excluded = ["Label", "source_file", "feature_hash"]

feature_columns = [
    c for c in df.columns if c not in excluded
]

X = (
    df[feature_columns]
    .select_dtypes(include=[np.number])
    .replace([np.inf, -np.inf], np.nan)
)

feature_columns = X.columns.tolist()

encoder = LabelEncoder()
y = encoder.fit_transform(df["Label"])

groups = df["feature_hash"].astype(str).to_numpy()


# --------------------------------------------------
# 3. GROUP TRAIN-TEST SPLIT
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=SEED
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y[train_idx]
y_test = y[test_idx]

print("\nTrain rows:", len(train_idx))
print("Test rows:", len(test_idx))

assert not (
    set(groups[train_idx]) & set(groups[test_idx])
), "Feature hash leakage detected!"


# --------------------------------------------------
# 4. IMPUTE AND SCALE
# --------------------------------------------------

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# LSTM input: one flow represented as
# a sequence of individual feature values.
X_train_lstm = X_train[..., np.newaxis]
X_test_lstm = X_test[..., np.newaxis]


# --------------------------------------------------
# 5. PCA FOR TDA NEIGHBOURHOODS
# --------------------------------------------------

pca = PCA(n_components=5, random_state=SEED)

train_pca = pca.fit_transform(X_train)
test_pca = pca.transform(X_test)

k = min(K_NEIGHBORS, len(train_pca) - 1)

nn = NearestNeighbors(
    n_neighbors=k + 1,
    metric="euclidean"
)

nn.fit(train_pca)

train_neighbors = nn.kneighbors(
    train_pca,
    return_distance=False
)

test_neighbors = nn.kneighbors(
    test_pca,
    n_neighbors=k,
    return_distance=False
)


# --------------------------------------------------
# 6. EXTRACT TDA FEATURES
# --------------------------------------------------

def persistence_features(cloud):

    diagrams = ripser(
        cloud,
        maxdim=1
    )["dgms"]

    features = []

    for dim in range(2):

        diagram = diagrams[dim]

        if len(diagram) == 0:
            lifetimes = np.array([])
        else:
            lifetimes = (
                diagram[:, 1] - diagram[:, 0]
            )

            lifetimes = lifetimes[
                np.isfinite(lifetimes)
            ]

        if len(lifetimes) == 0:
            features.extend([0.0, 0.0, 0.0, 0.0])
        else:
            features.extend([
                float(len(lifetimes)),
                float(np.max(lifetimes)),
                float(np.mean(lifetimes)),
                float(np.sum(lifetimes))
            ])

    return features


def extract_tda_features(
    query_points,
    neighbor_indices,
    training_points,
    is_training=False
):

    results = []

    for i, indices in enumerate(neighbor_indices):

        if is_training:
            indices = indices[indices != i]

        indices = indices[:k]

        cloud = training_points[indices]

        results.append(
            persistence_features(cloud)
        )

        if (i + 1) % 100 == 0:
            print(
                f"TDA processed: {i + 1}/{len(neighbor_indices)}"
            )

    return np.asarray(results, dtype=np.float32)


print("\nExtracting training TDA features...")

tda_train = extract_tda_features(
    train_pca,
    train_neighbors,
    train_pca,
    is_training=True
)

print("\nExtracting test TDA features...")

tda_test = extract_tda_features(
    test_pca,
    test_neighbors,
    train_pca,
    is_training=False
)


# --------------------------------------------------
# 7. SCALE TDA FEATURES
# --------------------------------------------------

tda_scaler = StandardScaler()

tda_train = tda_scaler.fit_transform(tda_train)
tda_test = tda_scaler.transform(tda_test)


# --------------------------------------------------
# 8. BUILD TDA-LSTM FUSION MODEL
# --------------------------------------------------

flow_input = Input(
    shape=(X_train_lstm.shape[1], 1),
    name="flow_sequence"
)

lstm_branch = LSTM(
    32,
    name="lstm_branch"
)(flow_input)

lstm_branch = Dropout(0.3)(lstm_branch)


tda_input = Input(
    shape=(tda_train.shape[1],),
    name="tda_features"
)

tda_branch = Dense(
    16,
    activation="relu",
    name="tda_branch"
)(tda_input)

# Fuse both representations.
merged = Concatenate()([
    lstm_branch,
    tda_branch
])

merged = Dense(
    32,
    activation="relu"
)(merged)

merged = Dropout(0.3)(merged)

output = Dense(
    len(encoder.classes_),
    activation="softmax"
)(merged)

model = Model(
    inputs=[flow_input, tda_input],
    outputs=output
)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# --------------------------------------------------
# 9. TRAIN
# --------------------------------------------------

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(
    zip(classes, weights)
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

print("\nTraining TDA-LSTM hybrid model...")

history = model.fit(
    [X_train_lstm, tda_train],
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    class_weight=class_weights,
    callbacks=[early_stop],
    shuffle=True,
    verbose=1
)


# --------------------------------------------------
# 10. EVALUATE
# --------------------------------------------------

print("\nEvaluating hybrid model...")

probabilities = model.predict(
    [X_test_lstm, tda_test],
    verbose=1
)

predictions = np.argmax(
    probabilities,
    axis=1
)

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test, predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test, predictions,
    average="macro",
    zero_division=0
)

print("\n========== TDA-LSTM RESULTS ==========")
print("Accuracy:", accuracy)
print("Macro Precision:", precision)
print("Macro Recall:", recall)
print("Macro F1:", f1)

print("\nClassification Report:")

report = classification_report(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    zero_division=0
)

print(report)


# --------------------------------------------------
# 11. SAVE RESULTS AND ARTIFACTS
# --------------------------------------------------

model.save(OUT / "tda_lstm_hybrid.keras")

joblib.dump(imputer, OUT / "imputer.joblib")
joblib.dump(scaler, OUT / "scaler.joblib")
joblib.dump(tda_scaler, OUT / "tda_scaler.joblib")
joblib.dump(pca, OUT / "pca.joblib")
joblib.dump(encoder, OUT / "label_encoder.joblib")

np.save(
    OUT / "feature_columns.npy",
    np.array(feature_columns)
)

np.save(
    OUT / "label_classes.npy",
    encoder.classes_
)

pd.DataFrame(
    confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(len(encoder.classes_))
    ),
    index=encoder.classes_,
    columns=encoder.classes_
).to_csv(OUT / "confusion_matrix.csv")

(OUT / "classification_report.txt").write_text(
    report,
    encoding="utf-8"
)

metrics = {
    "accuracy": float(accuracy),
    "macro_precision": float(precision),
    "macro_recall": float(recall),
    "macro_f1": float(f1),
    "train_rows": int(len(train_idx)),
    "test_rows": int(len(test_idx)),
    "feature_count": int(len(feature_columns)),
    "tda_dimensions": 8,
    "neighbors": int(k),
    "classes": encoder.classes_.tolist()
}

with open(OUT / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nAll artifacts saved to:", OUT)
print("\nTDA-LSTM HYBRID TRAINING COMPLETED!")
