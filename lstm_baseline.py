
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

DATA_PATH = "cleaned data/cic_ids2017_conflict_free.csv"
SEED = 42
EPOCHS = 8
BATCH_SIZE = 2048

np.random.seed(SEED)
tf.random.set_seed(SEED)

print("Loading dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)

y = LabelEncoder().fit_transform(df["Label"])
groups = df["feature_hash"].astype(str).to_numpy()

drop_cols = ["Label", "source_file", "feature_hash"]
X = df.drop(columns=[c for c in drop_cols if c in df.columns])

# Keep the same 65 predictors as the Random Forest baseline.
constant_cols = X.columns[X.nunique(dropna=False) <= 1].tolist()
X = X.drop(columns=constant_cols)

duplicate_cols = [
    c for c in X.columns
    if any(X[c].equals(X[prev]) for prev in X.columns[:X.columns.get_loc(c)])
]
X = X.drop(columns=duplicate_cols)

X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median()).astype(np.float32)

print("Features:", X.shape[1])
print("Rows:", len(X))
print("Classes:", len(np.unique(y)))

# Split by feature hash so identical flows cannot cross train/test.
splitter = GroupShuffleSplit(n_splits=1, test_size=0.20,
                             random_state=SEED)
train_idx, test_idx = next(splitter.split(X, y, groups))

X_train = X.iloc[train_idx].to_numpy()
X_test = X.iloc[test_idx].to_numpy()
y_train, y_test = y[train_idx], y[test_idx]

# Fit scaling only on training data to avoid test-set leakage.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)

# Each flow is represented as a one-step sequence of its features.
X_train = X_train[..., np.newaxis]
X_test = X_test[..., np.newaxis]

classes = np.unique(y_train)
weights = compute_class_weight(
    class_weight="balanced", classes=classes, y=y_train
)
class_weights = dict(zip(classes, weights))

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1], 1)),
    tf.keras.layers.LSTM(32),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(len(np.unique(y)), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("Training LSTM...")
model.fit(
    X_train, y_train,
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2,
            restore_best_weights=True
        )
    ],
    verbose=1
)

print("Evaluating...")
pred = np.argmax(model.predict(X_test, batch_size=BATCH_SIZE), axis=1)

print("\nClassification report:")
print(classification_report(
    y_test, pred,
    labels=np.arange(len(np.unique(y))),
    target_names=LabelEncoder().fit(df["Label"]).classes_,
    digits=4, zero_division=0
))

print("Confusion matrix:")
print(confusion_matrix(y_test, pred))

model.save("lstm_baseline.keras")
np.save("lstm_label_classes.npy",
        LabelEncoder().fit(df["Label"]).classes_)

print("Saved model: lstm_baseline.keras")
