import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

print("\nLoading combined dataset...")

df = pd.read_csv(
    "cleaned data/combined_cleaned_dataset.csv"
)

print("Dataset shape:", df.shape)

# --------------------------------------------------
# 2. Remove constant features
# --------------------------------------------------

print("\nFinding constant features...")

constant_features = [
    column
    for column in df.columns
    if df[column].nunique() <= 1
]

print("Constant features:")
for feature in constant_features:
    print(feature)

df = df.drop(columns=constant_features)

print("\nShape after removing constant features:")
print(df.shape)

# --------------------------------------------------
# 3. Separate features and labels
# --------------------------------------------------

X = df.drop(columns=["Label"])
y = df["Label"]

print("\nNumber of features:", X.shape[1])
print("Number of samples:", X.shape[0])

# --------------------------------------------------
# 4. Encode labels
# --------------------------------------------------

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)

print("\nLabel mapping:")

for number, label in enumerate(label_encoder.classes_):
    print(number, "=", label)

# --------------------------------------------------
# 5. Train/test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# --------------------------------------------------
# 6. Preliminary Random Forest
# --------------------------------------------------

print("\nTraining preliminary Random Forest...")

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

rf.fit(X_train, y_train)

print("Random Forest training completed.")

# --------------------------------------------------
# 7. Get feature importance
# --------------------------------------------------

importance = rf.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

# Sort from most important to least important

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

# --------------------------------------------------
# 8. Display feature ranking
# --------------------------------------------------

print("\n========== FEATURE IMPORTANCE ==========")

print(
    feature_importance.to_string(index=False)
)

# --------------------------------------------------
# 9. Save feature ranking
# --------------------------------------------------

feature_importance.to_csv(
    "feature_importance.csv",
    index=False
)

print("\nFeature importance saved to:")
print("feature_importance.csv")