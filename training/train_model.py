import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

print("=" * 70)
print("CIC-IDS2017 MODEL TRAINING")
print("=" * 70)

# --------------------------------------------------
# 1. Load processed dataset
# --------------------------------------------------

DATA_PATH = "results/cicids2017_processed.csv"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

print("\nLoading dataset...")

data = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully")
print("Rows:", len(data))
print("Columns:", len(data.columns))

# --------------------------------------------------
# 2. Clean column names
# --------------------------------------------------

data.columns = data.columns.str.strip()

# --------------------------------------------------
# 3. Find label column
# --------------------------------------------------

if "Label" not in data.columns:
    print("\nERROR: Label column not found.")
    print(data.columns.tolist())
    exit()

# Remove rows without labels
data = data.dropna(subset=["Label"])

# --------------------------------------------------
# 4. Separate features and target
# --------------------------------------------------

X = data.drop(columns=["Label"])
y = data["Label"]

print("\nClasses:")
print(y.value_counts())

# --------------------------------------------------
# 5. Replace infinite values
# --------------------------------------------------

print("\nCleaning infinite values...")

X = X.replace([np.inf, -np.inf], np.nan)

# Fill missing numeric values
X = X.fillna(0)

# --------------------------------------------------
# 6. Convert all features to numeric
# --------------------------------------------------

X = X.apply(pd.to_numeric, errors="coerce")
X = X.fillna(0)

# --------------------------------------------------
# 7. Train/test split
# --------------------------------------------------

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# --------------------------------------------------
# 8. Train Random Forest
# --------------------------------------------------

print("\nTraining Random Forest...")
print("Please wait...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced_subsample"
)

model.fit(X_train, y_train)

print("\nModel training completed!")

# --------------------------------------------------
# 9. Prediction
# --------------------------------------------------

print("\nTesting model...")

y_pred = model.predict(X_test)

# --------------------------------------------------
# 10. Evaluation
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

print("\n" + "=" * 70)
print("MODEL RESULTS")
print("=" * 70)

print(f"\nAccuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# --------------------------------------------------
# 11. Save model
# --------------------------------------------------

MODEL_PATH = "models/cicids2017_random_forest.pkl"

joblib.dump(model, MODEL_PATH)

# Save feature names
FEATURE_PATH = "models/feature_columns.pkl"

joblib.dump(
    list(X.columns),
    FEATURE_PATH
)

print("\n" + "=" * 70)
print("MODEL SAVED SUCCESSFULLY")
print("=" * 70)

print("\nModel:")
print(MODEL_PATH)

print("\nFeatures:")
print(FEATURE_PATH)

print("\nNext step:")
print("Connect the trained model to LIVE network traffic.")