
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# =====================================
# 1. LOAD DATASET
# =====================================

DATA_PATH = "smartposture_dataset_100k.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset loaded:", df.shape)
print("Columns:", df.columns.tolist())

# =====================================
# 2. SELECT FOUR SEAT SENSORS
# =====================================

sensor_columns = [
    "sensor_seat_left",
    "sensor_seat_right",
    "sensor_seat_front",
    "sensor_seat_rear"
]

required_columns = sensor_columns + [
    "posture_label",
    "person_id"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df[required_columns].copy()

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna()

# =====================================
# 3. CALCULATE RATIO FEATURES
# =====================================

total = df[sensor_columns].sum(axis=1)

ratio_columns = [
    "R1",
    "R2",
    "R3",
    "R4"
]

ratios = df[sensor_columns].div(
    total.replace(0, np.nan),
    axis=0
).fillna(0)

ratios.columns = ratio_columns

X = ratios
y = df["posture_label"].astype(int)
groups = df["person_id"]

# =====================================
# 4. TRAIN / TEST SPLIT BY PERSON
# =====================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Training subjects:",
      sorted(groups.iloc[train_idx].unique()))

print("Testing subjects:",
      sorted(groups.iloc[test_idx].unique()))

# =====================================
# 5. TRAIN RANDOM FOREST
# =====================================

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=5,
    random_state=42,
    class_weight="balanced_subsample",
    n_jobs=-1
)

model.fit(X_train, y_train)

# =====================================
# 6. EVALUATION
# =====================================

predictions = model.predict(X_test)

print("\nAccuracy:",
      accuracy_score(y_test, predictions))

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2],
        target_names=[
            "Good Posture",
            "Slouching",
            "Empty Chair"
        ],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1, 2]
))

# =====================================
# 7. SAVE MODEL
# =====================================

joblib.dump(
    {
        "model": model,
        "features": ratio_columns,
        "sensor_columns": sensor_columns
    },
    "deskalign_fsr_model.pkl"
)

print("\nModel saved successfully!")
