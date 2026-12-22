
import numpy as np
import json
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "member_a_data" / "handoff"

# Load arrays
X_train = np.load(DATA_PATH / "X_train.npy")
X_val = np.load(DATA_PATH / "X_val.npy")
X_test = np.load(DATA_PATH / "X_test.npy")

y_train = np.load(DATA_PATH / "y_train.npy")
y_val = np.load(DATA_PATH / "y_val.npy")
y_test = np.load(DATA_PATH / "y_test.npy")

# Load manifest
with open(DATA_PATH / "manifest.json", "r") as file:
    manifest = json.load(file)

# Display information
print("TRAINING DATA")
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

print("\nVALIDATION DATA")
print("X_val shape:", X_val.shape)
print("y_val shape:", y_val.shape)

print("\nTEST DATA")
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

print("\nFEATURE COUNT:", manifest["feature_count"])
print("LABEL MAPPING:", manifest["label_mapping"])

print("\nUNIQUE TRAIN LABELS:", np.unique(y_train))

print("\nCHECKS")
print("Feature count correct:",
      X_train.shape[1] == manifest["feature_count"])

print("No NaN:",
      np.isfinite(X_train).all())

print("Labels correct:",
      set(np.unique(y_train)).issubset({0, 1}))

print("\nSCALING CHECK")

print("Training feature means:")
print(np.round(X_train.mean(axis=0), 3))

print("\nTraining feature std:")
print(np.round(X_train.std(axis=0), 3))