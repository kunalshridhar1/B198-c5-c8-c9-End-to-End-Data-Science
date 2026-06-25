import os
import joblib
import pandas as pd

from scipy.sparse import hstack

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load audio features
audio_df = pd.read_csv(
    "features/audio_features.csv"
)

audio_df["label"] = audio_df["label"].map({
    "fake": 0,
    "real": 1
})

audio_X = audio_df.drop(
    columns=["filename", "label"]
)

y = audio_df["label"]

# Load text features
text_data = joblib.load(
    "features/text_features.pkl"
)

text_X = text_data["X"]

# Combine audio + text
X = hstack([
    audio_X.values,
    text_X
])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n===== MULTIMODAL MODEL RESULTS =====")
print(f"Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    y_pred
))

# Save model
os.makedirs(
    "models",
    exist_ok=True
)

joblib.dump(
    model,
    "models/multimodal_model.pkl"
)

print(
    "\nModel saved: models/multimodal_model.pkl"
)