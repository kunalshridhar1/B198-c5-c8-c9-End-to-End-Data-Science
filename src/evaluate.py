import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import hstack

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Create screenshots folder
os.makedirs("screenshots", exist_ok=True)

# ==========================
# Load Data
# ==========================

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

text_data = joblib.load(
    "features/text_features.pkl"
)

text_X = text_data["X"]

multimodal_X = hstack([
    audio_X.values,
    text_X
])

# Consistent split for all models
X_audio_train, X_audio_test, y_train, y_test = train_test_split(
    audio_X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

_, X_text_test, _, _ = train_test_split(
    text_X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

_, X_multi_test, _, _ = train_test_split(
    multimodal_X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================
# Load Models
# ==========================

audio_model = joblib.load(
    "models/audio_model.pkl"
)

text_model = joblib.load(
    "models/text_model.pkl"
)

multimodal_model = joblib.load(
    "models/multimodal_model.pkl"
)

# ==========================
# Predictions
# ==========================

audio_pred = audio_model.predict(
    X_audio_test
)

text_pred = text_model.predict(
    X_text_test
)

multi_pred = multimodal_model.predict(
    X_multi_test
)

# ==========================
# Accuracy Table
# ==========================

results = pd.DataFrame({
    "Model": [
        "Audio",
        "Text",
        "Multimodal"
    ],
    "Accuracy": [
        accuracy_score(y_test, audio_pred),
        accuracy_score(y_test, text_pred),
        accuracy_score(y_test, multi_pred)
    ]
})

print("\n===== MODEL COMPARISON =====")
print(results)

# ==========================
# Confusion Matrices
# ==========================

models = {
    "audio": audio_pred,
    "text": text_pred,
    "multimodal": multi_pred
}

for name, pred in models.items():

    cm = confusion_matrix(
        y_test,
        pred
    )

    plt.figure(figsize=(5,4))

    plt.imshow(cm)

    plt.title(
        f"{name.capitalize()} Confusion Matrix"
    )

    plt.colorbar()

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.savefig(
        f"screenshots/{name}_confusion_matrix.png"
    )

    plt.close()

    print(f"\n{name.upper()} MODEL")
    print(classification_report(
        y_test,
        pred
    ))

print("\nEvaluation Complete")