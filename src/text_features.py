import os
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

TRANSCRIPTS_DIR = "transcripts"

os.makedirs("features", exist_ok=True)
os.makedirs("models", exist_ok=True)

texts = []
labels = []
filenames = []

for file in os.listdir(TRANSCRIPTS_DIR):

    if file.endswith(".txt"):

        file_path = os.path.join(
            TRANSCRIPTS_DIR,
            file
        )

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as f:

            text = f.read()

        texts.append(text)
        filenames.append(file)

        if file.startswith("fake"):
            labels.append(0)
        else:
            labels.append(1)

print(f"Loaded {len(texts)} transcripts")

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X = vectorizer.fit_transform(texts)

joblib.dump(
    vectorizer,
    "models/tfidf_vectorizer.pkl"
)

joblib.dump(
    {
        "X": X,
        "y": labels,
        "filenames": filenames
    },
    "features/text_features.pkl"
)

print("TF-IDF features saved successfully")
print(f"Feature matrix shape: {X.shape}")