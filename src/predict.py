import whisper
import joblib
import re

# Load Whisper model
whisper_model = whisper.load_model("base")

# Load trained classifier
classifier = joblib.load(
    "models/text_model.pkl"
)

# Load TF-IDF vectorizer
vectorizer = joblib.load(
    "models/tfidf_vectorizer.pkl"
)

# Get audio file path
audio_file = input(
    "Enter audio file path: "
)

print("\nTranscribing audio...")

# Transcribe audio
result = whisper_model.transcribe(audio_file)

transcript = result["text"]

# ==========================
# Clean Transcript
# ==========================

transcript = re.sub(
    r"http\S+",
    "",
    transcript
)

transcript = re.sub(
    r"@\w+",
    "",
    transcript
)

transcript = re.sub(
    r"\s+",
    " ",
    transcript
).strip()

# ==========================
# Display Transcript
# ==========================

print("\nTranscript:")
print(transcript)

# ==========================
# TF-IDF Transformation
# ==========================

X = vectorizer.transform(
    [transcript]
)

# ==========================
# Prediction
# ==========================

prediction = classifier.predict(
    X
)[0]

print("\nPrediction:")

if prediction == 0:
    print("FAKE NEWS")
else:
    print("REAL NEWS")