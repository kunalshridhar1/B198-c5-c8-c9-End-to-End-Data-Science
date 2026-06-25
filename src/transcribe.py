import os
import whisper

# Load Whisper model
print("Loading Whisper model...")
model = whisper.load_model("base")

# Paths
DATASET_DIR = "dataset"
TRANSCRIPT_DIR = "transcripts"

# Create transcripts folder if it doesn't exist
os.makedirs(TRANSCRIPT_DIR, exist_ok=True)

# Process fake and real folders
for label in ["fake", "real"]:

    folder_path = os.path.join(DATASET_DIR, label)

    if not os.path.exists(folder_path):
        print(f"Folder not found: {folder_path}")
        continue

    for filename in os.listdir(folder_path):

        if filename.endswith(".wav"):

            audio_path = os.path.join(folder_path, filename)

            print(f"Transcribing: {filename}")

            try:
                result = model.transcribe(audio_path)

                transcript = result["text"]

                transcript_file = filename.replace(".wav", ".txt")

                transcript_path = os.path.join(
                    TRANSCRIPT_DIR,
                    transcript_file
                )

                with open(
                    transcript_path,
                    "w",
                    encoding="utf-8"
                ) as f:
                    f.write(transcript)

                print(f"Saved: {transcript_file}")

            except Exception as e:
                print(f"Error processing {filename}: {e}")

print("Transcription completed!")