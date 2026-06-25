import os
import librosa
import numpy as np
import pandas as pd

DATASET_DIR = "dataset"
OUTPUT_FILE = "features/audio_features.csv"

os.makedirs("features", exist_ok=True)

data = []

for label in ["fake", "real"]:

    folder_path = os.path.join(DATASET_DIR, label)

    for filename in os.listdir(folder_path):

        if filename.endswith(".wav"):

            file_path = os.path.join(folder_path, filename)

            try:
                y, sr = librosa.load(file_path, sr=None)

                mfccs = librosa.feature.mfcc(
                    y=y,
                    sr=sr,
                    n_mfcc=13
                )

                mfcc_means = np.mean(mfccs, axis=1)

                zcr = np.mean(
                    librosa.feature.zero_crossing_rate(y)
                )

                rms = np.mean(
                    librosa.feature.rms(y=y)
                )

                spectral_centroid = np.mean(
                    librosa.feature.spectral_centroid(
                        y=y,
                        sr=sr
                    )
                )

                spectral_bandwidth = np.mean(
                    librosa.feature.spectral_bandwidth(
                        y=y,
                        sr=sr
                    )
                )

                row = {
                    "filename": filename,
                    "label": label,
                    "zcr": zcr,
                    "rms": rms,
                    "spectral_centroid": spectral_centroid,
                    "spectral_bandwidth": spectral_bandwidth
                }

                for i, value in enumerate(mfcc_means):
                    row[f"mfcc_{i+1}"] = value

                data.append(row)

                print(f"Processed: {filename}")

            except Exception as e:
                print(f"Error: {filename} -> {e}")

df = pd.DataFrame(data)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(f"\nSaved features to {OUTPUT_FILE}")
print(df.head())