#### 🎙️ Multimodal Fake News Detection from Audio News Clips Using Machine Learning

## 📌 Project Overview

The rapid spread of misinformation through digital media has become a significant societal challenge. While most fake news detection systems focus on textual content, news is increasingly consumed through audio platforms such as podcasts, voice assistants, and online broadcasts.

This project presents a multimodal fake news detection system that classifies audio news clips as Fake or Real by leveraging both acoustic characteristics and linguistic content. The proposed framework integrates speech-to-text transcription, audio signal processing, machine learning, and multimodal feature fusion to improve fake news detection performance.

## 🎯 Objectives

The primary objectives of this project are:

Develop an automated fake news detection system for audio news clips.
Extract meaningful acoustic features from audio recordings.
Convert speech into text using OpenAI Whisper.
Analyze linguistic patterns using TF-IDF vectorization.
Compare Audio-Based, Text-Based, and Multimodal approaches.
Evaluate the effectiveness of multimodal learning for misinformation detection.

## 🧠 System Architecture

Audio News Clip (.wav)
          │
          ▼
   Whisper Transcription
          │
          ▼
      Transcript
          │
 ┌────────┴────────┐
 │                 │
 ▼                 ▼
Audio Features   TF-IDF Features
(MFCC, RMS,      (Linguistic
ZCR, Spectral)    Features)
 │                 │
 └────────┬────────┘
          ▼
 Multimodal Feature Fusion
          ▼
 Machine Learning Models
          ▼
     Fake / Real

## 📂 Dataset

The project is based on the Fake-or-Real News Dataset.

Dataset Preparation
Selected fake and real news articles.
Converted articles into speech audio files.
Stored audio files in WAV format.
Generated speech transcripts using Whisper.

## Dataset Statistics

Category	                Count
Fake News Audio Clips	    50
Real News Audio Clips	    50
Total Samples	            100
Audio Format	            WAV
Maximum Duration	        ~2 Minutes

## 🔧 Technologies Used
Technology	            Purpose
Python	                Development
OpenAI Whisper	        Speech-to-Text
Librosa	                Audio Processing
Scikit-Learn	        Machine Learning
Pandas	                Data Processing
NumPy	                Numerical Computing
Matplotlib	            Visualization
Joblib	                Model Serialization

## ⚙️ Feature Engineering

Acoustic Features

The following audio features were extracted:

MFCC (13 coefficients)
Zero Crossing Rate
RMS Energy
Spectral Centroid
Spectral Bandwidth

Linguistic Features

Transcripts were transformed into numerical vectors using:

TF-IDF Vectorization

## 🤖 Machine Learning Models
Audio Model

Algorithm: Random Forest

Input:

MFCC Features
Spectral Features
Energy Features

Text Model

Algorithm: Linear Support Vector Machine (SVM)

Input:

TF-IDF Transcript Features

Multimodal Model

Algorithm: Random Forest

Input:

Audio Features
Text Features

## 📊 Experimental Results

Three independent classification approaches were evaluated:

Model	                Input Type
Audio Model	            Acoustic Features
Text Model	            Transcript Features
Multimodal Model	    Combined Features

Evaluation metrics:

Accuracy
Precision
Recall
F1 Score
Confusion Matrix

Note: The dataset contains 20 audio samples. Results should be interpreted as preliminary findings due to the limited dataset size.

## 🚀 Installation

# Clone Repository
git clone https://github.com/kunalshridhar1/B198-c5-c8-c9-End-to-End-Software-Engineering-Project.git
cd audio-fake-news-detector

# Create Virtual Environment
python -m venv .venv

# Activate Environment3
.venv\Scripts\activate

# Install Dependencies
pip install -r requirements.txt

## ▶️ Usage

# Run Complete Application
python main.py

# Generate Transcripts
python src/transcribe.py

# Train Audio Model
python src/train_audio.py

# Train Text Model
python src/train_text.py

# Train Multimodal Model
python src/train_multimodal.py

# Evaluate Models
python src/evaluate.py

# Predict New Audio
python src/predict.py

## 📁 Repository Structure

audio-fake-news-detector/
│
├── dataset/
├── transcripts/
├── features/
├── models/
├── screenshots/
├── src/
├── main.py
├── requirements.txt
├── LICENSE
└── README.md

## 🔮 Future Enhancements

Increase dataset size
Real-time fake news detection
Deep learning-based classification
Transformer-based multimodal architectures
Speaker credibility analysis
Deployment as a web application

## 📄 License

This project is licensed under the MIT License.

## 👨‍💻 Author

Kunal Shridhar
📧 shridharkunal2005@gmail.com
🔗 GitHub: https://github.com/kunalshridhar1
