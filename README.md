
# Emotion Detection using Face & Speech 

## Prerequisites
- Python 3.9+
- Webcam, Microphone

## Setup (Windows)
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

-- Not required
## Train Models
python training/train_face_emotion_from_folders.py
python training/train_speech_emotion_from_folders.py

## Run App
python app.py
Open http://127.0.0.1:5000
