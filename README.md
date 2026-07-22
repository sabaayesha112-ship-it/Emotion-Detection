
# Emotion Detection using Face & Speech 
Detecting a person’s emotion using their face and their voice using Artificial Intelligence.
The system:
* Uses webcam to capture face
* Uses microphone to record voice
* Uses Deep Learning models
* Predicts emotion like:
  1 Happy
  2 Sad
  3 Angry
  4 Neutral
  5 Fear
  6 Surprise
  7 Disgust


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
