
import librosa
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("models/speech_emotion_model.h5")
emotions = ["Neutral", "Happy", "Sad", "Angry"]

def extract_features(file_path):
    audio, sr = librosa.load(file_path, duration=3, offset=0.5)
    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40).T, axis=0)
    return mfcc

def predict_speech_emotion(file_path):
    features = extract_features(file_path).reshape(1, 40, 1)
    pred = model.predict(features)
    return emotions[int(np.argmax(pred))]
