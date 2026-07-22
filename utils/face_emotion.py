
import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("models/face_emotion_model.h5")
emotions = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
def predict_face_emotion(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    if len(faces) == 0:
        return "No Face Detected"
    x, y, w, h = faces[0]
    face = gray[y:y+h, x:x+w]
    face = cv2.resize(face, (48, 48)) / 255.0
    face = face.reshape(1, 48, 48, 1)
    pred = model.predict(face)
    return emotions[int(np.argmax(pred))]
