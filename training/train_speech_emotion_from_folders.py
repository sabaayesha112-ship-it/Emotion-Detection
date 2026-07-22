
import os, librosa, numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, MaxPooling1D, Flatten, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

def extract_features(fp):
    y, sr = librosa.load(fp, duration=3, offset=0.5)
    return np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)

emotion_map = {"01":0, "03":1, "04":2, "05":3}
X, y = [], []
base_dir = "data/speech/ravdess"
for actor in os.listdir(base_dir):
    ap = os.path.join(base_dir, actor)
    if not os.path.isdir(ap): continue
    for fn in os.listdir(ap):
        if fn.endswith(".wav"):
            code = fn.split("-")[2]
            if code in emotion_map:
                X.append(extract_features(os.path.join(ap, fn)))
                y.append(emotion_map[code])

X = np.array(X).reshape(-1,40,1)
y = to_categorical(y, num_classes=4)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y.argmax(axis=1))

model = Sequential([
    Conv1D(64,3,activation='relu',input_shape=(40,1)),
    MaxPooling1D(2), Dropout(0.3),
    Conv1D(128,3,activation='relu'),
    MaxPooling1D(2),
    Flatten(),
    Dense(64,activation='relu'),
    Dense(4,activation='softmax')
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(Xtr, ytr, epochs=10, validation_data=(Xte, yte))
model.save("models/speech_emotion_model.h5")
print("Saved models/speech_emotion_model.h5")
