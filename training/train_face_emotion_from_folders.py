
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout

import os

# make directory paths absolute relative to this script location
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
train_dir = os.path.join(base_dir, "data", "face", "train")
test_dir = os.path.join(base_dir, "data", "face", "test")

# sanity checks
if not os.path.isdir(train_dir):
    raise FileNotFoundError(f"train directory not found: {train_dir}")
if not os.path.isdir(test_dir):
    raise FileNotFoundError(f"test directory not found: {test_dir}")

print(f"Using train_dir={train_dir}")
print(f"Using test_dir={test_dir}")

gen = ImageDataGenerator(rescale=1./255)
# prefer using a single directory with validation split if test folder is empty
train_data = gen.flow_from_directory(train_dir, target_size=(48,48), color_mode="grayscale", class_mode="categorical")

# create test generator only if there are files in the directory
test_samples = 0
if os.path.isdir(test_dir):
    # look for any subdirectory containing images
    for root, dirs, files in os.walk(test_dir):
        if any(f.lower().endswith(('.png','.jpg','.jpeg')) for f in files):
            test_samples = len(files)
            break

if test_samples > 0:
    test_data = gen.flow_from_directory(test_dir, target_size=(48,48), color_mode="grayscale", class_mode="categorical")
else:
    test_data = None

print("TRAIN SAMPLES:", train_data.samples)
print("TRAIN CLASSES:", train_data.class_indices)
if test_data is not None:
    print("TEST SAMPLES:", test_data.samples)
    print("TEST CLASSES:", test_data.class_indices)
else:
    print("TEST SAMPLES: 0 (no data found, will use validation_split instead)")

model = Sequential([
    Conv2D(32,(3,3),activation='relu',input_shape=(48,48,1)),
    MaxPooling2D(2,2),
    Conv2D(64,(3,3),activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128,activation='relu'),
    Dropout(0.5),
    Dense(train_data.num_classes,activation='softmax')
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

if test_data is not None:
    history = model.fit(train_data, epochs=5, validation_data=test_data)
else:
    # fallback: split off 10% of the training data for validation
    print("No test data found – training with 10% validation split from train_data")
    # re-create generator with validation_split
    gen = ImageDataGenerator(rescale=1./255, validation_split=0.1)
    train_data = gen.flow_from_directory(train_dir, target_size=(48,48), color_mode="grayscale", class_mode="categorical", subset="training")
    val_data   = gen.flow_from_directory(train_dir, target_size=(48,48), color_mode="grayscale", class_mode="categorical", subset="validation")
    print("REVISED TRAIN SAMPLES:", train_data.samples)
    print("VALIDATION SAMPLES:", val_data.samples)
    history = model.fit(train_data, epochs=5, validation_data=val_data)

model.save("models/face_emotion_model.h5")
print("Saved models/face_emotion_model.h5")
