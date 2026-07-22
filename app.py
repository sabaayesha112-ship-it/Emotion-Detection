
from flask import Flask, render_template, Response, jsonify
import cv2
from utils.face_emotion import predict_face_emotion
from utils.speech_emotion import predict_speech_emotion
import sounddevice as sd
from scipy.io.wavfile import write
import uuid
from werkzeug.utils import secure_filename
import os
from flask import Flask, render_template, Response, jsonify, request

app = Flask(__name__)
camera = cv2.VideoCapture(0)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

def gen_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/detect_face', methods=['POST'])
def detect_face():
    success, frame = camera.read()
    emotion = predict_face_emotion(frame)
    return jsonify({"face_emotion": emotion})

@app.route('/record_audio', methods=['POST'])
def record_audio():
    fs = 44100
    seconds = 3
    filename = f"temp_{uuid.uuid4()}.wav"
    recording = sd.rec(int(seconds * fs), samplerate=fs, channels=1)
    sd.wait()
    write(filename, fs, recording)
    emotion = predict_speech_emotion(filename)
    return jsonify({"speech_emotion": emotion})

@app.route('/upload_image', methods=['POST'])
def upload_image():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files['image']
    filename = secure_filename(file.filename)
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    frame = cv2.imread(path)
    emotion = predict_face_emotion(frame)
    return jsonify({"face_emotion": emotion})

# ADD this route
@app.route('/upload_audio', methods=['POST'])
def upload_audio():
    if 'audio' not in request.files:
        return jsonify({"error": "No audio uploaded"}), 400

    file = request.files['audio']
    filename = secure_filename(file.filename)
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    emotion = predict_speech_emotion(path)
    return jsonify({"speech_emotion": emotion})

if __name__ == '__main__':
    app.run(debug=True)
