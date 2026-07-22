function detectFace() {
  fetch('/detect_face', { method: 'POST' })
    .then(r => {
      if (!r.ok) throw new Error("Face detection request failed");
      return r.json();
    })
    .then(d => {
      document.getElementById("face").innerText = "Face (Live): " + d.face_emotion;
    })
    .catch(e => {
      console.error(e);
      document.getElementById("face").innerText = "Face (Live): Error occurred. Check console.";
    });
}

function recordVoice() {
  fetch('/record_audio', { method: 'POST' })
    .then(r => {
      if (!r.ok) throw new Error("Voice record request failed");
      return r.json();
    })
    .then(d => {
      document.getElementById("speech").innerText = "Speech (Live): " + d.speech_emotion;
    })
    .catch(e => {
      console.error(e);
      document.getElementById("speech").innerText = "Speech (Live): Error occurred. Check console.";
    });
}

function uploadImage() {
  const input = document.getElementById("imageInput");
  if (!input.files || input.files.length === 0) {
    document.getElementById("face").innerText = "Face (Image): Please select an image file first.";
    return;
  }

  const f = input.files[0];
  const fd = new FormData();
  fd.append("image", f);

  fetch('/upload_image', { method: 'POST', body: fd })
    .then(r => {
      if (!r.ok) return r.json().then(e => { throw new Error(e.error || "Upload image failed"); });
      return r.json();
    })
    .then(d => {
      document.getElementById("face").innerText = "Face (Image): " + d.face_emotion;
    })
    .catch(e => {
      console.error(e);
      document.getElementById("face").innerText = "Face (Image): Error - " + e.message;
    });
}

function uploadAudio() {
  const input = document.getElementById("audioInput");
  if (!input.files || input.files.length === 0) {
    document.getElementById("speech").innerText = "Speech (Audio): Please select a .wav file first.";
    return;
  }

  const f = input.files[0];
  const fd = new FormData();
  fd.append("audio", f);

  fetch('/upload_audio', { method: 'POST', body: fd })
    .then(r => {
      if (!r.ok) return r.json().then(e => { throw new Error(e.error || "Upload audio failed"); });
      return r.json();
    })
    .then(d => {
      document.getElementById("speech").innerText = "Speech (Audio): " + d.speech_emotion;
    })
    .catch(e => {
      console.error(e);
      document.getElementById("speech").innerText = "Speech (Audio): Error - " + e.message;
    });
}