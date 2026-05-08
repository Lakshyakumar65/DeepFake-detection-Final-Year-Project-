import streamlit as st
import cv2, tempfile
import numpy as np
import tensorflow as tf

IMG_SIZE = 160
SEQ_LEN = 16

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("deepfake_model.keras")

def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return None, None

    idxs = np.linspace(0, total - 1, SEQ_LEN).astype(int)
    frames = []
    preview = []
    i = 0
    grabbed = 0

    while cap.isOpened() and grabbed < SEQ_LEN:
        ret, frame = cap.read()
        if not ret:
            break
        if i in idxs:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
            frames.append(resized.astype(np.float32) / 255.0)

            if grabbed in [0, 5, 10, 15]:
                preview.append((grabbed, rgb))

            grabbed += 1
        i += 1

    cap.release()
    if len(frames) != SEQ_LEN:
        return None, None

    X = np.expand_dims(np.stack(frames, axis=0), axis=0)
    return X, preview

st.set_page_config(page_title="Deepfake Detection", page_icon="🎭")
st.title("Deepfake Detection (MobileNetV2 + LSTM)")
st.write("Upload a video → frames are extracted → model predicts REAL/FAKE with confidence.")

uploaded = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"])

if uploaded:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded.read())

    st.info("Extracting frames...")
    X, preview = extract_frames(tfile.name)
    if X is None:
        st.error("Could not extract enough frames. Try a longer/clearer video.")
        st.stop()

    st.subheader("Preview frames")
    for idx, frame in preview:
        st.image(frame, caption=f"Frame {idx}")

    st.info("Running model...")
    model = load_model()
    prob_fake = float(model.predict(X, verbose=0)[0][0])

    pred = "FAKE" if prob_fake >= 0.5 else "REAL"
    conf = prob_fake if pred == "FAKE" else (1 - prob_fake)

    st.subheader("Result")
    st.write(f"Prediction: **{pred}**")
    st.write(f"Confidence: **{conf:.2f}**")
    st.caption(f"Raw fake probability: {prob_fake:.2f}")
