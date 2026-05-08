import streamlit as st
import cv2, tempfile
import numpy as np
import tensorflow as tf

# -----------------------------
# CONFIG
# -----------------------------
IMG_SIZE = 160
SEQ_LEN = 16
MODEL_PATH = "deepfake_model.keras"

st.set_page_config(
    page_title="Deepfake Detection Dashboard",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# PREMIUM DASHBOARD CSS
# -----------------------------
st.markdown("""
<style>
.stApp{
  background: radial-gradient(circle at 15% 0%, rgba(124,58,237,0.18), transparent 45%),
              radial-gradient(circle at 85% 0%, rgba(37,99,235,0.18), transparent 45%),
              linear-gradient(180deg, #0b1220 0%, #060913 100%);
  color:#e5e7eb;
}
.block-container{padding-top:1.1rem;padding-bottom:2rem;}
#MainMenu, footer, header {visibility:hidden;}

section[data-testid="stSidebar"]{
  background: linear-gradient(180deg, #0f172a 0%, #0b1220 100%);
  border-right: 1px solid rgba(255,255,255,0.08);
}

h1,h2,h3{color:#f9fafb;}
p, label, span, small {color:#cbd5e1 !important;}

hr{
  border:none;height:1px;
  background: rgba(255,255,255,0.10);
}

/* Upload drop zone */
div[data-testid="stFileUploaderDropzone"]{
  background: rgba(255,255,255,0.06) !important;
  border: 1px dashed rgba(255,255,255,0.18) !important;
  border-radius: 18px !important;
  padding: 18px !important;
}

/* Metric cards */
div[data-testid="stMetric"]{
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 18px;
  padding: 14px;
  box-shadow: 0 10px 30px rgba(0,0,0,0.25);
}

/* Tabs look */
.stTabs [data-baseweb="tab-list"]{
  gap: 8px;
}
.stTabs [data-baseweb="tab"]{
  background: rgba(255,255,255,0.04);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 14px;
  padding: 10px 14px;
}
.stTabs [aria-selected="true"]{
  background: rgba(124,58,237,0.18);
  border: 1px solid rgba(124,58,237,0.40);
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# MODEL
# -----------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

# -----------------------------
# FRAME EXTRACTION (YOUR SAME LOGIC)
# -----------------------------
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
                preview.append((grabbed, resized))  # show resized, consistent

            grabbed += 1
        i += 1

    cap.release()
    if len(frames) != SEQ_LEN:
        return None, None

    X = np.expand_dims(np.stack(frames, axis=0), axis=0)
    return X, preview

# -----------------------------
# SESSION STATE (store results across tabs)
# -----------------------------
if "video_bytes" not in st.session_state:
    st.session_state.video_bytes = None
if "result" not in st.session_state:
    st.session_state.result = None  # dict: pred, conf, prob_fake, threshold
if "preview" not in st.session_state:
    st.session_state.preview = None

# -----------------------------
# SIDEBAR
# -----------------------------
with st.sidebar:
    st.markdown("## ⚙️ Controls")
    st.caption(f"IMG_SIZE: {IMG_SIZE}×{IMG_SIZE}")
    st.caption(f"SEQ_LEN: {SEQ_LEN} frames")

    threshold = st.slider("Fake Threshold", 0.10, 0.90, 0.50, 0.01)
    show_raw = st.toggle("Show raw probability", value=True)
    auto_run = st.toggle("Auto-run after upload", value=True)

    st.markdown("---")
    st.markdown("## 📌 About")
    st.write("**Model:** MobileNetV2 + LSTM")
    st.write("**Dataset:** Celeb-DF v2")
    st.caption("Upload → sample frames → predict REAL/FAKE")

# -----------------------------
# HEADER
# -----------------------------
st.markdown("""
<div style="display:flex;align-items:center;gap:12px;margin-bottom:6px;">
  <div style="font-size:34px;">🎭</div>
  <div>
    <div style="font-size:30px;font-weight:900;
         background:linear-gradient(90deg,#7c3aed,#2563eb);
         -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
      Deepfake Detection Dashboard
    </div>
    <div style="color:#94a3b8;margin-top:-2px;">
      Tabs-based UI for upload, analysis, and project info.
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

tabs = st.tabs(["📤 Upload", "🧠 Analysis", "ℹ️ About"])

# ============================================================
# TAB 1: UPLOAD
# ============================================================
with tabs[0]:
    st.subheader("Upload Video")
    uploaded = st.file_uploader("Supported: mp4 / avi / mov / mkv", type=["mp4", "avi", "mov", "mkv"])

    colA, colB = st.columns([1.2, 0.8], gap="large")

    with colA:
        if uploaded:
            st.session_state.video_bytes = uploaded.getvalue()
            st.success("Video uploaded successfully ✅")
            st.video(st.session_state.video_bytes)
        else:
            st.info("Upload a video to begin.")

    with colB:
        st.subheader("Run Detection")
        run_btn = st.button("▶ Run Prediction", use_container_width=True, type="primary")

        if st.session_state.video_bytes is None:
            st.caption("Upload a video first.")
        else:
            st.caption("This will sample frames and run the model.")

        # Auto-run if enabled and no result yet
        should_run = (auto_run and uploaded is not None) or run_btn

        if st.session_state.video_bytes is not None and should_run:
            # Save to temp file for OpenCV
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(st.session_state.video_bytes)

            with st.spinner("Extracting frames..."):
                X, preview = extract_frames(tfile.name)

            if X is None:
                st.session_state.result = None
                st.session_state.preview = None
                st.error("Could not extract enough frames. Try a longer/clearer video.")
            else:
                with st.spinner("Running model..."):
                    model = load_model()
                    prob_fake = float(model.predict(X, verbose=0)[0][0])

                pred = "FAKE" if prob_fake >= threshold else "REAL"
                conf = prob_fake if pred == "FAKE" else (1 - prob_fake)

                st.session_state.result = {
                    "pred": pred,
                    "conf": conf,
                    "prob_fake": prob_fake,
                    "threshold": threshold
                }
                st.session_state.preview = preview
                st.success("Prediction complete ✅")
                st.caption("Go to **🧠 Analysis** tab for results.")

# ============================================================
# TAB 2: ANALYSIS
# ============================================================
with tabs[1]:
    st.subheader("Model Output & Explanation")

    if st.session_state.result is None:
        st.info("No prediction yet. Go to **📤 Upload** tab and run prediction.")
    else:
        r = st.session_state.result
        pred, conf, prob_fake = r["pred"], r["conf"], r["prob_fake"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Prediction", pred)
        m2.metric("Confidence", f"{conf*100:.2f}%")
        m3.metric("Threshold", f"{r['threshold']:.2f}")

        st.progress(int(conf * 100))

        if pred == "FAKE":
            st.warning("⚠️ The model thinks this video is **FAKE**.")
        else:
            st.success("✅ The model thinks this video is **REAL**.")

        if show_raw:
            st.caption(f"Raw fake probability: {prob_fake:.4f}")

        st.markdown("---")
        st.subheader("Sampled Frames (fed to model)")

        preview = st.session_state.preview or []
        if not preview:
            st.info("No preview frames available.")
        else:
            cols = st.columns(4)
            for c, (idx, frame) in zip(cols, preview):
                c.image(frame, caption=f"Frame #{idx}", use_container_width=True)

        st.markdown("---")
        st.subheader("How the decision is made")
        st.write(
            "- We sample **16 frames** uniformly from the uploaded video.\n"
            "- Frames are resized to **160×160** and normalized.\n"
            "- **MobileNetV2** extracts spatial features.\n"
            "- **LSTM** learns temporal inconsistencies across frames.\n"
            "- Final layer outputs **fake probability** (0–1)."
        )

# ============================================================
# TAB 3: ABOUT (with signature)
# ============================================================
with tabs[2]:
    st.subheader("Project Overview")
    st.write(
        "This Deepfake Detection System detects whether an input video is REAL or FAKE using a "
        "**MobileNetV2 + LSTM** architecture trained on **Celeb-DF v2** (Celeb-real & Celeb-synthesis)."
    )

    st.markdown("---")
    st.subheader("Tech Stack")
    st.write(
        "- **TensorFlow / Keras** for training & inference\n"
        "- **OpenCV** for video decoding & frame sampling\n"
        "- **Streamlit** for the dashboard UI\n"
        "- Model file: `deepfake_model.keras`"
    )

    st.markdown("---")
    st.subheader("Tips for Demo / Viva")
    st.write(
        "- Explain why LSTM is used: **temporal artifacts** across frames.\n"
        "- Show sampled frames to prove consistent input.\n"
        "- Mention threshold slider: controls strictness.\n"
        "- Discuss limitations: low-res videos, face not visible, compression."
    )

    # Signature
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align:right; padding-top:20px; color:#94a3b8;">
            <div style="font-size:14px;">Developed by</div>
            <div style="font-size:20px; font-weight:600; color:white;">
                Mritunjay Kumar
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )