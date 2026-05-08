import os, cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc

# MUST match your training settings
IMG_SIZE = 160
SEQ_LEN = 16

MODEL_PATH = "deepfake_model.keras"
DATA_SPLIT = "dataset/test"   # change to "dataset/val" if you want

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")

def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return None

    idxs = np.linspace(0, total - 1, SEQ_LEN).astype(int)
    frames = []
    i = 0
    grabbed = 0

    while cap.isOpened() and grabbed < SEQ_LEN:
        ret, frame = cap.read()
        if not ret:
            break
        if i in idxs:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
            rgb = rgb.astype(np.float32) / 255.0
            frames.append(rgb)
            grabbed += 1
        i += 1

    cap.release()
    if len(frames) != SEQ_LEN:
        return None
    return np.stack(frames, axis=0)

def load_split(split_dir):
    X, y = [], []
    for label_name, label in [("real", 0), ("fake", 1)]:
        folder = os.path.join(split_dir, label_name)
        files = [f for f in os.listdir(folder) if f.lower().endswith(VIDEO_EXTS)]
        for fname in files:
            path = os.path.join(folder, fname)
            frames = extract_frames(path)
            if frames is None:
                continue
            X.append(frames)
            y.append(label)
    return np.array(X), np.array(y)

def save_confusion_matrix(y_true, y_prob, out_path="confusion_matrix.png", threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["REAL", "FAKE"])
    disp.plot()
    plt.title("Confusion Matrix")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

def save_roc_curve(y_true, y_prob, out_path="roc_curve.png"):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC (AUC={roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

def main():
    print("Loading model:", MODEL_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)

    print("Loading split:", DATA_SPLIT)
    X, y = load_split(DATA_SPLIT)
    print("Loaded:", X.shape, y.shape)

    print("Predicting...")
    y_prob = model.predict(X, verbose=0).reshape(-1)

    # Confusion matrix + ROC
    save_confusion_matrix(y, y_prob, "confusion_matrix.png", threshold=0.5)
    save_roc_curve(y, y_prob, "roc_curve.png")

    print("✅ Saved: confusion_matrix.png, roc_curve.png")

    print("\nNOTE:")
    print("- Accuracy/Loss curves come from training history.")
    print("- If you want Accuracy/Loss images too, run the training once with history saving (I give that below).")

if __name__ == "__main__":
    main()