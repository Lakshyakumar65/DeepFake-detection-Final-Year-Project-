import os, cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tqdm import tqdm

IMG_SIZE = 160
SEQ_LEN = 16
BATCH_SIZE = 2
EPOCHS = 8

def extract_frames(video_path, seq_len=SEQ_LEN, img_size=IMG_SIZE):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return None

    idxs = np.linspace(0, total - 1, seq_len).astype(int)
    frames = []
    i = 0
    grabbed = 0

    while cap.isOpened() and grabbed < seq_len:
        ret, frame = cap.read()
        if not ret:
            break
        if i in idxs:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (img_size, img_size))
            frame = frame.astype(np.float32) / 255.0
            frames.append(frame)
            grabbed += 1
        i += 1

    cap.release()
    if len(frames) != seq_len:
        return None
    return np.stack(frames, axis=0)

def load_split(split_dir):
    X, y = [], []
    for label_name, label in [("real", 0), ("fake", 1)]:
        folder = os.path.join(split_dir, label_name)
        files = [f for f in os.listdir(folder) if f.lower().endswith((".mp4",".avi",".mov",".mkv"))]
        for fname in tqdm(files, desc=f"Loading {split_dir}/{label_name}"):
            path = os.path.join(folder, fname)
            frames = extract_frames(path)
            if frames is None:
                continue
            X.append(frames)
            y.append(label)
    return np.array(X), np.array(y)

print("Loading dataset...")
X_train, y_train = load_split("dataset/train")
X_val, y_val = load_split("dataset/val")

print("Train:", X_train.shape, "Val:", X_val.shape)

base = tf.keras.applications.MobileNetV2(
    include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False

cnn = models.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
])

inp = layers.Input(shape=(SEQ_LEN, IMG_SIZE, IMG_SIZE, 3))
x = layers.TimeDistributed(cnn)(inp)
x = layers.LSTM(96)(x)
x = layers.Dropout(0.3)(x)
out = layers.Dense(1, activation="sigmoid")(x)

model = models.Model(inp, out)
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "best_model.keras",
        save_best_only=True,
        save_weights_only=False,
        monitor="val_auc",
        mode="max",
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        patience=3, restore_best_weights=True, monitor="val_auc", mode="max",verbose=1
    )
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks
)

best = tf.keras.models.load_model("best_model.keras")
best.save("deepfake_model.keras")
print("Saved BEST model: deepfake_model.keras")
import matplotlib.pyplot as plt

# ✅ Accuracy curve -> save as image
plt.figure()
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.legend()
plt.title("Accuracy Curve")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.savefig("accuracy_curve.png", dpi=200, bbox_inches="tight")
plt.close()

# ✅ Loss curve -> save as image
plt.figure()
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.legend()
plt.title("Loss Curve")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.savefig("loss_curve.png", dpi=200, bbox_inches="tight")
plt.close()

print("✅ Saved graphs: accuracy_curve.png, loss_curve.png")
