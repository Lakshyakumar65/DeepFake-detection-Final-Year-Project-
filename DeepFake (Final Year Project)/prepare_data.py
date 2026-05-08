import os, shutil, random
from pathlib import Path

random.seed(42)

# CHANGE this if your extracted folder is elsewhere:
SRC_ROOT = r"C:\Users\mritu\OneDrive\Desktop\archive"

REAL_DIRS = [
    os.path.join(SRC_ROOT, "Celeb-real"),
    os.path.join(SRC_ROOT, "YouTube-real"),
]
FAKE_DIR = os.path.join(SRC_ROOT, "Celeb-synthesis")

OUT_ROOT = r"dataset"

TRAIN_REAL = 400
TRAIN_FAKE = 400
VAL_REAL = 100
VAL_FAKE = 100

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")

def list_videos(folder):
    vids = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(VIDEO_EXTS):
                vids.append(os.path.join(root, f))
    return vids

def ensure_dirs():
    for split in ["train", "val"]:
        for cls in ["real", "fake"]:
            Path(OUT_ROOT, split, cls).mkdir(parents=True, exist_ok=True)

def copy_samples(files, out_dir, n):
    files = random.sample(files, n)
    for i, src in enumerate(files):
        ext = os.path.splitext(src)[1].lower()
        dst = os.path.join(out_dir, f"{i:05d}{ext}")
        shutil.copy2(src, dst)

def main():
    ensure_dirs()

    real_files = []
    for d in REAL_DIRS:
        real_files.extend(list_videos(d))

    fake_files = list_videos(FAKE_DIR)

    print("Found real:", len(real_files))
    print("Found fake:", len(fake_files))

    need_real = TRAIN_REAL + VAL_REAL
    need_fake = TRAIN_FAKE + VAL_FAKE

    if len(real_files) < need_real:
        raise SystemExit(f"Not enough real videos. Need {need_real}, found {len(real_files)}")
    if len(fake_files) < need_fake:
        raise SystemExit(f"Not enough fake videos. Need {need_fake}, found {len(fake_files)}")

    random.shuffle(real_files)
    random.shuffle(fake_files)

    train_real = real_files[:TRAIN_REAL]
    val_real = real_files[TRAIN_REAL:TRAIN_REAL+VAL_REAL]

    train_fake = fake_files[:TRAIN_FAKE]
    val_fake = fake_files[TRAIN_FAKE:TRAIN_FAKE+VAL_FAKE]

    print("Copying train real...")
    copy_samples(train_real, os.path.join(OUT_ROOT, "train", "real"), TRAIN_REAL)
    print("Copying val real...")
    copy_samples(val_real, os.path.join(OUT_ROOT, "val", "real"), VAL_REAL)

    print("Copying train fake...")
    copy_samples(train_fake, os.path.join(OUT_ROOT, "train", "fake"), TRAIN_FAKE)
    print("Copying val fake...")
    copy_samples(val_fake, os.path.join(OUT_ROOT, "val", "fake"), VAL_FAKE)

    print("DONE ✅")
    print("Dataset ready at:", os.path.abspath(OUT_ROOT))

if __name__ == "__main__":
    main()
