import os
import shutil
import random

random.seed(42)

SOURCE_DIR = "dataset/train"
TEST_DIR = "dataset/test"

NUM_REAL = 100
NUM_FAKE = 100

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")

def list_videos(folder):
    return [
        f for f in os.listdir(folder)
        if f.lower().endswith(VIDEO_EXTS)
    ]

def ensure_dirs():
    os.makedirs(os.path.join(TEST_DIR, "real"), exist_ok=True)
    os.makedirs(os.path.join(TEST_DIR, "fake"), exist_ok=True)

def copy_random(src_folder, dst_folder, n):
    files = list_videos(src_folder)
    selected = random.sample(files, min(n, len(files)))

    for f in selected:
        src = os.path.join(src_folder, f)
        dst = os.path.join(dst_folder, f)
        shutil.copy2(src, dst)

def main():
    ensure_dirs()

    real_src = os.path.join(SOURCE_DIR, "real")
    fake_src = os.path.join(SOURCE_DIR, "fake")

    real_dst = os.path.join(TEST_DIR, "real")
    fake_dst = os.path.join(TEST_DIR, "fake")

    print("Copying REAL videos...")
    copy_random(real_src, real_dst, NUM_REAL)

    print("Copying FAKE videos...")
    copy_random(fake_src, fake_dst, NUM_FAKE)

    print("✅ Test dataset created successfully!")

if __name__ == "__main__":
    main()