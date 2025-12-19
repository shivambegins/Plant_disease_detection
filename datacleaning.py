import os
import cv2
import hashlib
import shutil
from PIL import Image, UnidentifiedImageError

DATASET_DIR = "combined_dataset"       # CHANGE THIS TO YOUR FOLDER
OUTPUT_DIR = "cleaned_dataset"
os.makedirs(OUTPUT_DIR, exist_ok=True)

duplicate_count = 0
blur_count = 0
corrupt_count = 0

def is_blurry(img, threshold=100.0):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fm = cv2.Laplacian(gray, cv2.CV_64F).var()
    return fm < threshold

def file_hash(path):
    with open(path, "rb") as f:
        file_hash = hashlib.md5(f.read()).hexdigest()
    return file_hash

hashes = set()

print("\n📌 Cleaning Dataset...\n")

for class_name in os.listdir(DATASET_DIR):
    class_path = os.path.join(DATASET_DIR, class_name)
    if not os.path.isdir(class_path):
        continue
    
    output_class_path = os.path.join(OUTPUT_DIR, class_name)
    os.makedirs(output_class_path, exist_ok=True)

    for filename in os.listdir(class_path):
        file_path = os.path.join(class_path, filename)

        # Validate image
        try:
            img = Image.open(file_path)
            img.verify()  # check corrupt
        except:
            corrupt_count += 1
            continue

        # Reload for OpenCV
        img_cv = cv2.imread(file_path)
        if img_cv is None:
            corrupt_count += 1
            continue

        # Duplicate check
        h = file_hash(file_path)
        if h in hashes:
            duplicate_count += 1
            continue
        hashes.add(h)

        # Blur check
        if is_blurry(img_cv):
            blur_count += 1
            continue

        # Copy clean image
        shutil.copy(file_path, output_class_path)

print("\n🎉 Cleaning Finished!")
print(f"Duplicates Removed: {duplicate_count}")
print(f"Blurred Removed: {blur_count}")
print(f"Corrupt Removed: {corrupt_count}")
print(f"Cleaned dataset saved -> {OUTPUT_DIR}")
