
import os
from pathlib import Path
from PIL import Image

DATASET_DIR = Path(
    r"C:\Users\PC\Downloads\data\PlantVillage"
)

total = 0
bad = 0

print("Checking images...")

for file in DATASET_DIR.rglob("*"):

    if file.is_file():
        try:
            with Image.open(file) as img:
                img.verify()
                total += 1

        except Exception:
            if file.suffix.lower() in [
                ".jpg", ".jpeg", ".png",
                ".bmp", ".gif", ".webp"
            ]:
                bad += 1
                print("Bad image:", file)

print("\nChecking Complete!")
print("Valid images:", total)
print("Corrupted images:", bad)
