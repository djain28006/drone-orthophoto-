from pathlib import Path
from PIL import Image
import numpy as np
import shutil

# ============================================================
# PATHS
# ============================================================

SOURCE = Path(r"C:\Users\DANISH JAIN\Downloads\UDD\UDD\UDD5")
DEST = Path(r"C:\DRONE PROJECT\datasets\UDD5")

# UDD5:
# 1 = Building
# 2 = Road
#
# Final dataset:
# 0 = Background
# 1 = Building
# 2 = Road

SPLITS = ["train", "val"]

print("Starting UDD5 conversion...")
print("Source      :", SOURCE)
print("Destination :", DEST)
print()

total_images = 0
total_converted = 0

for split in SPLITS:

    src_images = SOURCE / split / "src"
    src_labels = SOURCE / split / "gt"

    dst_images = DEST / split / "images"
    dst_labels = DEST / split / "labels"

    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    image_files = sorted(src_images.glob("*"))

    converted = 0
    skipped = 0

    for image_path in image_files:

        if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".tif", ".tiff"]:
            continue

        # Find corresponding mask
        label_path = src_labels / (image_path.stem + ".png")

        if not label_path.exists():
            print("WARNING: Missing label:", image_path.name)
            skipped += 1
            continue

        # ----------------------------------------------------
        # Read mask
        # ----------------------------------------------------

        mask = np.array(Image.open(label_path))

        # Create new mask
        new_mask = np.zeros(mask.shape, dtype=np.uint8)

        # UDD5 Building = 1
        new_mask[mask == 1] = 1

        # UDD5 Road = 2
        new_mask[mask == 2] = 2

        # Everything else:
        # Vegetation = 0
        # Vehicle = 0
        # Other = 0

        # ----------------------------------------------------
        # Rename files to avoid conflicts
        # ----------------------------------------------------

        new_name = f"udd5_{image_path.stem}"

        image_dest = dst_images / f"{new_name}{image_path.suffix.lower()}"
        label_dest = dst_labels / f"{new_name}.png"

        # Copy image
        shutil.copy2(image_path, image_dest)

        # Save converted mask
        Image.fromarray(new_mask).save(label_dest)

        converted += 1
        total_converted += 1

        if converted % 20 == 0:
            print(f"{split}: converted {converted}/{len(image_files)}")

    total_images += len(image_files)

    print()
    print(f"========== {split.upper()} ==========")
    print("Images found :", len(image_files))
    print("Converted    :", converted)
    print("Skipped      :", skipped)
    print()

print("========================================")
print("UDD5 CONVERSION COMPLETE")
print("========================================")
print("Total images found :", total_images)
print("Total converted    :", total_converted)
print()
print("Final classes:")
print("0 = Background")
print("1 = Building")
print("2 = Road")