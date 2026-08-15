import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


# ============================================================
# PATHS
# ============================================================

SOURCE = Path(
    r"C:\Users\DANISH JAIN\Downloads\AIWR Aerial Image Water Resource Dataset\AIWR Aerial Image Water Resource Dataset"
)

DEST = Path(r"C:\DRONE PROJECT\datasets\AIWR_water")


# ============================================================
# CONVERT ONE SPLIT
# ============================================================

def convert_split(split_name):
    source_dir = SOURCE / split_name

    image_files = sorted(source_dir.glob("*.jpg"))

    output_images = DEST / split_name.lower() / "images"
    output_labels = DEST / split_name.lower() / "labels"

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    converted = 0
    skipped = 0

    for image_path in image_files:

        json_path = source_dir / f"{image_path.stem}.json"

        if not json_path.exists():
            print(f"SKIP: Missing JSON for {image_path.name}")
            skipped += 1
            continue

        # ----------------------------------------------------
        # Read image
        # ----------------------------------------------------

        image = Image.open(image_path).convert("RGB")

        width, height = image.size

        # ----------------------------------------------------
        # Create mask
        #
        # 0 = Background
        # 3 = Water
        # ----------------------------------------------------

        mask = Image.new("L", (width, height), 0)

        draw = ImageDraw.Draw(mask)

        # ----------------------------------------------------
        # Read LabelMe JSON
        # ----------------------------------------------------

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        water_shapes = 0

        for shape in data.get("shapes", []):

            label = shape.get("label", "").strip().upper()
            shape_type = shape.get("shape_type", "")

            # Only W polygons are water
            if label != "W":
                continue

            if shape_type != "polygon":
                continue

            points = shape.get("points", [])

            if len(points) < 3:
                continue

            polygon = [
                (int(round(x)), int(round(y)))
                for x, y in points
            ]

            # Fill polygon with class ID 3
            draw.polygon(polygon, fill=3)

            water_shapes += 1

        # ----------------------------------------------------
        # Save image
        # ----------------------------------------------------

        destination_image = output_images / image_path.name
        shutil.copy2(image_path, destination_image)

        # ----------------------------------------------------
        # Save mask as PNG
        # ----------------------------------------------------

        destination_mask = output_labels / f"{image_path.stem}.png"
        mask.save(destination_mask)

        converted += 1

        if converted % 50 == 0:
            print(
                f"{split_name}: converted {converted}/{len(image_files)}"
            )

    print()
    print(f"========== {split_name} ==========")
    print(f"Images found : {len(image_files)}")
    print(f"Converted    : {converted}")
    print(f"Skipped      : {skipped}")
    print()


# ============================================================
# MAIN
# ============================================================

print("Starting AIWR conversion...")
print(f"Source      : {SOURCE}")
print(f"Destination : {DEST}")
print()

convert_split("Train")
convert_split("Test")

print("========================================")
print("AIWR CONVERSION COMPLETE")
print("========================================")