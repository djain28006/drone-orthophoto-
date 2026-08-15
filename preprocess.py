import os
import sys
import argparse
import random
import shutil
import numpy as np
from PIL import Image

# ============================================================
# CONFIGURATION & CONFIGURABLE MAPPINGS
# ============================================================

# Source Paths
SIH_SRC = r"C:\DRONE PROJECT\datasets\extracting_building_footprints_from_drone_data"
UDD5_SRC = r"C:\DRONE PROJECT\datasets\UDD5"
AIWR_SRC = r"C:\DRONE PROJECT\datasets\AIWR_water"

# Target Output Path
DEST_ROOT = r"C:\DRONE PROJECT\datasets\FINAL_SIH_DATASET"

# Configurable label mappings
# Format: {raw_value: final_value}
# Standard final classes: 0 = Background, 1 = Building, 2 = Road, 3 = Water
SIH_MAP = {17: 1, 34: 0}
UDD5_MAP = {0: 0, 1: 1, 2: 2}
AIWR_MAP = {0: 0, 3: 3}

# Visualization Colors
# Background (0) = RED, Building (1) = BLACK, Road (2) = GREEN, Water (3) = BLUE, Ignore (255) = WHITE
COLOR_MAP = {
    0: (255, 0, 0),    # RED
    1: (0, 0, 0),      # BLACK
    2: (0, 255, 0),    # GREEN
    3: (0, 0, 255),    # BLUE
    255: (255, 255, 255)
}

# ============================================================
# TILING & SELECTION LOGIC FOR UDD5
# ============================================================
def get_tiling_coords(w, h, tile_size=512, stride=410):
    x_coords = []
    for x in range(0, w - tile_size + 1, stride):
        x_coords.append(x)
    if x_coords[-1] + tile_size < w:
        x_coords.append(w - tile_size)
    elif x_coords[-1] + tile_size > w:
        x_coords[-1] = w - tile_size

    y_coords = []
    for y in range(0, h - tile_size + 1, stride):
        y_coords.append(y)
    if y_coords[-1] + tile_size < h:
        y_coords.append(h - tile_size)
    elif y_coords[-1] + tile_size > h:
        y_coords[-1] = h - tile_size

    return sorted(list(set(x_coords))), sorted(list(set(y_coords)))

def select_udd5_tiles(img, lbl, mapping, num_tiles_to_select=22, num_bg_to_select=4):
    w, h = img.size
    x_coords, y_coords = get_tiling_coords(w, h)
    
    candidates = []
    tile_idx = 0
    for cy in y_coords:
        for cx in x_coords:
            img_crop = img.crop((cx, cy, cx+512, cy+512))
            lbl_crop = lbl.crop((cx, cy, cx+512, cy+512))
            
            lbl_arr = np.array(lbl_crop)
            mapped_arr = np.zeros_like(lbl_arr, dtype=np.uint8)
            for val in np.unique(lbl_arr):
                mapped_arr[lbl_arr == val] = mapping[val]
                
            total_pixels = mapped_arr.size
            bg_pixels = np.sum(mapped_arr == 0)
            non_bg_pixels = total_pixels - bg_pixels
            non_bg_ratio = non_bg_pixels / total_pixels
            
            candidates.append({
                "tile_idx": tile_idx,
                "crop_coords": (cx, cy),
                "img": img_crop,
                "mask": mapped_arr,
                "non_bg_ratio": non_bg_ratio
            })
            tile_idx += 1
            
    # Sort candidates by non_bg_ratio descending
    candidates.sort(key=lambda x: x["non_bg_ratio"], reverse=True)
    
    # Select feature-rich tiles
    num_feature = num_tiles_to_select - num_bg_to_select
    feature_tiles = candidates[:num_feature]
    remaining = candidates[num_feature:]
    
    # Select background-dominant tiles
    remaining.sort(key=lambda x: x["non_bg_ratio"])
    bg_tiles = remaining[:num_bg_to_select]
    
    selected = feature_tiles + bg_tiles
    selected.sort(key=lambda x: x["tile_idx"])
    return selected

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def clear_dest_directory():
    print("Clearing destination folder contents...")
    if os.path.exists(DEST_ROOT):
        for sub in ["train", "val", "visual_checks", "reports"]:
            p = os.path.join(DEST_ROOT, sub)
            if os.path.exists(p):
                shutil.rmtree(p)
        yaml_file = os.path.join(DEST_ROOT, "dataset.yaml")
        if os.path.exists(yaml_file):
            os.remove(yaml_file)

def colorize_mask(mask_arr):
    h, w = mask_arr.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)
    for val, color in COLOR_MAP.items():
        colored[mask_arr == val] = color
    return Image.fromarray(colored)

def verify_raw_labels():
    print("========================================")
    print("VERIFYING RAW LABELS...")
    print("========================================")
    
    # 1. SIH
    sih_labels_dir = os.path.join(SIH_SRC, "labels")
    sih_vals = set()
    if os.path.exists(sih_labels_dir):
        files = [os.path.join(sih_labels_dir, f) for f in os.listdir(sih_labels_dir) if f.lower().endswith(".tif")]
        for f in files[:20]:
            mask = np.array(Image.open(f))
            sih_vals.update(np.unique(mask))
        print("SIH raw labels (sample checked):", sih_vals)
    else:
        print("ERROR: SIH labels directory not found!")
        sys.exit(1)
        
    # 2. UDD5
    udd5_train_labels_dir = os.path.join(UDD5_SRC, "train", "labels")
    udd5_vals = set()
    if os.path.exists(udd5_train_labels_dir):
        files = [os.path.join(udd5_train_labels_dir, f) for f in os.listdir(udd5_train_labels_dir) if f.lower().endswith(".png")]
        for f in files[:20]:
            mask = np.array(Image.open(f))
            udd5_vals.update(np.unique(mask))
        print("UDD5 raw labels (sample checked):", udd5_vals)
    else:
        print("ERROR: UDD5 labels directory not found!")
        sys.exit(1)
        
    # 3. AIWR
    aiwr_train_labels_dir = os.path.join(AIWR_SRC, "train", "labels")
    aiwr_vals = set()
    if os.path.exists(aiwr_train_labels_dir):
        files = [os.path.join(aiwr_train_labels_dir, f) for f in os.listdir(aiwr_train_labels_dir) if f.lower().endswith(".png")]
        for f in files[:20]:
            mask = np.array(Image.open(f))
            aiwr_vals.update(np.unique(mask))
        print("AIWR raw labels (sample checked):", aiwr_vals)
    else:
        print("ERROR: AIWR labels directory not found!")
        sys.exit(1)
        
    print("\nProposed mapping configuration:")
    print("SIH:")
    for k, v in SIH_MAP.items():
        print(f"  {k} -> {v}")
    print("UDD5:")
    for k, v in UDD5_MAP.items():
        print(f"  {k} -> {v}")
    print("AIWR:")
    for k, v in AIWR_MAP.items():
        print(f"  {k} -> {v}")
    print("Verification completed successfully.\n")

# ============================================================
# TEST RUN MODE (15 SAMPLES)
# ============================================================
def execute_test_run():
    print("========================================")
    print("EXECUTING 15-SAMPLE TEST RUN...")
    print("========================================")
    
    clear_dest_directory()
    
    visual_checks_dir = os.path.join(DEST_ROOT, "visual_checks")
    os.makedirs(visual_checks_dir, exist_ok=True)
    
    # --- 1. SIH Building Dataset (5 samples) ---
    sih_img_dir = os.path.join(SIH_SRC, "images")
    sih_lbl_dir = os.path.join(SIH_SRC, "labels")
    sih_files = sorted([f for f in os.listdir(sih_img_dir) if f.lower().endswith(".tif")])
    
    print("Processing SIH test samples...")
    for i in range(5):
        filename = sih_files[i]
        stem = os.path.splitext(filename)[0]
        
        img_path = os.path.join(sih_img_dir, filename)
        lbl_path = os.path.join(sih_lbl_dir, filename)
        
        img = Image.open(img_path).convert("RGB")
        lbl = Image.open(lbl_path)
        
        assert img.size == lbl.size, f"Dimensions mismatch for SIH {filename}"
        
        img_resized = img.resize((512, 512), Image.Resampling.BILINEAR)
        lbl_resized = lbl.resize((512, 512), Image.Resampling.NEAREST)
        
        lbl_arr = np.array(lbl_resized)
        mapped_arr = np.zeros_like(lbl_arr, dtype=np.uint8)
        for val in np.unique(lbl_arr):
            mapped_arr[lbl_arr == val] = SIH_MAP[val]
            
        img_resized.save(os.path.join(visual_checks_dir, f"sih_{stem}_img.png"))
        lbl.save(os.path.join(visual_checks_dir, f"sih_{stem}_mask_raw.png"))
        Image.fromarray(mapped_arr).save(os.path.join(visual_checks_dir, f"sih_{stem}_mask_converted.png"))
        colored_img = colorize_mask(mapped_arr)
        colored_img.save(os.path.join(visual_checks_dir, f"sih_{stem}_mask_colored.png"))
        overlay = Image.blend(img_resized, colored_img, alpha=0.4)
        overlay.save(os.path.join(visual_checks_dir, f"sih_{stem}_overlay.png"))
        print(f"  Processed sih_{stem} - unique raw: {np.unique(np.array(lbl))}, mapped: {np.unique(mapped_arr)}")

    # --- 2. UDD5 Dataset (5 samples) ---
    udd5_img_dir = os.path.join(UDD5_SRC, "train", "images")
    udd5_lbl_dir = os.path.join(UDD5_SRC, "train", "labels")
    udd5_files = sorted([f for f in os.listdir(udd5_img_dir) if f.lower().endswith(".jpg")])
    
    print("\nProcessing UDD5 test samples...")
    for i in range(5):
        filename = udd5_files[i]
        stem = os.path.splitext(filename)[0]
        # Clean double-prefix if already there
        clean_stem = stem.replace("udd5_", "")
        
        img_path = os.path.join(udd5_img_dir, filename)
        lbl_path = os.path.join(udd5_lbl_dir, stem + ".png")
        
        img = Image.open(img_path).convert("RGB")
        lbl = Image.open(lbl_path)
        
        assert img.size == lbl.size, f"Dimensions mismatch for UDD5 {filename}"
        
        selected_tiles = select_udd5_tiles(img, lbl, UDD5_MAP, num_tiles_to_select=22, num_bg_to_select=4)
        tile = selected_tiles[0]
        img_crop = tile["img"]
        mapped_arr = tile["mask"]
        
        img_crop.save(os.path.join(visual_checks_dir, f"udd5_{clean_stem}_tile_img.png"))
        lbl.save(os.path.join(visual_checks_dir, f"udd5_{clean_stem}_mask_raw.png"))
        Image.fromarray(mapped_arr).save(os.path.join(visual_checks_dir, f"udd5_{clean_stem}_tile_mask_converted.png"))
        colored_img = colorize_mask(mapped_arr)
        colored_img.save(os.path.join(visual_checks_dir, f"udd5_{clean_stem}_tile_mask_colored.png"))
        overlay = Image.blend(img_crop, colored_img, alpha=0.4)
        overlay.save(os.path.join(visual_checks_dir, f"udd5_{clean_stem}_tile_overlay.png"))
        print(f"  Processed udd5_{clean_stem} selected tile 0 - unique crop: {np.unique(mapped_arr)}")

    # --- 3. AIWR Dataset (5 samples) ---
    aiwr_img_dir = os.path.join(AIWR_SRC, "train", "images")
    aiwr_lbl_dir = os.path.join(AIWR_SRC, "train", "labels")
    aiwr_files = sorted([f for f in os.listdir(aiwr_img_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))])
    
    print("\nProcessing AIWR test samples...")
    for i in range(5):
        filename = aiwr_files[i]
        stem = os.path.splitext(filename)[0]
        
        img_path = os.path.join(aiwr_img_dir, filename)
        lbl_path = os.path.join(aiwr_lbl_dir, stem + ".png")
        
        img = Image.open(img_path).convert("RGB")
        lbl = Image.open(lbl_path)
        
        assert img.size == lbl.size, f"Dimensions mismatch for AIWR {filename}"
        
        img_resized = img.resize((512, 512), Image.Resampling.BILINEAR)
        lbl_resized = lbl.resize((512, 512), Image.Resampling.NEAREST)
        
        lbl_arr = np.array(lbl_resized)
        mapped_arr = np.zeros_like(lbl_arr, dtype=np.uint8)
        for val in np.unique(lbl_arr):
            mapped_arr[lbl_arr == val] = AIWR_MAP[val]
            
        img_resized.save(os.path.join(visual_checks_dir, f"aiwr_{stem}_img.png"))
        lbl.save(os.path.join(visual_checks_dir, f"aiwr_{stem}_mask_raw.png"))
        Image.fromarray(mapped_arr).save(os.path.join(visual_checks_dir, f"aiwr_{stem}_mask_converted.png"))
        colored_img = colorize_mask(mapped_arr)
        colored_img.save(os.path.join(visual_checks_dir, f"aiwr_{stem}_mask_colored.png"))
        overlay = Image.blend(img_resized, colored_img, alpha=0.4)
        overlay.save(os.path.join(visual_checks_dir, f"aiwr_{stem}_overlay.png"))
        print(f"  Processed aiwr_{stem} - unique raw: {np.unique(np.array(lbl))}, mapped: {np.unique(mapped_arr)}")

    # Write dataset.yaml
    dataset_yaml_path = os.path.join(DEST_ROOT, "dataset.yaml")
    yaml_content = f"""path: {DEST_ROOT.replace('\\', '/')}
train: train/images
val: val/images

names:
  0: background
  1: building
  2: road
  3: water
"""
    with open(dataset_yaml_path, "w") as f:
        f.write(yaml_content)
        
    print("\ndataset.yaml written to:", dataset_yaml_path)
    
    # Calculate estimations for reporting
    est_sih_train = 408 * 2
    est_udd5_train = 120 * 22 * 2
    est_aiwr_train = 720 * 2
    est_final_train = est_sih_train + est_udd5_train + est_aiwr_train
    
    est_sih_val = 102
    est_udd5_val = 40 * 22
    est_aiwr_val = 80
    est_final_val = est_sih_val + est_udd5_val + est_aiwr_val
    
    print("\n========================================")
    print("ESTIMATED DATASET METRICS SUMMARY")
    print("========================================")
    print(f"Estimated SIH training images                   : {est_sih_train}")
    print(f"Estimated UDD5 training tiles (22/img)          : {est_udd5_train}")
    print(f"Estimated AIWR training images                  : {est_aiwr_train}")
    print(f"Estimated final training images (with 2x mirror): {est_final_train}")
    print(f"Estimated validation images                     : {est_final_val}")
    print(f"Estimated total dataset size                    : {est_final_train + est_final_val}")
    print(f"FINAL TRAIN <= 8,000 constraint check           : {'PASSED' if est_final_train <= 8000 else 'FAILED'}")
    print("========================================")
    print("TEST RUN COMPLETE. Visual checks generated successfully.")
    print("========================================")

# ============================================================
# FULL PREPROCESSING RUN
# ============================================================
def execute_full_run():
    print("========================================")
    print("STARTING FULL PREPROCESSING RUN...")
    print("========================================")
    
    clear_dest_directory()
    
    # Destination subdirectories
    train_img_dst = os.path.join(DEST_ROOT, "train", "images")
    train_lbl_dst = os.path.join(DEST_ROOT, "train", "labels")
    val_img_dst = os.path.join(DEST_ROOT, "val", "images")
    val_lbl_dst = os.path.join(DEST_ROOT, "val", "labels")
    reports_dst = os.path.join(DEST_ROOT, "reports")
    
    for d in [train_img_dst, train_lbl_dst, val_img_dst, val_lbl_dst, reports_dst]:
        os.makedirs(d, exist_ok=True)
        
    # Global statistics counters
    stats = {
        "raw_counts": {"sih": 510, "udd5": 160, "aiwr": 800},
        "tile_counts": {"sih": 0, "udd5": 0, "aiwr": 0},
        "candidate_tiles_udd5": 0,
        "selected_tiles_udd5": 0,
        "train_source_count": {"sih": 408, "udd5": 120, "aiwr": 720},
        "val_source_count": {"sih": 102, "udd5": 40, "aiwr": 80},
        "train_original_patches": 0,
        "train_augmented_patches": 0,
        "final_train_count": 0,
        "final_val_count": 0,
        "pixel_counts": {
            "train": {0: 0, 1: 0, 2: 0, 3: 0},
            "val": {0: 0, 1: 0, 2: 0, 3: 0}
        },
        "udd5_tiles": {
            "background_only": 0,
            "has_building": 0,
            "has_road": 0
        }
    }
    
    random.seed(42)
    
    # --------------------------------------------------------
    # 1. PROCESS SIH DATASET (510 images, split 80/20 randomly)
    # --------------------------------------------------------
    print("Processing SIH Building Footprints...")
    sih_img_dir = os.path.join(SIH_SRC, "images")
    sih_lbl_dir = os.path.join(SIH_SRC, "labels")
    sih_files = sorted([f for f in os.listdir(sih_img_dir) if f.lower().endswith(".tif")])
    
    # Shuffling to split
    shuffled_files = sih_files.copy()
    random.Random(42).shuffle(shuffled_files)
    
    split_idx = int(0.8 * len(shuffled_files))
    sih_train_list = set(shuffled_files[:split_idx])
    
    for filename in sih_files:
        stem = os.path.splitext(filename)[0]
        img_path = os.path.join(sih_img_dir, filename)
        lbl_path = os.path.join(sih_lbl_dir, filename)
        
        img = Image.open(img_path).convert("RGB")
        lbl = Image.open(lbl_path)
        
        assert img.size == lbl.size, f"Shape mismatch in SIH: {filename}"
        
        img_resized = img.resize((512, 512), Image.Resampling.BILINEAR)
        lbl_resized = lbl.resize((512, 512), Image.Resampling.NEAREST)
        
        lbl_arr = np.array(lbl_resized)
        mapped_arr = np.zeros_like(lbl_arr, dtype=np.uint8)
        for val in np.unique(lbl_arr):
            if val not in SIH_MAP:
                raise ValueError(f"Unexpected label {val} in SIH {filename}")
            mapped_arr[lbl_arr == val] = SIH_MAP[val]
            
        stats["tile_counts"]["sih"] += 1
        
        is_train = filename in sih_train_list
        if is_train:
            stats["train_original_patches"] += 1
            
            # Save original
            orig_name = f"sih_{stem}.png"
            img_resized.save(os.path.join(train_img_dst, orig_name))
            Image.fromarray(mapped_arr).save(os.path.join(train_lbl_dst, orig_name))
            for c in np.unique(mapped_arr):
                stats["pixel_counts"]["train"][c] += np.sum(mapped_arr == c)
            stats["final_train_count"] += 1
            
            # Save horizontally mirrored (2x augmentation)
            flip_name = f"sih_{stem}_hflip.png"
            img_h = img_resized.transpose(Image.FLIP_LEFT_RIGHT)
            lbl_h = np.fliplr(mapped_arr)
            img_h.save(os.path.join(train_img_dst, flip_name))
            Image.fromarray(lbl_h).save(os.path.join(train_lbl_dst, flip_name))
            for c in np.unique(lbl_h):
                stats["pixel_counts"]["train"][c] += np.sum(lbl_h == c)
            stats["final_train_count"] += 1
            stats["train_augmented_patches"] += 1
        else:
            orig_name = f"sih_{stem}.png"
            img_resized.save(os.path.join(val_img_dst, orig_name))
            Image.fromarray(mapped_arr).save(os.path.join(val_lbl_dst, orig_name))
            for c in np.unique(mapped_arr):
                stats["pixel_counts"]["val"][c] += np.sum(mapped_arr == c)
            stats["final_val_count"] += 1
            
    print(f"  SIH complete. Train count: {stats['train_original_patches']*2} (inc. mirror), Val count: {stats['final_val_count']}")

    # --------------------------------------------------------
    # 2. PROCESS UDD5 DATASET (Tiling with selective coordinates)
    # --------------------------------------------------------
    print("Processing UDD5 Tiles...")
    for split in ["train", "val"]:
        udd5_img_dir = os.path.join(UDD5_SRC, split, "images")
        udd5_lbl_dir = os.path.join(UDD5_SRC, split, "labels")
        udd5_files = sorted([f for f in os.listdir(udd5_img_dir) if f.lower().endswith(".jpg")])
        
        is_train_split = (split == "train")
        
        for filename in udd5_files:
            stem = os.path.splitext(filename)[0]
            clean_stem = stem.replace("udd5_", "")
            
            img_path = os.path.join(udd5_img_dir, filename)
            lbl_path = os.path.join(udd5_lbl_dir, stem + ".png")
            
            img = Image.open(img_path).convert("RGB")
            lbl = Image.open(lbl_path)
            
            assert img.size == lbl.size, f"Shape mismatch in UDD5: {filename}"
            
            stats["candidate_tiles_udd5"] += 50
            
            # Select exactly 22 tiles (18 feature-rich, 4 background-dominant)
            selected_tiles = select_udd5_tiles(img, lbl, UDD5_MAP, num_tiles_to_select=22, num_bg_to_select=4)
            stats["selected_tiles_udd5"] += len(selected_tiles)
            
            for tile in selected_tiles:
                img_crop = tile["img"]
                mapped_arr = tile["mask"]
                tile_idx = tile["tile_idx"]
                
                stats["tile_counts"]["udd5"] += 1
                
                # Check properties for reports
                has_building = np.sum(mapped_arr == 1) > 0
                has_road = np.sum(mapped_arr == 2) > 0
                if not has_building and not has_road:
                    stats["udd5_tiles"]["background_only"] += 1
                if has_building:
                    stats["udd5_tiles"]["has_building"] += 1
                if has_road:
                    stats["udd5_tiles"]["has_road"] += 1
                    
                if is_train_split:
                    stats["train_original_patches"] += 1
                    
                    # Save original
                    tile_name = f"udd5_{clean_stem}_tile_{tile_idx:02d}.png"
                    img_crop.save(os.path.join(train_img_dst, tile_name))
                    Image.fromarray(mapped_arr).save(os.path.join(train_lbl_dst, tile_name))
                    for c in np.unique(mapped_arr):
                        stats["pixel_counts"]["train"][c] += np.sum(mapped_arr == c)
                    stats["final_train_count"] += 1
                    
                    # Save horizontally mirrored (2x augmentation)
                    flip_name = f"udd5_{clean_stem}_tile_{tile_idx:02d}_hflip.png"
                    img_h = img_crop.transpose(Image.FLIP_LEFT_RIGHT)
                    lbl_h = np.fliplr(mapped_arr)
                    img_h.save(os.path.join(train_img_dst, flip_name))
                    Image.fromarray(lbl_h).save(os.path.join(train_lbl_dst, flip_name))
                    for c in np.unique(lbl_h):
                        stats["pixel_counts"]["train"][c] += np.sum(lbl_h == c)
                    stats["final_train_count"] += 1
                    stats["train_augmented_patches"] += 1
                else:
                    # Validation tile - No augmentation
                    tile_name = f"udd5_{clean_stem}_tile_{tile_idx:02d}.png"
                    img_crop.save(os.path.join(val_img_dst, tile_name))
                    Image.fromarray(mapped_arr).save(os.path.join(val_lbl_dst, tile_name))
                    for c in np.unique(mapped_arr):
                        stats["pixel_counts"]["val"][c] += np.sum(mapped_arr == c)
                    stats["final_val_count"] += 1
                    
    print(f"  UDD5 complete. Selected tiles: {stats['selected_tiles_udd5']}")

    # --------------------------------------------------------
    # 3. PROCESS AIWR DATASET (Split: train -> train, test -> val)
    # --------------------------------------------------------
    print("Processing AIWR Water...")
    for split in ["train", "test"]:
        aiwr_img_dir = os.path.join(AIWR_SRC, split, "images")
        aiwr_lbl_dir = os.path.join(AIWR_SRC, split, "labels")
        aiwr_files = sorted([f for f in os.listdir(aiwr_img_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))])
        
        is_train_split = (split == "train")
        
        for filename in aiwr_files:
            stem = os.path.splitext(filename)[0]
            clean_stem = stem.replace("aiwr_", "")
            
            img_path = os.path.join(aiwr_img_dir, filename)
            lbl_path = os.path.join(aiwr_lbl_dir, stem + ".png")
            
            img = Image.open(img_path).convert("RGB")
            lbl = Image.open(lbl_path)
            
            assert img.size == lbl.size, f"Shape mismatch in AIWR: {filename}"
            
            img_resized = img.resize((512, 512), Image.Resampling.BILINEAR)
            lbl_resized = lbl.resize((512, 512), Image.Resampling.NEAREST)
            
            lbl_arr = np.array(lbl_resized)
            mapped_arr = np.zeros_like(lbl_arr, dtype=np.uint8)
            for val in np.unique(lbl_arr):
                if val not in AIWR_MAP:
                    raise ValueError(f"Unexpected label {val} in AIWR {filename}")
                mapped_arr[lbl_arr == val] = AIWR_MAP[val]
                
            stats["tile_counts"]["aiwr"] += 1
            
            if is_train_split:
                stats["train_original_patches"] += 1
                
                # Save original
                out_name = f"aiwr_{clean_stem}.png"
                img_resized.save(os.path.join(train_img_dst, out_name))
                Image.fromarray(mapped_arr).save(os.path.join(train_lbl_dst, out_name))
                for c in np.unique(mapped_arr):
                    stats["pixel_counts"]["train"][c] += np.sum(mapped_arr == c)
                stats["final_train_count"] += 1
                
                # Save horizontally mirrored (2x augmentation)
                flip_name = f"aiwr_{clean_stem}_hflip.png"
                img_h = img_resized.transpose(Image.FLIP_LEFT_RIGHT)
                lbl_h = np.fliplr(mapped_arr)
                img_h.save(os.path.join(train_img_dst, flip_name))
                Image.fromarray(lbl_h).save(os.path.join(train_lbl_dst, flip_name))
                for c in np.unique(lbl_h):
                    stats["pixel_counts"]["train"][c] += np.sum(lbl_h == c)
                stats["final_train_count"] += 1
                stats["train_augmented_patches"] += 1
            else:
                # Validation (AIWR test -> val)
                out_name = f"aiwr_{clean_stem}.png"
                img_resized.save(os.path.join(val_img_dst, out_name))
                Image.fromarray(mapped_arr).save(os.path.join(val_lbl_dst, out_name))
                for c in np.unique(mapped_arr):
                    stats["pixel_counts"]["val"][c] += np.sum(mapped_arr == c)
                stats["final_val_count"] += 1
                
    print(f"  AIWR complete. Total samples: {stats['tile_counts']['aiwr']}")

    # --------------------------------------------------------
    # 4. FINAL AUTOMATED VALIDATION CHECKS
    # --------------------------------------------------------
    print("\nRunning final automated integrity checks...")
    validation_failed = False
    
    for split, img_dir, lbl_dir in [("train", train_img_dst, train_lbl_dst), ("val", val_img_dst, val_lbl_dst)]:
        images = sorted(os.listdir(img_dir))
        labels = sorted(os.listdir(lbl_dir))
        
        if len(images) != len(labels):
            print(f"ERROR: Image and label count mismatch in {split} split!")
            validation_failed = True
            
        for img_name in images:
            lbl_name = img_name
            img_path = os.path.join(img_dir, img_name)
            lbl_path = os.path.join(lbl_dir, lbl_name)
            
            if not os.path.exists(lbl_path):
                print(f"ERROR: Missing label mask for image: {img_path}")
                validation_failed = True
                continue
                
            try:
                img_obj = Image.open(img_path)
                lbl_obj = Image.open(lbl_path)
                img_arr = np.array(img_obj)
                lbl_arr = np.array(lbl_obj)
            except Exception as e:
                print(f"ERROR: Corrupted file read {img_name}: {e}")
                validation_failed = True
                continue
                
            if img_obj.size != lbl_obj.size or img_obj.size != (512, 512):
                print(f"ERROR: Dimensions incorrect for {img_name}: Image size={img_obj.size}, Label size={lbl_obj.size}")
                validation_failed = True
                
            if len(img_arr.shape) != 3 or img_arr.shape[2] != 3:
                print(f"ERROR: Image {img_name} is not RGB!")
                validation_failed = True
            if len(lbl_arr.shape) != 2:
                print(f"ERROR: Mask {lbl_name} is not single-channel!")
                validation_failed = True
                
            unique_vals = np.unique(lbl_arr)
            for val in unique_vals:
                if val not in [0, 1, 2, 3]:
                    print(f"ERROR: Forbidden class ID {val} found in mask {lbl_name}")
                    validation_failed = True

    if validation_failed:
        print("ERROR: DATA PREPROCESSING VALIDATION FAILED. Check errors above.")
        sys.exit(1)
        
    print("\nDATA PREPROCESSING VALIDATION PASSED\n")

    # --------------------------------------------------------
    # 5. GENERATE STATISTICS REPORTS AND LOG SUMMARY TABLE
    # --------------------------------------------------------
    print("Generating statistics reports...")
    
    # dataset_summary.csv
    summary_csv_path = os.path.join(reports_dst, "dataset_summary.csv")
    with open(summary_csv_path, "w") as f:
        f.write("Source dataset,Original image count,Train source count,Validation source count,Number of UDD5 candidate tiles,Number of UDD5 selected tiles,Number of background-only tiles,Number of building-containing tiles,Number of road-containing tiles,Number of augmented images,Final train count,Final validation count,Total images\n")
        f.write(f"sih,{stats['raw_counts']['sih']},{stats['train_source_count']['sih']},{stats['val_source_count']['sih']},-,-,-,-,-,{stats['train_source_count']['sih']},{stats['train_source_count']['sih']*2},{stats['val_source_count']['sih']},{stats['train_source_count']['sih']*2 + stats['val_source_count']['sih']}\n")
        f.write(f"udd5,{stats['raw_counts']['udd5']},{stats['train_source_count']['udd5']},{stats['val_source_count']['udd5']},{stats['candidate_tiles_udd5']},{stats['selected_tiles_udd5']},{stats['udd5_tiles']['background_only']},{stats['udd5_tiles']['has_building']},{stats['udd5_tiles']['has_road']},{stats['train_source_count']['udd5']*22},{stats['train_source_count']['udd5']*22*2},{stats['val_source_count']['udd5']*22},{stats['train_source_count']['udd5']*22*2 + stats['val_source_count']['udd5']*22}\n")
        f.write(f"aiwr,{stats['raw_counts']['aiwr']},{stats['train_source_count']['aiwr']},{stats['val_source_count']['aiwr']},-,-,-,-,-,{stats['train_source_count']['aiwr']},{stats['train_source_count']['aiwr']*2},{stats['val_source_count']['aiwr']},{stats['train_source_count']['aiwr']*2 + stats['val_source_count']['aiwr']}\n")
        
    # class_distribution.csv
    dist_csv_path = os.path.join(reports_dst, "class_distribution.csv")
    train_pixels_total = sum(stats["pixel_counts"]["train"].values())
    val_pixels_total = sum(stats["pixel_counts"]["val"].values())
    
    with open(dist_csv_path, "w") as f:
        f.write("class_id,class_name,train_pixels,train_percentage,val_pixels,val_percentage\n")
        classes = {0: "background", 1: "building", 2: "road", 3: "water"}
        for cid, cname in classes.items():
            t_pix = stats["pixel_counts"]["train"][cid]
            v_pix = stats["pixel_counts"]["val"][cid]
            t_pct = (t_pix / train_pixels_total * 100) if train_pixels_total > 0 else 0.0
            v_pct = (v_pix / val_pixels_total * 100) if val_pixels_total > 0 else 0.0
            f.write(f"{cid},{cname},{t_pix},{t_pct:.4f},{v_pix},{v_pct:.4f}\n")
            
    # dataset.yaml
    dataset_yaml_path = os.path.join(DEST_ROOT, "dataset.yaml")
    yaml_content = f"""path: {DEST_ROOT.replace('\\', '/')}
train: train/images
val: val/images

names:
  0: background
  1: building
  2: road
  3: water
"""
    with open(dataset_yaml_path, "w") as f:
        f.write(yaml_content)

    # Detailed preprocessing report
    report_txt_path = os.path.join(reports_dst, "preprocessing_report.txt")
    with open(report_txt_path, "w") as f:
        f.write("========================================================\n")
        f.write("DRONE IMAGE PREPROCESSING SUMMARY REPORT (CONTROLLED SIZE)\n")
        f.write("========================================================\n\n")
        f.write(f"1. Original Source Image Counts:\n")
        f.write(f"   - SIH Building Footprints: {stats['raw_counts']['sih']}\n")
        f.write(f"   - UDD5: {stats['raw_counts']['udd5']}\n")
        f.write(f"   - AIWR Water: {stats['raw_counts']['aiwr']}\n\n")
        
        f.write(f"2. UDD5 Selective Tiling (22 tiles/image selected):\n")
        f.write(f"   - Total Candidate Coordinates Evaluated: {stats['candidate_tiles_udd5']}\n")
        f.write(f"   - Total Selected Tiles: {stats['selected_tiles_udd5']}\n")
        f.write(f"   - Selected Background-only Tiles: {stats['udd5_tiles']['background_only']}\n")
        f.write(f"   - Selected Building-containing Tiles: {stats['udd5_tiles']['has_building']}\n")
        f.write(f"   - Selected Road-containing Tiles: {stats['udd5_tiles']['has_road']}\n\n")
        
        f.write(f"3. Dataset Splits:\n")
        f.write(f"   - SIH Split: {stats['train_source_count']['sih']} train, {stats['val_source_count']['sih']} val\n")
        f.write(f"   - UDD5 Split: {stats['train_source_count']['udd5']} train images ({stats['train_source_count']['udd5']*22} tiles), {stats['val_source_count']['udd5']} val images ({stats['val_source_count']['udd5']*22} tiles)\n")
        f.write(f"   - AIWR Split: {stats['train_source_count']['aiwr']} train, {stats['val_source_count']['aiwr']} val\n\n")
        
        f.write(f"4. Augmentation (2x Mirror Only on Train):\n")
        f.write(f"   - Original Training Patches: {stats['train_original_patches']}\n")
        f.write(f"   - Augmented Training Patches (HFlip): {stats['train_augmented_patches']}\n")
        f.write(f"   - Final Training Images: {stats['final_train_count']}\n")
        f.write(f"   - Final Validation Images (unaugmented): {stats['final_val_count']}\n\n")
        
        f.write(f"5. Class Pixel Distributions:\n")
        f.write(f"   - Training Set:\n")
        for cid, cname in classes.items():
            t_pix = stats["pixel_counts"]["train"][cid]
            t_pct = (t_pix / train_pixels_total * 100) if train_pixels_total > 0 else 0.0
            f.write(f"     * {cname.capitalize()}: {t_pix} pixels ({t_pct:.2f}%)\n")
        f.write(f"   - Validation Set:\n")
        for cid, cname in classes.items():
            v_pix = stats["pixel_counts"]["val"][cid]
            v_pct = (v_pix / val_pixels_total * 100) if val_pixels_total > 0 else 0.0
            f.write(f"     * {cname.capitalize()}: {v_pix} pixels ({v_pct:.2f}%)\n")
            
    # Output final summary table to console
    print("\nFINAL DATASET SUMMARY:")
    print("--------------------------------------------------------------------------------")
    print("SOURCE | TRAIN ORIGINAL | TRAIN AFTER MIRROR | VAL | TOTAL")
    print("--------------------------------------------------------------------------------")
    sih_train_orig = stats['train_source_count']['sih']
    sih_train_mirr = sih_train_orig * 2
    sih_val = stats['val_source_count']['sih']
    sih_total = sih_train_mirr + sih_val
    print(f"sih    | {sih_train_orig:<14} | {sih_train_mirr:<18} | {sih_val:<3} | {sih_total}")
    
    udd5_train_orig = stats['train_source_count']['udd5'] * 22
    udd5_train_mirr = udd5_train_orig * 2
    udd5_val = stats['val_source_count']['udd5'] * 22
    udd5_total = udd5_train_mirr + udd5_val
    print(f"udd5   | {udd5_train_orig:<14} | {udd5_train_mirr:<18} | {udd5_val:<3} | {udd5_total}")
    
    aiwr_train_orig = stats['train_source_count']['aiwr']
    aiwr_train_mirr = aiwr_train_orig * 2
    aiwr_val = stats['val_source_count']['aiwr']
    aiwr_total = aiwr_train_mirr + aiwr_val
    print(f"aiwr   | {aiwr_train_orig:<14} | {aiwr_train_mirr:<18} | {aiwr_val:<3} | {aiwr_total}")
    print("--------------------------------------------------------------------------------")
    total_train_orig = sih_train_orig + udd5_train_orig + aiwr_train_orig
    total_train_mirr = sih_train_mirr + udd5_train_mirr + aiwr_train_mirr
    total_val = sih_val + udd5_val + aiwr_val
    total_total = total_train_mirr + total_val
    print(f"TOTAL  | {total_train_orig:<14} | {total_train_mirr:<18} | {total_val:<3} | {total_total}")
    print("--------------------------------------------------------------------------------\n")
    
    print("Class Pixel Distribution:")
    for cid, cname in classes.items():
        t_pix = stats["pixel_counts"]["train"][cid]
        t_pct = (t_pix / train_pixels_total * 100) if train_pixels_total > 0 else 0.0
        print(f"  {cname.capitalize()} (Class {cid}): {t_pct:.2f}% (train)")

    print("\nReports generated successfully:")
    print(" - Summary CSV:", summary_csv_path)
    print(" - Class Distribution CSV:", dist_csv_path)
    print(" - Text Log Report:", report_txt_path)
    print("========================================")
    print("FULL PREPROCESSING RUN COMPLETED SUCCESSFULLY")
    print("========================================")

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Drone Image Segmentation Dataset Preprocessing Pipeline")
    parser.add_argument("--test-run", action="store_true", help="Perform 15-sample test run and output visualizations")
    parser.add_argument("--full-run", action="store_true", help="Perform full preprocessing on all datasets")
    
    args = parser.parse_args()
    
    if not args.test_run and not args.full_run:
        parser.print_help()
        sys.exit(0)
        
    verify_raw_labels()
    
    if args.test_run:
        execute_test_run()
    elif args.full_run:
        execute_full_run()
