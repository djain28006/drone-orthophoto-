import os

# ---------------------------------------------------------------------------
# Base directory: resolve relative to this config file so the project works
# from any location without hard-coded machine-specific paths.
# ---------------------------------------------------------------------------
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Settings:
    # ------------------------------------------------------------------
    # Paths (all relative to project root — no hard-coded machine paths)
    # ------------------------------------------------------------------
    RESULTS_DIR: str = os.path.join(_BASE_DIR, "models", "deeplabv3_results")
    CHECKPOINT_PATH: str = os.path.join(
        _BASE_DIR, "models", "deeplabv3_results", "checkpoints", "best_model.pth"
    )
    DATASET_DIR: str = os.path.join(_BASE_DIR, "datasets", "FINAL_SIH_DATASET")

    # Runtime storage for uploaded images and inference outputs
    BACKEND_DIR: str = os.path.join(_BASE_DIR, "backend")
    UPLOAD_DIR: str = os.path.join(_BASE_DIR, "backend", "uploads")
    OUTPUT_DIR: str = os.path.join(_BASE_DIR, "backend", "outputs")

    # ------------------------------------------------------------------
    # Semantic class definitions
    # Class IDs must match the trained model's output channels exactly.
    # ------------------------------------------------------------------
    CLASS_NAMES = {0: "Background", 1: "Building", 2: "Road", 3: "Water"}
    COLOR_MAP = {
        0: (0, 0, 0),        # BLACK  — Background
        1: (255, 0, 0),      # RED    — Building
        2: (0, 255, 0),      # GREEN  — Road
        3: (0, 0, 255),      # BLUE   — Water
    }

    # ------------------------------------------------------------------
    # Official validation metrics (Epoch 29, best checkpoint)
    # These are empirical results on the held-out validation split.
    # They are NOT generalisation guarantees on unseen data.
    # ------------------------------------------------------------------
    OFFICIAL_METRICS = {
        "best_epoch": 29,
        "best_mIoU": 84.5772,
        "mean_dice": 91.4545,
        "pixel_accuracy": 95.8313,
        "class_wise": {
            "Background": {"iou": 87.0739, "dice": 93.0904, "precision": 94.2700, "recall": 91.9399},
            "Building":   {"iou": 95.9603, "dice": 97.9385, "precision": 97.4402, "recall": 98.4419},
            "Road":       {"iou": 79.7864, "dice": 88.7569, "precision": 88.7179, "recall": 88.7958},
            "Water":      {"iou": 75.4883, "dice": 86.0323, "precision": 85.0244, "recall": 87.0643},
        },
    }


settings = Settings()

# Ensure runtime directories exist on first run
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.OUTPUT_DIR, exist_ok=True)
