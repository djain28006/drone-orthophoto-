import os
import sys
import torch
import torchvision
from backend.config import settings


class ModelService:
    """
    Singleton that owns the DeepLabV3+ResNet-50 model instance.

    The model is loaded exactly once during FastAPI startup (lifespan).
    If the checkpoint file is missing a clear, actionable error is raised
    so users know exactly which file to obtain and where to place it.
    """

    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super().__new__(cls, *args, **kwargs)
            cls._instance.model = None
            cls._instance.device = None
            cls._instance.resolution = 384
        return cls._instance

    def load_model(self):
        """Load the DeepLabV3 checkpoint. Raises a descriptive error if missing."""
        if self.model is not None:
            return  # already loaded — skip

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"ModelService: Loading model on device {self.device}...", flush=True)

        checkpoint_path = settings.CHECKPOINT_PATH

        # Check canonical path first, then the top-level results dir as a fallback.
        if not os.path.exists(checkpoint_path):
            fallback = os.path.join(settings.RESULTS_DIR, "best_model.pth")
            if os.path.exists(fallback):
                checkpoint_path = fallback
            else:
                # -------------------------------------------------------
                # Professional, actionable error message for missing weights
                # -------------------------------------------------------
                msg = (
                    "\n"
                    "╔══════════════════════════════════════════════════════════════════╗\n"
                    "║          MODEL CHECKPOINT NOT FOUND — ACTION REQUIRED           ║\n"
                    "╠══════════════════════════════════════════════════════════════════╣\n"
                    f"║  Expected path:                                                  \n"
                    f"║    {checkpoint_path}\n"
                    "║                                                                  ║\n"
                    "║  The trained model weights (~463 MB) are NOT included in the     ║\n"
                    "║  repository because of their size.                               ║\n"
                    "║                                                                  ║\n"
                    "║  To run the application you must:                                ║\n"
                    "║    1. Obtain  best_model.pth  separately.                        ║\n"
                    "║    2. Place it at the path shown above.                          ║\n"
                    "║    3. Restart the backend server.                                ║\n"
                    "║                                                                  ║\n"
                    "║  See  models/README.md  for full instructions.                   ║\n"
                    "╚══════════════════════════════════════════════════════════════════╝\n"
                )
                print(msg, file=sys.stderr, flush=True)
                raise FileNotFoundError(msg)

        # Build architecture — must match training configuration exactly
        from torchvision.models.segmentation import deeplabv3_resnet50
        self.model = deeplabv3_resnet50(num_classes=4, weights=None, aux_loss=True)

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if "model_state" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state"])
        else:
            self.model.load_state_dict(checkpoint)

        self.model.to(self.device)
        self.model.eval()

        # Honour resolution stored in checkpoint, default to 384
        if isinstance(checkpoint, dict) and "config" in checkpoint:
            self.resolution = checkpoint["config"].get("resolution", 384)

        epoch = checkpoint.get("epoch", 29) if isinstance(checkpoint, dict) else 29
        print(
            f"ModelService: Loaded checkpoint successfully "
            f"(Epoch {epoch}, resolution {self.resolution}×{self.resolution}).",
            flush=True,
        )


model_service = ModelService()
