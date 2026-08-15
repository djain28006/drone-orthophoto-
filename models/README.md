# Model Weights

The trained model weights are **intentionally excluded** from this repository.

## Why are they excluded?

The best checkpoint (`best_model.pth`) is approximately **463 MB**, which exceeds
GitHub's 100 MB single-file limit and would make the repository impractical to clone.
Model weights are also generated artefacts that change between training runs; the
source code is the authoritative asset.

## What is the best checkpoint?

| Property | Value |
|---|---|
| Architecture | DeepLabV3 + ResNet-50 |
| Number of classes | 4 (Background, Building, Road, Water) |
| Inference resolution | 384 × 384 |
| Training epoch | **29** |
| Validation mIoU | **84.58%** |
| Validation Pixel Accuracy | **95.83%** |
| File name | `best_model.pth` |
| File size | ≈ 463 MB |

## Expected directory structure

After obtaining the weights, place them **exactly** here:

```
models/
└── deeplabv3_results/
    └── checkpoints/
        └── best_model.pth   ← place the file here
```

The backend reads the checkpoint from:

```
models/deeplabv3_results/checkpoints/best_model.pth
```

This path is configured in [`backend/config.py`](../backend/config.py).

## How to obtain the weights

> **Model weights must be obtained separately and placed at the path above.**

No public download URL exists at this time. Contact the repository owner to
request access to the checkpoint, or retrain from scratch using the training
script (see the main [`README.md`](../README.md#training)).

## How to verify the checkpoint is in place

```bash
# Check the file exists and is approximately the right size
python - <<'EOF'
import os, sys
path = os.path.join("models", "deeplabv3_results", "checkpoints", "best_model.pth")
if os.path.exists(path):
    size_mb = os.path.getsize(path) / (1024 ** 2)
    print(f"OK  {path}  ({size_mb:.0f} MB)")
else:
    print(f"MISSING  {path}")
    sys.exit(1)
EOF
```

## What happens if the checkpoint is missing?

The backend server will still start but will log a clear, actionable error:

```
╔══════════════════════════════════════════════════════════════════╗
║          MODEL CHECKPOINT NOT FOUND — ACTION REQUIRED           ║
╠══════════════════════════════════════════════════════════════════╣
║  Expected path: ...models/deeplabv3_results/checkpoints/best_model.pth
║  The trained model weights (~463 MB) are NOT included in the    ║
║  repository because of their size.                              ║
║                                                                 ║
║  To run the application you must:                               ║
║    1. Obtain  best_model.pth  separately.                       ║
║    2. Place it at the path shown above.                         ║
║    3. Restart the backend server.                               ║
║                                                                 ║
║  See  models/README.md  for full instructions.                  ║
╚══════════════════════════════════════════════════════════════════╝
```

Any `/api/predict` request made while the checkpoint is missing will return
HTTP 404 with the same information.
