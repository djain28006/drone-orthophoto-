# DrishtiAI — Drone Orthophoto Semantic Segmentation & Geospatial Feature Extraction

> End-to-end deep-learning pipeline that segments drone orthophotos into semantic classes — Buildings, Roads, Water, and Background — then converts high-resolution segmentation masks into interactive vector polygon overlays for geospatial analysis.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange?logo=pytorch)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?logo=opencv)

---

## Project Overview

Drone aerial photography produces high-resolution orthophotos that contain rich
geospatial information — but extracting actionable features (building footprints,
road networks, water bodies) from raw imagery is a manual, time-consuming process.

**DrishtiAI** automates this extraction using a fully trained semantic segmentation
model.  Given a drone orthophoto, the system:

1. Splits the image into overlapping tiles to handle arbitrary resolutions.
2. Runs each tile through a **DeepLabV3 + ResNet-50** model trained on
   aerial imagery with 4 semantic classes.
3. Stitches the per-tile probability maps back to the original resolution.
4. Applies class-specific morphological post-processing to refine the masks.
5. Extracts precise vector polygon boundaries using OpenCV contours.
6. Serves results through a **FastAPI** backend to an interactive
   **React + SVG** web front-end.

---

## Why This Project

| Domain | Value |
|---|---|
| Urban planning | Automatic building-footprint extraction from drone surveys |
| Infrastructure | Road network mapping without manual GIS digitisation |
| Disaster response | Rapid water-body and inundation mapping |
| Land-use analysis | Automated land-cover classification at orthophoto scale |
| GIS workflows | Polygon output ready for downstream spatial analysis |

---

## Key Features

- **4-class semantic segmentation** — Background / Building / Road / Water
- **DeepLabV3 + ResNet-50 backbone** trained from scratch on drone imagery
- **GPU inference** via PyTorch CUDA (falls back to CPU automatically)
- **Tiled inference** — handles images larger than the 384 × 384 training resolution
  without quality loss from naive downscaling
- **Probability-map stitching** — overlapping tiles are averaged in probability
  space for smooth, artefact-free boundaries
- **Polygon extraction** — `cv2.findContours` + `approxPolyDP` converts masks to
  accurate vector polygons in original image coordinates
- **Class-specific post-processing** — morphological cleanup per class
- **FastAPI inference backend** with documented REST endpoints
- **React + SVG interactive front-end** — Overlay mode, Polygon mode, class
  filtering, and confidence map visualisation
- **Pixel-perfect SVG alignment** — verified at 0.0000 px offset across multiple
  viewport sizes using automated DOM measurement

---

## System Architecture

```mermaid
graph TD
    A[Drone Orthophoto] --> B[Image Upload]
    B --> C{Image Resolution}
    C -->|Larger images| D[512 × 512 Tiling\nwith 256 px overlap]
    C -->|Small images| E[Single-pass resize\nto 384 × 384]
    D --> F[Per-tile Resize\n384 × 384]
    E --> F
    F --> G[ImageNet Normalisation]
    G --> H[DeepLabV3 + ResNet-50\n4-class segmentation]
    H --> I[Softmax Probability Maps]
    I --> J[Probability Map Stitching\nto original resolution]
    J --> K[Confidence-Aware Argmax\nthreshold = 0.40]
    K --> L[Class-specific\nMorphological Cleanup]
    L --> M[Connected Components]
    M --> N[cv2.findContours\n+ approxPolyDP]
    N --> O[Vector Polygons\nin original coordinates]
    O --> P[FastAPI /api/predict]
    P --> Q[React + SVG Frontend]
    Q --> R[Overlay Visualisation]
    Q --> S[Interactive Polygon Mode]
```

---

## Model

| Property | Value |
|---|---|
| Architecture | DeepLabV3 |
| Backbone | ResNet-50 |
| Number of classes | 4 |
| Input channels | 3 (RGB) |
| Normalisation | ImageNet mean/std |
| Inference resolution | 384 × 384 |
| Tile size (large images) | 512 × 512 with 256 px overlap |
| Auxiliary loss | Yes (aux_loss=True during training) |

### Why tiled inference?

The model was trained on ~512 × 512 source tiles resized to 384 × 384.
Resizing a 1024 × 1024 orthophoto directly to 384 × 384 loses ~7× spatial
detail, causing severe degradation in road width accuracy and building-edge
sharpness.  Tiled inference preserves the correct spatial scale that the
model expects.

---

## Class Definitions

| Class ID | Name | Colour | Description |
|---|---|---|---|
| 0 | Background | Black `#000000` | Sky, vegetation, bare soil, unlabelled |
| 1 | Building | Red `#FF0000` | Building rooftops and footprints |
| 2 | Road | Green `#00FF00` | Paved road networks |
| 3 | Water | Blue `#0000FF` | Rivers, ponds, canals |

---

## Results

These are empirical results from the **held-out validation split** using the
best checkpoint (Epoch 29).  They are not generalisation guarantees on unseen
geographic regions.

| Metric | Value |
|---|---|
| **Pixel Accuracy** | **95.8313%** |
| **Mean IoU (mIoU)** | **84.5772%** |
| **Mean Dice** | **91.4545%** |

### Class-wise Metrics

| Class | IoU | Dice | Precision | Recall |
|---|---|---|---|---|
| Background | 87.07% | 93.09% | 94.27% | 91.94% |
| **Building** | **95.96%** | **97.94%** | **97.44%** | **98.44%** |
| Road | 79.79% | 88.76% | 88.72% | 88.80% |
| Water | 75.49% | 86.03% | 85.02% | 87.06% |

### Why mIoU matters

Pixel accuracy is misleading for spatially imbalanced classes: a model that
predicts everything as Background on an image with 5% roads still achieves
95% pixel accuracy.  **Mean IoU** (Jaccard Index) measures the overlap between
prediction and ground truth *per class* and averages them, making it robust to
class imbalance — the standard metric for semantic segmentation benchmarks
(Pascal VOC, Cityscapes, ADE20K).

---

## Polygon Extraction Pipeline

Segmentation masks are converted to accurate vector polygon boundaries:

```
Raw DeepLabV3 argmax mask
        ↓
Confidence gate (threshold 0.40 — see note below)
        ↓
Class-specific morphological cleanup (cv2.MORPH_OPEN)
        ↓
Connected components (cv2.connectedComponentsWithStats)
        ↓
Contour extraction (cv2.findContours, RETR_EXTERNAL)
        ↓
Polygon simplification (cv2.approxPolyDP, ε = 0.001 × perimeter)
        ↓
Vector polygons in original image pixel coordinates
```

> **Confidence gate note:** The production pipeline uses a per-class confidence
> threshold of 0.40.  Forensic analysis showed that a previous threshold of 0.72
> incorrectly discarded ≈68% of valid building pixels, fragmenting rooftop masks
> into broken patches.  The 0.40 threshold was verified to preserve the raw
> argmax segmentation (raw-mask ↔ polygon IoU ≈ 99% for most buildings).

---

## Web Application

The React front-end provides:

- **Image upload** — drag-and-drop or file picker
- **Run AI Analysis** — single-click inference trigger
- **Overlay mode** — colour-coded segmentation blended over the original photo
- **Polygon mode** — vector polygon boundaries drawn as SVG paths
- **Class filtering** — toggle Buildings / Roads / Water independently
- **Confidence map** — per-pixel confidence heatmap visualisation
- **Interactive polygon selection** — click a polygon to highlight it and see its
  class, area, and confidence
- **Pixel-perfect alignment** — SVG viewBox matches the rendered image exactly;
  verified at 0.0000 px DOM offset across 1400×900, 1024×768, and 1920×1080

---

## API Reference

Base URL: `http://localhost:8000`

Interactive docs: `http://localhost:8000/docs`

### Endpoints

| Method | Route | Description |
|---|---|---|
| `GET` | `/api/health` | Health check — returns `{"status": "healthy"}` |
| `GET` | `/api/model` | Model info, class names, and official validation metrics |
| `POST` | `/api/predict` | Upload an image and run full inference pipeline |
| `GET` | `/api/results/{pred_id}` | Retrieve previously computed results by ID |
| `GET` | `/api/results/{pred_id}/original` | Serve the original uploaded image |
| `GET` | `/api/results/{pred_id}/mask` | Serve the raw argmax mask |
| `GET` | `/api/results/{pred_id}/colored` | Serve the colour-coded segmentation mask |
| `GET` | `/api/results/{pred_id}/overlay` | Serve the blended overlay image |
| `GET` | `/api/results/{pred_id}/conf` | Serve the confidence heatmap |

#### POST `/api/predict` — Request

```
Content-Type: multipart/form-data
file:     <image file>   # PNG, JPG, JPEG; max 20 MB
min_area: <int>          # optional; minimum polygon area in pixels (default: 50)
```

#### POST `/api/predict` — Response (JSON)

```json
{
  "id": "820c4783-...",
  "regions": {
    "buildings": 38,
    "roads": 8,
    "water_bodies": 1
  },
  "coverage": {
    "Background": { "pixels": 785595, "percentage": 74.92 },
    "Building":   { "pixels": 169530, "percentage": 16.17 },
    "Road":       { "pixels": 11346,  "percentage": 1.08 },
    "Water":      { "pixels": 82105,  "percentage": 7.83 }
  },
  "polygons": {
    "Building": [ { "id": "...", "points": [[x,y], ...], "area": 12163, ... } ],
    "Road":     [ ... ],
    "Water":    [ ... ]
  },
  "processing_time_seconds": 9.4
}
```

---

## Project Structure

```
drone-orthophoto-/
├── backend/                        # FastAPI inference server
│   ├── main.py                     # App entrypoint, lifespan, CORS
│   ├── config.py                   # Settings, class map, official metrics
│   ├── routes/
│   │   ├── health.py               # GET /api/health
│   │   ├── model.py                # GET /api/model
│   │   └── prediction.py           # POST /api/predict + result endpoints
│   ├── schemas/
│   │   ├── model.py                # Pydantic model info schema
│   │   └── prediction.py           # Pydantic prediction response schema
│   └── services/
│       ├── model_service.py        # Singleton — loads DeepLabV3 checkpoint
│       └── inference_service.py    # Tiled inference, stitching, polygon extraction
│
├── frontend/                       # React + Vite + TailwindCSS web application
│   ├── src/
│   │   ├── App.tsx                 # Main application component
│   │   ├── index.css               # Global styles
│   │   └── main.tsx                # React entry point
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts
│   └── tsconfig.json
│
├── models/
│   ├── README.md                   # Weight download / placement instructions
│   └── deeplabv3_results/
│       └── checkpoints/
│           └── best_model.pth      # NOT in Git — obtain separately (~463 MB)
│
├── train_deeplabv3.py              # Full training script
├── evaluate_deeplabv3.py           # Evaluation / metrics script
├── quick_best_model_metrics.py     # Fast metrics on best checkpoint
├── predict.py                      # Standalone single-image inference CLI
├── preprocess.py                   # Dataset preprocessing / augmentation
├── convert_aiwr.py                 # AIWR dataset format converter
├── convert_udd5.py                 # UDD5 dataset format converter
├── benchmark_deeplabv3.py          # Inference throughput benchmarking
├── requirements.txt
└── README.md
```

---

## Installation

### Prerequisites

- Python 3.10 or later
- Node.js 18 or later
- (Optional) CUDA-capable GPU for fast inference

### 1 — Clone the repository

```bash
git clone https://github.com/djain28006/drone-orthophoto-.git
cd drone-orthophoto-
```

### 2 — Create and activate a Python virtual environment

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3 — Install Python dependencies

```bash
pip install -r requirements.txt
```

> **GPU users:** install the matching CUDA build of PyTorch first by following
> the official guide at https://pytorch.org/get-started/locally/ before running
> the command above.

### 4 — Install frontend dependencies

```bash
cd frontend
npm install
cd ..
```

---

## Model Setup

The best checkpoint (~463 MB) is **not included** in this repository.
See [`models/README.md`](models/README.md) for full instructions.

Place the checkpoint at:

```
models/
└── deeplabv3_results/
    └── checkpoints/
        └── best_model.pth
```

**Verify the file is in place:**

```bash
python -c "
import os, sys
p = os.path.join('models','deeplabv3_results','checkpoints','best_model.pth')
print('OK —', p, f'({os.path.getsize(p)/1e6:.0f} MB)') if os.path.exists(p) else (print('MISSING:', p), sys.exit(1))
"
```

---

## Running the Application

### Start the backend

```bash
uvicorn backend.main:app --reload
```

The API will be available at `http://localhost:8000`.
Interactive docs: `http://localhost:8000/docs`

### Start the frontend

```bash
cd frontend
npm run dev
```

The web application will be available at `http://localhost:5173`.

### Usage

1. Open `http://localhost:5173` in your browser.
2. Click **Upload Image** and select a drone orthophoto (PNG / JPG, ≤ 20 MB).
3. Click **Run AI Analysis**.
4. Explore the segmentation results in **Overlay** or **Polygon** mode.

---

## Training

If you have the dataset and want to retrain from scratch:

### Dataset preparation

Place the combined dataset at:

```
datasets/FINAL_SIH_DATASET/
├── images/          # RGB orthophoto tiles (.png)
└── labels/          # Segmentation label maps (.png, single-channel uint8)
```

Label pixel values must match the class IDs:

| Pixel value | Class |
|---|---|
| 0 | Background |
| 1 | Building |
| 2 | Road |
| 3 | Water |

### Convert source datasets (if starting from raw data)

```bash
python convert_aiwr.py    # AIWR water-body dataset
python convert_udd5.py    # UDD5 building/road dataset
```

### Preprocess (tiling, augmentation)

```bash
python preprocess.py
```

### Train

```bash
python train_deeplabv3.py
```

Training produces checkpoints in `models/deeplabv3_results/checkpoints/`.
The best checkpoint by validation mIoU is saved as `best_model.pth`.

---

## Evaluation

Run the full evaluation suite on the validation split:

```bash
python evaluate_deeplabv3.py
```

Quick metrics for the best checkpoint only:

```bash
python quick_best_model_metrics.py
```

---

## Reproducibility

To reproduce inference results without retraining:

1. `pip install -r requirements.txt`
2. Obtain `best_model.pth` and place it at `models/deeplabv3_results/checkpoints/best_model.pth`
3. `uvicorn backend.main:app --reload`
4. `cd frontend && npm run dev`
5. Upload a drone orthophoto via the web UI
6. Inspect segmentation overlay and polygon boundaries

---

## Limitations

- Segmentation quality depends on similarity between the input and the training
  data distribution. Aerial imagery from significantly different geographic regions,
  seasons, or sensor types may produce reduced accuracy.
- Thin or narrow roads (< ~5 m wide at orthophoto scale) can be challenging.
- Water-body boundaries in areas with mixed vegetation/water may be ambiguous.
- The current model is optimised for nadir (top-down) drone imagery; oblique
  perspectives are not supported.
- Model checkpoint is intentionally distributed separately from the source code.

---

## Future Work

- Larger and more geographically diverse training dataset
- GeoJSON / Shapefile export for direct GIS integration
- Georeferenced polygon output with real-world coordinates
- ONNX / TensorRT optimisation for edge deployment
- Uncertainty estimation per polygon
- Orthomosaic-scale streaming inference
- Automated area and perimeter measurements in ground units

---

## License

Source code is provided for academic and research purposes.
See [LICENSE](LICENSE) for details.
