import os
import sys
import json
import csv
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATIONS
# ============================================================
DEST_ROOT = r"C:\DRONE PROJECT\datasets\FINAL_SIH_DATASET"
RESULTS_DIR = r"C:\DRONE PROJECT\models\deeplabv3_results"

# Visualization Colors
# Background (0) = RED, Building (1) = BLACK, Road (2) = GREEN, Water (3) = BLUE
COLOR_MAP = {
    0: (255, 0, 0),    # RED
    1: (0, 0, 0),      # BLACK
    2: (0, 255, 0),    # GREEN
    3: (0, 0, 255),    # BLUE
}

def colorize_mask(mask_arr):
    h, w = mask_arr.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)
    for val, color in COLOR_MAP.items():
        colored[mask_arr == val] = color
    return Image.fromarray(colored)

# Reuse metrics and dataset from train script
from train_deeplabv3 import DroneDataset, ConfusionMatrix, compute_boundary_iou, compute_boundary_f1

def evaluate_model(model_path):
    print("========================================")
    print("STARTING MODEL EVALUATION...")
    print("========================================")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    from train_deeplabv3 import get_deeplabv3_model
    model = get_deeplabv3_model(num_classes=4, pretrained=True).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint.get('config', {}) if isinstance(checkpoint, dict) else {}
    resolution = config.get('resolution', 384)
    print(f"Loaded model config. Validation resolution is set to {resolution}x{resolution}.")
    
    if 'model_state' in checkpoint:
        model.load_state_dict(checkpoint['model_state'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    
    # Load validation dataset
    val_img_dir = os.path.join(DEST_ROOT, "val", "images")
    val_lbl_dir = os.path.join(DEST_ROOT, "val", "labels")
    
    val_dataset = DroneDataset(val_img_dir, val_lbl_dir, resolution=resolution)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=4, shuffle=False)
    
    conf_matrix = ConfusionMatrix(num_classes=4)
    conf_matrix.reset()
    
    boundary_ious = {1: [], 2: [], 3: []}
    boundary_f1s = {1: [], 2: [], 3: []}
    
    inference_times = []
    
    print(f"Running validation on {len(val_dataset)} images...")
    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)
            
            # Measure inference time per batch
            start_time = time.perf_counter()
            outputs = model(imgs)['out']
            end_time = time.perf_counter()
            
            batch_time = (end_time - start_time) * 1000 / imgs.size(0)
            inference_times.extend([batch_time] * imgs.size(0))
            
            preds = torch.argmax(outputs, dim=1)
            
            # Update confusion matrix
            conf_matrix.update(masks.cpu().numpy(), preds.cpu().numpy())
            
            # Compute boundary metrics for classes 1, 2, 3
            for class_id in [1, 2, 3]:
                biou = compute_boundary_iou(preds, masks, class_id)
                bf1 = compute_boundary_f1(preds, masks, class_id)
                boundary_ious[class_id].append(biou)
                boundary_f1s[class_id].append(bf1)
                
    # Calculate overall results
    metrics = conf_matrix.compute()
    
    avg_boundary_iou = np.mean([np.mean(boundary_ious[c]) for c in [1, 2, 3]])
    avg_boundary_f1 = np.mean([np.mean(boundary_f1s[c]) for c in [1, 2, 3]])
    
    avg_inference = np.mean(inference_times)
    median_inference = np.median(inference_times)
    fps = 1000.0 / avg_inference if avg_inference > 0 else 0
    
    # Save visual prediction samples (first 20 images)
    print("\nGenerating visual predictions check (20 validation samples)...")
    pred_dir = os.path.join(RESULTS_DIR, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    
    # Reload validation raw images for qualitative visualizations
    img_transform_raw = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor()
    ])
    
    for i in range(min(20, len(val_dataset))):
        filename = val_dataset.filenames[i]
        stem = os.path.splitext(filename)[0]
        
        img_path = os.path.join(val_img_dir, filename)
        lbl_path = os.path.join(val_lbl_dir, filename)
        
        raw_img = Image.open(img_path).convert("RGB")
        raw_lbl = Image.open(lbl_path)
        
        # Inference
        img_tensor = val_dataset.img_transform(raw_img).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(img_tensor)['out']
        pred_mask = torch.argmax(output, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        
        # Colorize masks
        raw_img_resized = raw_img.resize((resolution, resolution))
        gt_resized_lbl = raw_lbl.resize((resolution, resolution), Image.Resampling.NEAREST)
        gt_colored = colorize_mask(np.array(gt_resized_lbl))
        pred_colored = colorize_mask(pred_mask)
        
        # Overlays
        gt_overlay = Image.blend(raw_img_resized, gt_colored, alpha=0.4)
        pred_overlay = Image.blend(raw_img_resized, pred_colored, alpha=0.4)
        
        # Plot side by side
        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        axes[0].imshow(raw_img_resized)
        axes[0].set_title("Original RGB")
        axes[0].axis('off')
        
        axes[1].imshow(gt_colored)
        axes[1].set_title("GT Mask")
        axes[1].axis('off')
        
        axes[2].imshow(pred_colored)
        axes[2].set_title("Predicted Mask")
        axes[2].axis('off')
        
        axes[3].imshow(gt_overlay)
        axes[3].set_title("GT Overlay")
        axes[3].axis('off')
        
        axes[4].imshow(pred_overlay)
        axes[4].set_title("Prediction Overlay")
        axes[4].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(pred_dir, f"val_{stem}_comparison.png"), dpi=100)
        plt.close()
        
    # Parameter count
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**2
    vram_alloc = torch.cuda.memory_allocated(device) / 1024**3 if torch.cuda.is_available() else 0
    
    # Print PPT friendly summary
    best_epoch = checkpoint.get('epoch', 0) if isinstance(checkpoint, dict) else 0
    best_miou = checkpoint.get('best_mIoU', metrics['mean_iou']) if isinstance(checkpoint, dict) else metrics['mean_iou']
    
    report_text = f"""========================================================
DEEPLABV3 FINAL PERFORMANCE
========================================================

Pixel Accuracy       : {metrics['pixel_accuracy']*100:.2f} %
Mean IoU             : {metrics['mean_iou']*100:.2f} %
Mean Dice            : {metrics['mean_dice']*100:.2f} %
Mean Boundary IoU    : {avg_boundary_iou*100:.2f} %

Precision            : {np.mean(metrics['precision'])*100:.2f} %
Recall               : {np.mean(metrics['recall'])*100:.2f} %
F1/Dice              : {metrics['mean_dice']*100:.2f} %

--------------------------------------------------------
PER-CLASS PERFORMANCE
--------------------------------------------------------

                    IoU       Dice      Precision    Recall

Background          {metrics['iou'][0]*100:.1f}%     {metrics['dice'][0]*100:.1f}%       {metrics['precision'][0]*100:.1f}%       {metrics['recall'][0]*100:.1f}%
Building            {metrics['iou'][1]*100:.1f}%     {metrics['dice'][1]*100:.1f}%       {metrics['precision'][1]*100:.1f}%       {metrics['recall'][1]*100:.1f}%
Road                {metrics['iou'][2]*100:.1f}%     {metrics['dice'][2]*100:.1f}%       {metrics['precision'][2]*100:.1f}%       {metrics['recall'][2]*100:.1f}%
Water               {metrics['iou'][3]*100:.1f}%     {metrics['dice'][3]*100:.1f}%       {metrics['precision'][3]*100:.1f}%       {metrics['recall'][3]*100:.1f}%

--------------------------------------------------------

Inference Time      : {avg_inference:.2f} ms/image
FPS                 : {fps:.2f}
Parameters          : {param_count:.2f} M
Peak GPU Memory     : {vram_alloc:.2f} GB

Best Epoch          : {best_epoch}
Best Validation mIoU: {best_miou*100:.2f} %

========================================================
"""
    print(report_text)
    
    # Save Report folders
    reports_dir = os.path.join(RESULTS_DIR, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    
    # 1. final_report.txt
    with open(os.path.join(reports_dir, "final_report.txt"), "w") as f:
        f.write(report_text)
        
    # 2. confusion_matrix.csv
    with open(os.path.join(reports_dir, "confusion_matrix.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["", "Pred Background", "Pred Building", "Pred Road", "Pred Water"])
        classes = ["Background", "Building", "Road", "Water"]
        for idx, row in enumerate(metrics['matrix']):
            writer.writerow([classes[idx]] + list(row))
            
    # 3. class_metrics.csv
    with open(os.path.join(reports_dir, "class_metrics.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Class Name", "IoU", "Dice", "Precision", "Recall"])
        for idx, cname in enumerate(classes):
            writer.writerow([
                cname,
                f"{metrics['iou'][idx]*100:.2f}%",
                f"{metrics['dice'][idx]*100:.2f}%",
                f"{metrics['precision'][idx]*100:.2f}%",
                f"{metrics['recall'][idx]*100:.2f}%"
            ])
            
    # 4. final_metrics.json
    final_metrics = {
        "pixel_accuracy": metrics['pixel_accuracy'],
        "mean_iou": metrics['mean_iou'],
        "mean_dice": metrics['mean_dice'],
        "mean_boundary_iou": avg_boundary_iou,
        "mean_boundary_f1": avg_boundary_f1,
        "per_class_iou": metrics['iou'].tolist(),
        "per_class_dice": metrics['dice'].tolist(),
        "inference_ms_per_image": avg_inference,
        "fps": fps,
        "parameter_count_m": param_count,
        "model_size_mb": model_size_mb,
        "peak_vram_gb": vram_alloc,
        "best_epoch": best_epoch
    }
    with open(os.path.join(reports_dir, "final_metrics.json"), "w") as f:
        json.dump(final_metrics, f, indent=4)
        
    # 5. FINAL_MODEL_PERFORMANCE.md (PPT Friendly MD)
    md_content = f"""# DeepLabV3 Final Model Performance Summary

This document presents a slide-ready final performance summary of the Model 1 drone segmentation model.

## Core Metrics Table

| Metric | Achieved Value | Target Value | Status |
| :--- | :--- | :--- | :--- |
| **Pixel Accuracy** | {metrics['pixel_accuracy']*100:.2f}% | $\ge 95.00\%$ | {'Target Met' if metrics['pixel_accuracy']>=0.95 else 'Target Missed'} |
| **Mean IoU** | {metrics['mean_iou']*100:.2f}% | $\ge 75.00\%$ | {'Target Met' if metrics['mean_iou']>=0.75 else 'Target Missed'} |
| **Mean Dice** | {metrics['mean_dice']*100:.2f}% | $\ge 85.00\%$ | {'Target Met' if metrics['mean_dice']>=0.85 else 'Target Missed'} |
| **Mean Boundary IoU** | {avg_boundary_iou*100:.2f}% | N/A | Calculated |

## Per-Class Metric Details

| Class Name | IoU | Dice / F1 | Precision | Recall |
| :--- | :--- | :--- | :--- | :--- |
| **Background (Class 0)** | {metrics['iou'][0]*100:.2f}% | {metrics['dice'][0]*100:.2f}% | {metrics['precision'][0]*100:.2f}% | {metrics['recall'][0]*100:.2f}% |
| **Building (Class 1)** | {metrics['iou'][1]*100:.2f}% | {metrics['dice'][1]*100:.2f}% | {metrics['precision'][1]*100:.2f}% | {metrics['recall'][1]*100:.2f}% |
| **Road (Class 2)** | {metrics['iou'][2]*100:.2f}% | {metrics['dice'][2]*100:.2f}% | {metrics['precision'][2]*100:.2f}% | {metrics['recall'][2]*100:.2f}% |
| **Water (Class 3)** | {metrics['iou'][3]*100:.2f}% | {metrics['dice'][3]*100:.2f}% | {metrics['precision'][3]*100:.2f}% | {metrics['recall'][3]*100:.2f}% |

## Inference Performance (RTX 3050 Laptop GPU)
*   **Average Latency**: {avg_inference:.2f} ms/image
*   **Median Latency**: {median_inference:.2f} ms/image
*   **Throughput (FPS)**: {fps:.2f}
*   **Model Parameters**: {param_count:.2f} Million
*   **Peak VRAM footprint**: {vram_alloc:.2f} GB
*   **Best Training Epoch**: {best_epoch}
"""
    with open(os.path.join(RESULTS_DIR, "FINAL_MODEL_PERFORMANCE.md"), "w") as f:
        f.write(md_content)
        
    print("Evaluation reports and overlays generated successfully under:")
    print(" - Visual checks:", pred_dir)
    print(" - CSV / MD metrics reports:", RESULTS_DIR)
    
if __name__ == "__main__":
    import time
    model_path = os.path.join(RESULTS_DIR, "checkpoints", "best_model.pth")
    if os.path.exists(model_path):
        evaluate_model(model_path)
    else:
        # Fallback to loading best_model.pth directly in results dir
        direct_path = os.path.join(RESULTS_DIR, "best_model.pth")
        if os.path.exists(direct_path):
            evaluate_model(direct_path)
        else:
            print(f"ERROR: Model checkpoint not found at {model_path}")
            sys.exit(1)
