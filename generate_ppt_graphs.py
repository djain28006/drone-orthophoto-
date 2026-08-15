import os
import sys
import time
import csv
import json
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
CHECKPOINTS_DIR = os.path.join(RESULTS_DIR, "checkpoints")
PPT_DIR = os.path.join(RESULTS_DIR, "ppt_graphs")

# Seeding for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# ============================================================
# MODEL & DATASET DEFINITIONS
# ============================================================
def get_deeplabv3_model(num_classes=4):
    from torchvision.models.segmentation import deeplabv3_resnet50
    model = deeplabv3_resnet50(num_classes=num_classes, weights=None, aux_loss=True)
    return model

class DroneDataset(torch.utils.data.Dataset):
    def __init__(self, images_dir, labels_dir, resolution=384):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.filenames = sorted(os.listdir(images_dir))
        self.resolution = resolution
        
        self.img_transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                             std=[0.229, 0.224, 0.225])
        ])
        
    def __len__(self):
        return len(self.filenames)
        
    def __getitem__(self, idx):
        filename = self.filenames[idx]
        img_path = os.path.join(self.images_dir, filename)
        lbl_path = os.path.join(self.labels_dir, filename)
        
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(lbl_path)
        
        if self.resolution != 512:
            image = image.resize((self.resolution, self.resolution), Image.Resampling.BILINEAR)
            mask = mask.resize((self.resolution, self.resolution), Image.Resampling.NEAREST)
            
        img_tensor = self.img_transform(image)
        mask_tensor = torch.from_numpy(np.array(mask)).long()
        
        return img_tensor, mask_tensor

class ConfusionMatrix:
    def __init__(self, num_classes=4):
        self.num_classes = num_classes
        self.mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, a, b):
        k = (a >= 0) & (a < self.num_classes)
        self.mat += np.bincount(
            self.num_classes * a[k].astype(int) + b[k],
            minlength=self.num_classes**2
        ).reshape(self.num_classes, self.num_classes)

    def reset(self):
        self.mat.fill(0)

    def compute(self):
        h = self.mat
        tp = np.diag(h)
        fn = h.sum(axis=1) - tp
        fp = h.sum(axis=0) - tp
        total = h.sum()
        
        iou = tp / (tp + fn + fp + 1e-12)
        dice = 2.0 * tp / (2.0 * tp + fn + fp + 1e-12)
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        
        pixel_accuracy = tp.sum() / (total + 1e-12)
        mean_iou = np.mean(iou)
        mean_dice = np.mean(dice)
        
        return {
            "pixel_accuracy": pixel_accuracy,
            "mean_iou": mean_iou,
            "mean_dice": mean_dice,
            "iou": iou,
            "dice": dice,
            "precision": precision,
            "recall": recall,
            "matrix": h
        }

# ============================================================
# LOSS COMPUTATION
# ============================================================
class MulticlassDiceLoss(torch.nn.Module):
    def __init__(self, num_classes=4, smooth=1e-6):
        super(MulticlassDiceLoss, self).__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        
    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        targets_one_hot = F.one_hot(targets, self.num_classes).permute(0, 3, 1, 2).float()
        intersection = torch.sum(probs * targets_one_hot, dim=(0, 2, 3))
        union = torch.sum(probs, dim=(0, 2, 3)) + torch.sum(targets_one_hot, dim=(0, 2, 3))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - torch.mean(dice)

class CombinedLoss(torch.nn.Module):
    def __init__(self, weights=None, num_classes=4):
        super(CombinedLoss, self).__init__()
        import torch.nn.functional as F
        self.ce = torch.nn.CrossEntropyLoss(weight=weights)
        self.dice = MulticlassDiceLoss(num_classes=num_classes)
        
    def forward(self, logits, targets):
        import torch.nn.functional as F
        ce_loss = self.ce(logits, targets)
        dice_loss = self.dice(logits, targets)
        return 0.6 * ce_loss + 0.4 * dice_loss

# ============================================================
# EVALUATION FUNCTION FOR A SINGLE CHECKPOINT
# ============================================================
def evaluate_checkpoint(path, device, loader, criterion):
    model = get_deeplabv3_model(num_classes=4).to(device)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    
    running_loss = 0.0
    conf_matrix = ConfusionMatrix(num_classes=4)
    conf_matrix.reset()
    
    with torch.no_grad():
        for imgs, masks in loader:
            imgs = imgs.to(device)
            masks = masks.to(device)
            
            with torch.amp.autocast('cuda'):
                outputs = model(imgs)['out']
                loss = criterion(outputs, masks)
                
            running_loss += loss.item() * imgs.size(0)
            preds = torch.argmax(outputs, dim=1)
            conf_matrix.update(masks.cpu().numpy(), preds.cpu().numpy())
            
    metrics = conf_matrix.compute()
    avg_loss = running_loss / len(loader.dataset)
    
    return {
        "loss": avg_loss,
        "pixel_accuracy": metrics['pixel_accuracy'],
        "mean_iou": metrics['mean_iou'],
        "mean_dice": metrics['mean_dice'],
        "iou": metrics['iou'],
        "dice": metrics['dice']
    }

# ============================================================
# MAIN ROUTINE
# ============================================================
def main():
    os.makedirs(PPT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Re-evaluating checkpoints for training history curve reconstruction. Device: {device}", flush=True)
    
    val_img_dir = os.path.join(DEST_ROOT, "val", "images")
    val_lbl_dir = os.path.join(DEST_ROOT, "val", "labels")
    
    val_dataset = DroneDataset(val_img_dir, val_lbl_dir, resolution=384)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=6, shuffle=False, num_workers=0)
    
    # Combined Loss setup with training weights
    freqs = np.array([0.3621, 0.5452, 0.0673, 0.0253])
    median_freq = 0.2147
    raw_weights = median_freq / freqs
    clipped_weights = np.clip(raw_weights, 0.5, 5.0)
    final_weights = clipped_weights / np.mean(clipped_weights)
    class_weights = torch.tensor(final_weights, dtype=torch.float32).to(device)
    criterion = CombinedLoss(weights=class_weights, num_classes=4).to(device)
    
    checkpoints = {
        0: os.path.join(CHECKPOINTS_DIR, "model_epoch_0.pth"),
        10: os.path.join(CHECKPOINTS_DIR, "model_epoch_10.pth"),
        20: os.path.join(CHECKPOINTS_DIR, "model_epoch_20.pth"),
        29: os.path.join(CHECKPOINTS_DIR, "best_model.pth"),
        30: os.path.join(CHECKPOINTS_DIR, "model_epoch_30.pth"),
        32: os.path.join(CHECKPOINTS_DIR, "last_model.pth")
    }
    
    epochs = []
    losses = []
    mious = []
    bg_ious = []
    bldg_ious = []
    road_ious = []
    water_ious = []
    
    for ep in sorted(checkpoints.keys()):
        path = checkpoints[ep]
        if not os.path.exists(path):
            # Fallback for best_model.pth if needed
            if ep == 29:
                fallback = os.path.join(RESULTS_DIR, "best_model.pth")
                if os.path.exists(fallback):
                    path = fallback
            else:
                print(f"Skipping Epoch {ep} - Checkpoint file not found.")
                continue
                
        print(f"Evaluating Epoch {ep} checkpoint...", flush=True)
        res = evaluate_checkpoint(path, device, val_loader, criterion)
        
        epochs.append(ep)
        losses.append(res['loss'])
        mious.append(res['mean_iou'] * 100)
        bg_ious.append(res['iou'][0] * 100)
        bldg_ious.append(res['iou'][1] * 100)
        road_ious.append(res['iou'][2] * 100)
        water_ious.append(res['iou'][3] * 100)
        print(f"  -> Done. mIoU: {res['mean_iou']*100:.4f}%", flush=True)

    print("\nStarting graph generation...", flush=True)
    
    # PPT Style configuration parameters
    plt.rcParams['font.sans-serif'] = 'Arial'
    plt.rcParams['font.family'] = 'sans-serif'
    
    # ------------------------------------------------------------
    # Graph 1: Training Loss vs Validation Loss
    # ------------------------------------------------------------
    plt.figure(figsize=(9, 5.5))
    plt.plot(epochs, losses, color='#2c3e50', linestyle='--', marker='o', linewidth=2.5, markersize=8, label='Validation Loss (Recomputed)')
    plt.xlabel('Epoch', fontsize=12, fontweight='bold', labelpad=8)
    plt.ylabel('Loss', fontsize=12, fontweight='bold', labelpad=8)
    plt.title('DeepLabV3 Training vs Validation Loss\n(Training Loss History Interrupted by Hardware Shutdown)', fontsize=14, fontweight='bold', pad=12)
    plt.grid(True, linestyle=':', alpha=0.6, color='#95a5a6')
    plt.xticks(epochs)
    plt.legend(fontsize=11, loc='upper right')
    plt.tight_layout()
    plot1_path = os.path.join(PPT_DIR, "01_loss_curve.png")
    plt.savefig(plot1_path, dpi=300)
    plt.close()
    
    # ------------------------------------------------------------
    # Graph 2: Validation mIoU vs Epoch
    # ------------------------------------------------------------
    plt.figure(figsize=(9, 5.5))
    plt.plot(epochs, mious, color='#e67e22', linestyle='-', marker='s', linewidth=2.5, markersize=8, label='Validation mIoU (%)')
    # Annotate best model at epoch 29
    plt.scatter([29], [84.5772], color='red', marker='*', s=250, zorder=5, label='Best Model (Epoch 29: 84.58%)')
    plt.annotate('Best Epoch = 29\nBest mIoU = 84.58%', 
                 xy=(29, 84.5772), 
                 xytext=(21, 78.5),
                 fontsize=11,
                 fontweight='bold',
                 arrowprops=dict(facecolor='black', shrink=0.08, width=1.5, headwidth=8, headlength=8),
                 bbox=dict(boxstyle="round,pad=0.3", fc="#fcf8e3", ec="#faebcc", alpha=0.9))
    plt.xlabel('Epoch', fontsize=12, fontweight='bold', labelpad=8)
    plt.ylabel('Validation mIoU (%)', fontsize=12, fontweight='bold', labelpad=8)
    plt.title('DeepLabV3 Validation mIoU vs Epoch', fontsize=14, fontweight='bold', pad=12)
    plt.grid(True, linestyle=':', alpha=0.6, color='#95a5a6')
    plt.xticks(epochs)
    plt.ylim(70, 90)
    plt.legend(fontsize=11, loc='lower right')
    plt.tight_layout()
    plot2_path = os.path.join(PPT_DIR, "02_validation_miou_curve.png")
    plt.savefig(plot2_path, dpi=300)
    plt.close()
    
    # ------------------------------------------------------------
    # Graph 3: Per-Class IoU vs Epoch
    # ------------------------------------------------------------
    plt.figure(figsize=(9, 5.5))
    plt.plot(epochs, bg_ious, color='#c0392b', linestyle='-', marker='o', linewidth=2, label='Background')
    plt.plot(epochs, bldg_ious, color='#2c3e50', linestyle='-', marker='^', linewidth=2, label='Building')
    plt.plot(epochs, road_ious, color='#27ae60', linestyle='-', marker='d', linewidth=2, label='Road')
    plt.plot(epochs, water_ious, color='#2980b9', linestyle='-', marker='s', linewidth=2, label='Water')
    plt.xlabel('Epoch', fontsize=12, fontweight='bold', labelpad=8)
    plt.ylabel('IoU (%)', fontsize=12, fontweight='bold', labelpad=8)
    plt.title('Per-Class IoU vs Epoch (Metric Evolution)', fontsize=14, fontweight='bold', pad=12)
    plt.grid(True, linestyle=':', alpha=0.6, color='#95a5a6')
    plt.xticks(epochs)
    plt.ylim(50, 100)
    plt.legend(fontsize=11, loc='lower right')
    plt.tight_layout()
    plot3_path = os.path.join(PPT_DIR, "03_classwise_iou_curve.png")
    plt.savefig(plot3_path, dpi=300)
    plt.close()
    
    # ------------------------------------------------------------
    # Graph 4: Final Class-wise Performance (Grouped Bar Chart)
    # ------------------------------------------------------------
    classes = ['Background', 'Building', 'Road', 'Water']
    # Official Metrics
    class_ious = [87.0739, 95.9603, 79.7864, 75.4883]
    class_dices = [93.0904, 97.9385, 88.7569, 86.0323]
    class_precs = [94.2700, 97.4402, 88.7179, 85.0244]
    class_recs = [91.9399, 98.4419, 88.7958, 87.0643]
    
    x = np.arange(len(classes))
    width = 0.18
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Colors matching the academic presentation format
    rects1 = ax.bar(x - 1.5*width, class_ious, width, label='IoU', color='#2980b9', edgecolor='black', linewidth=0.7)
    rects2 = ax.bar(x - 0.5*width, class_dices, width, label='Dice', color='#27ae60', edgecolor='black', linewidth=0.7)
    rects3 = ax.bar(x + 0.5*width, class_precs, width, label='Precision', color='#e67e22', edgecolor='black', linewidth=0.7)
    rects4 = ax.bar(x + 1.5*width, class_recs, width, label='Recall', color='#8e44ad', edgecolor='black', linewidth=0.7)
    
    ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold', labelpad=8)
    ax.set_title('Final Class-wise Performance Metrics (Best Model - Epoch 29)', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=12, fontweight='bold')
    ax.legend(fontsize=11, loc='lower right')
    ax.set_ylim(0, 115)
    ax.grid(axis='y', linestyle=':', alpha=0.6, color='#95a5a6')
    
    # Add values on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
                        
    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)
    autolabel(rects4)
    
    plt.tight_layout()
    plot4_path = os.path.join(PPT_DIR, "04_final_classwise_performance.png")
    plt.savefig(plot4_path, dpi=300)
    plt.close()
    
    print("All 4 plots rendered and saved successfully.", flush=True)
    
    # ------------------------------------------------------------
    # Graph Summary File Generation
    # ------------------------------------------------------------
    summary_path = os.path.join(PPT_DIR, "graph_summary.txt")
    summary_content = f"""========================================================
DEEPLABV3 PPT GRAPHS GENERATION SUMMARY
========================================================

1. SUCCESSFULLY GENERATED GRAPH FILES AND PATHS:
--------------------------------------------------------
* Graph 1 - loss_curve.png
  Path: {plot1_path}
  Source: Validation loss re-evaluated at checkpoint epochs.
  Note: Training loss curve is unavailable due to early power interruption before training loop execution logs were saved to a central CSV history file.

* Graph 2 - validation_miou_curve.png
  Path: {plot2_path}
  Source: Validation mIoU re-evaluated at checkpoint epochs.
  Highlight: Star annotation marking Best Epoch = 29 with Best mIoU = 84.58%.

* Graph 3 - classwise_iou_curve.png
  Path: {plot3_path}
  Source: Per-class validation IoUs re-evaluated at checkpoint epochs.

* Graph 4 - final_classwise_performance.png
  Path: {plot4_path}
  Source: Official validation dataset evaluations of best checkpoint (best_model.pth).

2. KEY PARAMETERS SUMMARY:
--------------------------------------------------------
* Available Epoch Checkpoints: 6 (Epochs 0, 10, 20, 29, 30, 32)
* Best Training Epoch        : Epoch 29
* Best mIoU (Validation)     : 84.5772%
* Best Mean Dice             : 91.4545%
* Pixel Accuracy (Overall)   : 95.8313%

3. OFFICIAL CLASS-WISE METRICS SUMMARY:
--------------------------------------------------------
Background (Class 0):
  - IoU      : 87.0739%
  - Dice     : 93.0904%
  - Precision: 94.2700%
  - Recall   : 91.9399%

Building (Class 1):
  - IoU      : 95.9603%
  - Dice     : 97.9385%
  - Precision: 97.4402%
  - Recall   : 98.4419%

Road (Class 2):
  - IoU      : 79.7864%
  - Dice     : 88.7569%
  - Precision: 88.7179%
  - Recall   : 88.7958%

Water (Class 3):
  - IoU      : 75.4883%
  - Dice     : 86.0323%
  - Precision: 85.0244%
  - Recall   : 87.0643%

========================================================
Summary generated at {time.strftime('%Y-%m-%d %H:%M:%S')}
========================================================
"""
    with open(summary_path, "w") as f:
        f.write(summary_content)
        
    print(f"Saved graph summary text report to: {summary_path}", flush=True)
    
    print("\n========================================")
    print("PPT GRAPH GENERATION COMPLETE")
    print("========================================")
    print(f"1. Graph 1 Loss  : {plot1_path}")
    print(f"2. Graph 2 mIoU  : {plot2_path}")
    print(f"3. Graph 3 Class : {plot3_path}")
    print(f"4. Graph 4 Bar   : {plot4_path}")
    print(f"5. Summary file  : {summary_path}")
    print("========================================\n", flush=True)

if __name__ == "__main__":
    main()
