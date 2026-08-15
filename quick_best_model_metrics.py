import os
import sys
import time
import csv
import json
import numpy as np
import torch
import torchvision
from PIL import Image

# ============================================================
# CONFIGURATIONS
# ============================================================
DEST_ROOT = r"C:\DRONE PROJECT\datasets\FINAL_SIH_DATASET"
RESULTS_DIR = r"C:\DRONE PROJECT\models\deeplabv3_results"
MODEL_PATH = os.path.join(RESULTS_DIR, "checkpoints", "best_model.pth")
REPORTS_DIR = os.path.join(RESULTS_DIR, "reports")

def get_deeplabv3_model(num_classes=4):
    from torchvision.models.segmentation import deeplabv3_resnet50
    # Enable aux_loss=True to construct the auxiliary classifier heads in the model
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
# MAIN EXECUTION ROUTINE
# ============================================================
def main():
    print("========================================")
    print("VERIFYING BEST CHECKPOINT METADATA...")
    print("========================================")
    
    if not os.path.exists(MODEL_PATH):
        # Fallback to parent results dir check
        direct_path = os.path.join(RESULTS_DIR, "best_model.pth")
        if os.path.exists(direct_path):
            path_to_use = direct_path
        else:
            print(f"ERROR: Checkpoint not found at {MODEL_PATH}!")
            sys.exit(1)
    else:
        path_to_use = MODEL_PATH

    # Verify checkpoint loads successfully
    try:
        checkpoint = torch.load(path_to_use, map_location="cpu", weights_only=False)
        epoch = checkpoint.get("epoch", None)
        best_miou = checkpoint.get("best_mIoU", None)
        
        print(f"Best checkpoint epoch = {epoch}")
        print(f"Stored best mIoU = {best_miou*100:.4f}%")
    except Exception as e:
        print(f"ERROR: Failed to load checkpoint metadata! {e}")
        sys.exit(1)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device}")
    
    # Construct model and load state dict
    try:
        model = get_deeplabv3_model(num_classes=4).to(device)
        model.load_state_dict(checkpoint['model_state'])
        model.eval()
        print("Model weights loaded successfully.")
    except Exception as e:
        print(f"ERROR: Failed to initialize model or load state dict! {e}")
        sys.exit(1)
        
    val_img_dir = os.path.join(DEST_ROOT, "val", "images")
    val_lbl_dir = os.path.join(DEST_ROOT, "val", "labels")
    
    # DataLoader with num_workers=0
    val_dataset = DroneDataset(val_img_dir, val_lbl_dir, resolution=384)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=6, shuffle=False, num_workers=0)
    
    conf_matrix = ConfusionMatrix(num_classes=4)
    conf_matrix.reset()
    
    print(f"\nEvaluating over {len(val_dataset)} images (177 batches of size 6)...")
    start_time = time.time()
    
    with torch.no_grad():
        for idx, (imgs, masks) in enumerate(val_loader):
            imgs = imgs.to(device)
            
            with torch.amp.autocast('cuda'):
                outputs = model(imgs)['out']
                
            preds = torch.argmax(outputs, dim=1)
            conf_matrix.update(masks.numpy(), preds.cpu().numpy())
            
            if (idx + 1) % 50 == 0 or (idx + 1) == len(val_loader):
                elapsed = time.time() - start_time
                print(f"    Batch {idx+1}/{len(val_loader)} processed | Elapsed time: {elapsed:.1f}s", flush=True)
                
    metrics = conf_matrix.compute()
    duration = time.time() - start_time
    print(f"\nEvaluation completed in {duration:.1f} seconds.")
    
    # Print Table
    print("\n" + "="*70)
    print("FINAL EVALUATION METRICS REPORT")
    print("="*70)
    print(f"Pixel Accuracy       : {metrics['pixel_accuracy']*100:.4f} %")
    print(f"Mean IoU (mIoU)      : {metrics['mean_iou']*100:.4f} %")
    print(f"Mean Dice Score      : {metrics['mean_dice']*100:.4f} %")
    print("-"*70)
    print(f"{'Class Name':<12} | {'IoU (%)':<10} | {'Dice (%)':<10} | {'Precision (%)':<13} | {'Recall (%)'}")
    print("-"*70)
    classes = ["Background", "Building", "Road", "Water"]
    for i, cname in enumerate(classes):
        print(f"{cname:<12} | {metrics['iou'][i]*100:<10.4f} | {metrics['dice'][i]*100:<10.4f} | {metrics['precision'][i]*100:<13.4f} | {metrics['recall'][i]*100:.4f}")
    print("="*70)
    
    # Save CSV
    os.makedirs(REPORTS_DIR, exist_ok=True)
    csv_path = os.path.join(REPORTS_DIR, "best_model_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Class Name", "IoU", "Dice", "Precision", "Recall"])
        for i, cname in enumerate(classes):
            writer.writerow([
                cname,
                f"{metrics['iou'][i]*100:.6f}%",
                f"{metrics['dice'][i]*100:.6f}%",
                f"{metrics['precision'][i]*100:.6f}%",
                f"{metrics['recall'][i]*100:.6f}%"
            ])
        writer.writerow([])
        writer.writerow(["Overall Metric", "Score"])
        writer.writerow(["Pixel Accuracy", f"{metrics['pixel_accuracy']*100:.6f}%"])
        writer.writerow(["Mean IoU", f"{metrics['mean_iou']*100:.6f}%"])
        writer.writerow(["Mean Dice", f"{metrics['mean_dice']*100:.6f}%"])
        
    # Save JSON
    json_path = os.path.join(REPORTS_DIR, "best_model_metrics.json")
    json_data = {
        "pixel_accuracy": float(metrics['pixel_accuracy']),
        "mean_iou": float(metrics['mean_iou']),
        "mean_dice": float(metrics['mean_dice']),
        "per_class": {
            cname: {
                "iou": float(metrics['iou'][i]),
                "dice": float(metrics['dice'][i]),
                "precision": float(metrics['precision'][i]),
                "recall": float(metrics['recall'][i])
            } for i, cname in enumerate(classes)
        }
    }
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=4)
        
    print(f"Saved CSV report to: {csv_path}")
    print(f"Saved JSON report to: {json_path}")

if __name__ == "__main__":
    main()
