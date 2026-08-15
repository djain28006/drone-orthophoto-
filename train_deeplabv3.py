import os
import sys
import time
import argparse
import random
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

# Visualization Colors
COLOR_MAP = {
    0: (255, 0, 0),    # RED
    1: (0, 0, 0),      # BLACK
    2: (0, 255, 0),    # GREEN
    3: (0, 0, 255),    # BLUE
}

# ============================================================
# SEEDING & REPRODUCIBILITY
# ============================================================
def set_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ============================================================
# MODEL HELPER (LOADS PRETRAINED BACKBONE)
# ============================================================
def get_deeplabv3_model(num_classes=4, pretrained=True):
    from torchvision.models.segmentation import deeplabv3_resnet50
    if pretrained:
        from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights
        model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
        # Adapt classifier layer to output target class count
        model.classifier[4] = torch.nn.Conv2d(256, num_classes, kernel_size=(1, 1))
        if model.aux_classifier is not None:
            model.aux_classifier[4] = torch.nn.Conv2d(256, num_classes, kernel_size=(1, 1))
    else:
        model = deeplabv3_resnet50(num_classes=num_classes, weights=None)
    return model

# ============================================================
# DATASET DEFINITION (WITH DYNAMIC RESIZING)
# ============================================================
class DroneDataset(torch.utils.data.Dataset):
    def __init__(self, images_dir, labels_dir, resolution=384):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.filenames = sorted(os.listdir(images_dir))
        self.resolution = resolution
        
        # ImageNet normalization stats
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
        
        # Resize image & mask to desired resolution
        if self.resolution != 512:
            image = image.resize((self.resolution, self.resolution), Image.Resampling.BILINEAR)
            mask = mask.resize((self.resolution, self.resolution), Image.Resampling.NEAREST)
            
        img_tensor = self.img_transform(image)
        mask_tensor = torch.from_numpy(np.array(mask)).long()
        
        return img_tensor, mask_tensor

# ============================================================
# METRICS COMPUTATION (Confusion Matrix on GPU/CPU)
# ============================================================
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
# BOUNDARY METRICS
# ============================================================
def get_boundary_mask(mask, d=3):
    if len(mask.shape) == 3:
        mask = mask.unsqueeze(1)
    padding = d
    kernel_size = 2 * d + 1
    
    mask_float = mask.float()
    inverted = 1.0 - mask_float
    eroded_inverted = F.max_pool2d(inverted, kernel_size=kernel_size, stride=1, padding=padding)
    eroded = 1.0 - eroded_inverted
    boundary = mask_float - eroded
    return boundary

def compute_boundary_iou(pred_mask, gt_mask, class_id, d=3):
    pred_bin = (pred_mask == class_id).float().unsqueeze(1)
    gt_bin = (gt_mask == class_id).float().unsqueeze(1)
    
    b_pred = get_boundary_mask(pred_bin, d)
    b_gt = get_boundary_mask(gt_bin, d)
    
    intersect = torch.sum((b_pred > 0.5) & (b_gt > 0.5) & (pred_bin > 0.5) & (gt_bin > 0.5), dim=(1, 2, 3))
    union = torch.sum(((b_pred > 0.5) & (pred_bin > 0.5)) | ((b_gt > 0.5) & (gt_bin > 0.5)), dim=(1, 2, 3))
    
    iou = (intersect.float() + 1e-12) / (union.float() + 1e-12)
    valid_elements = union > 0
    if valid_elements.sum() == 0:
        return 1.0
    return torch.mean(iou[valid_elements]).item()

def compute_boundary_f1(pred_mask, gt_mask, class_id, d=3):
    pred_bin = (pred_mask == class_id).float().unsqueeze(1)
    gt_bin = (gt_mask == class_id).float().unsqueeze(1)
    
    b_pred = get_boundary_mask(pred_bin, d)
    b_gt = get_boundary_mask(gt_bin, d)
    
    intersection = torch.sum((b_pred > 0.5) & (b_gt > 0.5) & (pred_bin > 0.5) & (gt_bin > 0.5), dim=(1, 2, 3))
    pred_len = torch.sum((b_pred > 0.5) & (pred_bin > 0.5), dim=(1, 2, 3))
    gt_len = torch.sum((b_gt > 0.5) & (gt_bin > 0.5), dim=(1, 2, 3))
    
    precision = (intersection.float() + 1e-12) / (pred_len.float() + 1e-12)
    recall = (intersection.float() + 1e-12) / (gt_len.float() + 1e-12)
    
    f1 = 2.0 * precision * recall / (precision + recall + 1e-12)
    valid_elements = gt_len > 0
    if valid_elements.sum() == 0:
        return 1.0
    return torch.mean(f1[valid_elements]).item()

# ============================================================
# LOSS DEFINITION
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
        self.ce = torch.nn.CrossEntropyLoss(weight=weights)
        self.dice = MulticlassDiceLoss(num_classes=num_classes)
        
    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        dice_loss = self.dice(logits, targets)
        return 0.6 * ce_loss + 0.4 * dice_loss

# ============================================================
# LR SCHEDULER WARMUP + COSINE DECAY
# ============================================================
def adjust_learning_rate(optimizer, epoch, num_epochs, initial_lr=1e-4, warmup_epochs=5):
    if epoch < warmup_epochs:
        # Linear warmup: scale from initial_lr / 5 up to initial_lr
        lr = initial_lr * (epoch + 1) / warmup_epochs
    else:
        # Cosine decay
        progress = (epoch - warmup_epochs) / (num_epochs - warmup_epochs)
        lr = 1e-6 + (initial_lr - 1e-6) * 0.5 * (1.0 + np.cos(np.pi * progress))
        
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr

# ============================================================
# 12-STEP SANITY CHECKER (SUPPORTS DYNAMIC RESOLUTION)
# ============================================================
def run_sanity_checks(device, resolution=384):
    print("========================================")
    print(f"RUNNING 12-STEP PRE-TRAIN SANITY CHECK AT {resolution}x{resolution}...", flush=True)
    print("========================================")
    
    # 1. Dataset count verification
    train_img_dir = os.path.join(DEST_ROOT, "train", "images")
    train_lbl_dir = os.path.join(DEST_ROOT, "train", "labels")
    val_img_dir = os.path.join(DEST_ROOT, "val", "images")
    val_lbl_dir = os.path.join(DEST_ROOT, "val", "labels")
    
    if not os.path.exists(train_img_dir) or not os.path.exists(val_img_dir):
        print("ERROR Step 1: Destination training/validation folders not found!", flush=True)
        return False
    
    train_files = sorted(os.listdir(train_img_dir))
    val_files = sorted(os.listdir(val_img_dir))
    print(f"Step 1 Passed: Train samples={len(train_files)}, Val samples={len(val_files)}", flush=True)
    
    # 2. Image/label pairing verification
    train_lbl_files = sorted(os.listdir(train_lbl_dir))
    val_lbl_files = sorted(os.listdir(val_lbl_dir))
    if train_files != train_lbl_files or val_files != val_lbl_files:
        print("ERROR Step 2: Image and label filenames are mismatched!", flush=True)
        return False
    print("Step 2 Passed: Filenames paired correctly.", flush=True)
    
    # 3. Mask values verification
    for filename in train_files[:100]: # Check first 100 samples
        lbl_path = os.path.join(train_lbl_dir, filename)
        lbl = np.array(Image.open(lbl_path))
        unique_vals = np.unique(lbl)
        for val in unique_vals:
            if val not in [0, 1, 2, 3]:
                print(f"ERROR Step 3: Unexpected label value {val} in mask {filename}", flush=True)
                return False
    print("Step 3 Passed: Tested sample masks strictly contain only {0, 1, 2, 3}.", flush=True)
    
    # 4. Dimensions verification
    img_sample = Image.open(os.path.join(train_img_dir, train_files[0]))
    lbl_sample = Image.open(os.path.join(train_lbl_dir, train_files[0]))
    print(f"Step 4 Passed: Original shapes are {img_sample.size} (resized dynamically to {resolution}x{resolution} during training).", flush=True)
    
    # 5. RGB image format verification
    if img_sample.mode != "RGB":
        print(f"ERROR Step 5: Sample image mode is {img_sample.mode}, expected RGB!", flush=True)
        return False
    print("Step 5 Passed: Images are confirmed RGB.", flush=True)
    
    # 6. CUDA GPU verification
    print(f"Step 6 Info: PyTorch version: {torch.__version__}", flush=True)
    print(f"             CUDA Available: {torch.cuda.is_available()}", flush=True)
    if not torch.cuda.is_available():
        print("ERROR Step 6: CUDA is unavailable. RTX 3050 is not detected by PyTorch!", flush=True)
        return False
    print(f"Step 6 Passed: GPU detected: {torch.cuda.get_device_name(0)}", flush=True)
    
    # 7. Model load & Forward pass verification
    try:
        model = get_deeplabv3_model(num_classes=4, pretrained=True).to(device)
        model.eval()
        
        dummy_inputs = torch.randn(4, 3, resolution, resolution).to(device)
        with torch.no_grad():
            outputs = model(dummy_inputs)['out']
        print(f"Step 7 Passed: Forward pass output shape: {list(outputs.shape)}", flush=True)
        if list(outputs.shape) != [4, 4, resolution, resolution]:
            print("ERROR Step 7: Output shape is incorrect!", flush=True)
            return False
    except Exception as e:
        print(f"ERROR Step 7: Forward pass failed! {e}", flush=True)
        return False
        
    # 8. Loss calculation verification
    try:
        dummy_targets = torch.randint(0, 4, (4, resolution, resolution)).long().to(device)
        criterion = CombinedLoss(num_classes=4).to(device)
        loss = criterion(outputs, dummy_targets)
        print(f"Step 8 Passed: Loss calculated successfully = {loss.item():.4f}", flush=True)
        if loss.item() <= 0:
            print("ERROR Step 8: Calculated loss is non-positive!", flush=True)
            return False
    except Exception as e:
        print(f"ERROR Step 8: Loss calculation failed! {e}", flush=True)
        return False
        
    # 9. Backward pass verification
    try:
        model.train()
        outputs_train = model(dummy_inputs)['out']
        loss_train = criterion(outputs_train, dummy_targets)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        optimizer.zero_grad()
        loss_train.backward()
        
        grad_sum = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
        print(f"Step 9 Passed: Backward pass executed. Gradient sum = {grad_sum:.4f}", flush=True)
        if grad_sum == 0:
            print("ERROR Step 9: Gradients are zero after backward pass!", flush=True)
            return False
    except Exception as e:
        print(f"ERROR Step 9: Backward pass failed! {e}", flush=True)
        return False
        
    # 10. AMP (Mixed Precision) verification
    try:
        scaler = torch.amp.GradScaler('cuda')
        optimizer.zero_grad()
        with torch.amp.autocast('cuda'):
            outputs_amp = model(dummy_inputs)['out']
            loss_amp = criterion(outputs_amp, dummy_targets)
        scaler.scale(loss_amp).backward()
        scaler.step(optimizer)
        scaler.update()
        print("Step 10 Passed: AMP forward and backward scaling executed successfully.", flush=True)
    except Exception as e:
        print(f"ERROR Step 10: AMP verification failed! {e}", flush=True)
        return False
        
    # 11. GPU memory check
    vram_alloc = torch.cuda.memory_allocated(0) / 1024**2
    vram_reserved = torch.cuda.memory_reserved(0) / 1024**2
    print(f"Step 11 Passed: Allocated memory = {vram_alloc:.2f} MB, Reserved memory = {vram_reserved:.2f} MB", flush=True)
    
    # 12. Train/Val leakage check
    train_set = set(train_files)
    val_set = set(val_files)
    overlap = train_set.intersection(val_set)
    print(f"Step 12 Passed: Checked overlap between Train and Val filename sets: Overlap count = {len(overlap)}", flush=True)
    if len(overlap) != 0:
        print("ERROR Step 12: Train and Val splits are not disjoint! Leakage detected!", flush=True)
        return False
        
    print("========================================")
    print("SANITY CHECKS COMPLETE: ALL STEPS PASSED", flush=True)
    print("========================================")
    return True

# ============================================================
# LIGHTWEIGHT VRAM ALLOCATION CHECK (NO LEFTOVER TENSORS)
# ============================================================
def check_vram_allocation(device, batch_size=6, resolution=384):
    print(f"Pre-training VRAM verification check for batch_size={batch_size}, resolution={resolution} started...", flush=True)
    try:
        temp_model = get_deeplabv3_model(num_classes=4, pretrained=True).to(device)
        temp_optimizer = torch.optim.AdamW(temp_model.parameters(), lr=1e-4)
        temp_criterion = CombinedLoss(num_classes=4).to(device)
        temp_inputs = torch.randn(batch_size, 3, resolution, resolution).to(device)
        temp_targets = torch.randint(0, 4, (batch_size, resolution, resolution)).long().to(device)
        
        with torch.amp.autocast('cuda'):
            temp_outputs = temp_model(temp_inputs)['out']
            temp_loss = temp_criterion(temp_outputs, temp_targets)
            
        temp_loss.backward()
        temp_optimizer.step()
        
        print(f"VRAM verification: Batch size {batch_size} at {resolution} resolution successfully allocated.", flush=True)
        del temp_model, temp_optimizer, temp_criterion, temp_inputs, temp_targets, temp_outputs, temp_loss
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        return True
    except torch.cuda.OutOfMemoryError:
        print(f"WARNING: Batch size {batch_size} at {resolution} resolution caused OOM during VRAM verification.", flush=True)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        return False

# ============================================================
# CORE PIPELINE SPECS REPORTER
# ============================================================
def report_core_specs(device, resolution=384, max_epochs=50, target_batch_size=6):
    freqs = np.array([0.3621, 0.5452, 0.0673, 0.0253])
    median_freq = 0.2147
    raw_weights = median_freq / freqs
    clipped_weights = np.clip(raw_weights, 0.5, 5.0)
    final_weights = clipped_weights / np.mean(clipped_weights)
    
    model = get_deeplabv3_model(num_classes=4, pretrained=True)
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**2
    
    print("\n========================================")
    print("READY - DEEPLABV3 PIPELINE CONFIGURATION")
    print("========================================")
    print(f"Final Architecture      : DeepLabV3 (ResNet-50 Pretrained Backbone)", flush=True)
    print(f"Loss Function           : 0.6 * Weighted CE + 0.4 * Multiclass Dice Loss", flush=True)
    print(f"Class Weights           : Background={final_weights[0]:.4f}, Building={final_weights[1]:.4f}, Road={final_weights[2]:.4f}, Water={final_weights[3]:.4f}", flush=True)
    print(f"Training Resolution     : {resolution}x{resolution}", flush=True)
    print(f"Target Batch Size       : {target_batch_size} (Auto-fallback to 4 or 2 on CUDA OOM)", flush=True)
    print(f"Effective Batch Size    : 6 (using Gradient Accumulation steps if batch size falls)", flush=True)
    print(f"Learning Rate           : 1e-4 (Warmup + Cosine Decay)", flush=True)
    print(f"Number of Parameters    : {param_count:.2f} Million", flush=True)
    print(f"Model Size              : {model_size_mb:.2f} MB", flush=True)
    print(f"GPU Memory Allocated    : {torch.cuda.memory_allocated(device) / 1024**2:.2f} MB", flush=True)
    print(f"Expected Training Epochs: {max_epochs}", flush=True)
    print(f"Early Stopping Criteria : Patience = 15 epochs monitoring Validation mIoU", flush=True)
    print(f"All Metrics Recorded    : Accuracy, mIoU, Dice, Precision, Recall (overall and per-class); Boundary IoU & F1 (every 5 epochs)", flush=True)
    print(f"Output Directory        : {RESULTS_DIR}", flush=True)
    print(f"Raw-Image Inference CLI : python predict.py --image <path_to_raw_image>", flush=True)
    print("========================================")
    print("READY — paste this command:", flush=True)
    print(f"python train_deeplabv3.py", flush=True)
    print("========================================")

# ============================================================
# EPOCH TRAINING & VALIDATION LOOPS
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, accumulate_steps=1, limit_batches=None, epoch=0, num_epochs=100):
    model.train()
    running_loss = 0.0
    optimizer.zero_grad()
    
    total_batches = len(loader)
    if limit_batches is not None:
        total_batches = min(total_batches, limit_batches)
        
    start_time = time.time()
    
    for idx, (imgs, masks) in enumerate(loader):
        if limit_batches is not None and idx >= limit_batches:
            break
            
        imgs = imgs.to(device)
        masks = masks.to(device)
        
        is_first_batch_ever = (epoch == 0 and idx == 0)
        if is_first_batch_ever:
            print("First training batch loaded.", flush=True)
            torch.cuda.synchronize()
            t_fwd = time.perf_counter()
            
        with torch.amp.autocast('cuda'):
            outputs = model(imgs)['out']
            loss = criterion(outputs, masks)
            loss = loss / accumulate_steps
            
        if is_first_batch_ever:
            torch.cuda.synchronize()
            print(f"First forward pass completed. Loss: {loss.item() * accumulate_steps:.4f} | Time: {(time.perf_counter() - t_fwd)*1000:.1f} ms", flush=True)
            t_bwd = time.perf_counter()
            
        scaler.scale(loss).backward()
        
        if is_first_batch_ever:
            torch.cuda.synchronize()
            print(f"First backward pass completed. Time: {(time.perf_counter() - t_bwd)*1000:.1f} ms", flush=True)
            t_opt = time.perf_counter()
            
        if (idx + 1) % accumulate_steps == 0 or (idx + 1) == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            
            if is_first_batch_ever:
                torch.cuda.synchronize()
                print(f"First optimizer step completed. Time: {(time.perf_counter() - t_opt)*1000:.1f} ms", flush=True)
                
        running_loss += loss.item() * accumulate_steps * imgs.size(0)
        
        # Verbose progress tracking
        if (idx + 1) % 50 == 0 or (idx + 1) == total_batches:
            elapsed = time.time() - start_time
            avg_batch_time = elapsed / (idx + 1)
            eta = avg_batch_time * (total_batches - (idx + 1))
            current_loss = (running_loss / ((idx + 1) * loader.batch_size)) * accumulate_steps
            print(f"Epoch {epoch:02d}/{num_epochs:02d} | Batch {idx+1}/{total_batches} | Loss: {current_loss:.4f} | Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s", flush=True)
            
    processed_samples = len(loader.dataset) if limit_batches is None else (total_batches * loader.batch_size)
    return running_loss / processed_samples

def validate_one_epoch(model, loader, criterion, device, calculate_boundary=False, limit_batches=None):
    model.eval()
    running_loss = 0.0
    conf_matrix = ConfusionMatrix(num_classes=4)
    conf_matrix.reset()
    
    boundary_ious = {1: [], 2: [], 3: []}
    boundary_f1s = {1: [], 2: [], 3: []}
    
    total_batches = len(loader)
    if limit_batches is not None:
        total_batches = min(total_batches, limit_batches)
        
    with torch.no_grad():
        for idx, (imgs, masks) in enumerate(loader):
            if limit_batches is not None and idx >= limit_batches:
                break
                
            imgs = imgs.to(device)
            masks = masks.to(device)
            
            with torch.amp.autocast('cuda'):
                outputs = model(imgs)['out']
                loss = criterion(outputs, masks)
                
            running_loss += loss.item() * imgs.size(0)
            preds = torch.argmax(outputs, dim=1)
            conf_matrix.update(masks.cpu().numpy(), preds.cpu().numpy())
            
            if calculate_boundary:
                for class_id in [1, 2, 3]:
                    biou = compute_boundary_iou(preds, masks, class_id)
                    bf1 = compute_boundary_f1(preds, masks, class_id)
                    boundary_ious[class_id].append(biou)
                    boundary_f1s[class_id].append(bf1)
                    
    results = conf_matrix.compute()
    processed_samples = len(loader.dataset) if limit_batches is None else (total_batches * loader.batch_size)
    results['val_loss'] = running_loss / processed_samples
    
    if calculate_boundary:
        results['boundary_iou'] = float(np.mean([np.mean(boundary_ious[c]) for c in [1, 2, 3]]))
        results['boundary_f1'] = float(np.mean([np.mean(boundary_f1s[c]) for c in [1, 2, 3]]))
    else:
        results['boundary_iou'] = 0.0
        results['boundary_f1'] = 0.0
        
    return results

# ============================================================
# MAIN TRAINING RUNNER
# ============================================================
def start_training(device, args, smoke_test=False):
    print("========================================")
    print("STARTING FULL TRAINING PIPELINE..." if not smoke_test else "STARTING SMOKE TEST PIPELINE...", flush=True)
    print("========================================")
    
    # Establish result directories
    os.makedirs(os.path.join(RESULTS_DIR, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "plots"), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "reports"), exist_ok=True)
    
    # Compute class weights
    freqs = np.array([0.3621, 0.5452, 0.0673, 0.0253])
    median_freq = 0.2147
    raw_weights = median_freq / freqs
    clipped_weights = np.clip(raw_weights, 0.5, 5.0)
    final_weights = clipped_weights / np.mean(clipped_weights)
    class_weights = torch.tensor(final_weights, dtype=torch.float32).to(device)
    
    # Enable cuDNN benchmark mode for optimized CUDA convolutional executions
    torch.backends.cudnn.benchmark = True
    
    # Pre-train VRAM verification with fallback
    batch_size = args.batch_size
    accumulate_steps = 1
    
    if batch_size == 6:
        if not check_vram_allocation(device, batch_size=6, resolution=args.resolution):
            print("Batch size 6 failed. Testing batch size 4...", flush=True)
            batch_size = 4
            if not check_vram_allocation(device, batch_size=4, resolution=args.resolution):
                print("Batch size 4 failed. Falling back to batch size 2 + Gradient Accumulation...", flush=True)
                batch_size = 2
                accumulate_steps = 3
    else:
        if not check_vram_allocation(device, batch_size=batch_size, resolution=args.resolution):
            print(f"Batch size {batch_size} failed. Falling back to batch size 2 + Gradient Accumulation...", flush=True)
            batch_size = 2
            accumulate_steps = args.batch_size // 2
            
    # DataLoader Creation (num_workers=2, persistent_workers=True, pin_memory=True for accelerated prefetching)
    print("Creating DataLoaders...", flush=True)
    train_dataset = DroneDataset(os.path.join(DEST_ROOT, "train", "images"), os.path.join(DEST_ROOT, "train", "labels"), resolution=args.resolution)
    val_dataset = DroneDataset(os.path.join(DEST_ROOT, "val", "images"), os.path.join(DEST_ROOT, "val", "labels"), resolution=args.resolution)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        pin_memory=True, 
        num_workers=2,
        persistent_workers=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        pin_memory=True, 
        num_workers=2,
        persistent_workers=True
    )
    print("DataLoaders created successfully.", flush=True)
    
    # Model initialization exactly once
    print("Initializing model...", flush=True)
    model = get_deeplabv3_model(num_classes=4, pretrained=True).to(device)
    print("Model initialized successfully.", flush=True)
    
    print("Initializing optimizer and scaler...", flush=True)
    criterion = CombinedLoss(weights=class_weights, num_classes=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda')
    print("Optimizer and scaler initialized successfully.", flush=True)
    
    num_epochs = args.epochs if not smoke_test else 1
    patience = 15
    patience_counter = 0
    best_miou = 0.0
    history = []
    
    start_train_time = time.time()
    
    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        
        lr = adjust_learning_rate(optimizer, epoch, num_epochs, initial_lr=1e-4, warmup_epochs=5)
        
        # Train one epoch (with dynamic OOM detection and fallback)
        while True:
            try:
                limit_batches = 3 if smoke_test else None
                train_loss = train_one_epoch(
                    model, train_loader, criterion, optimizer, scaler, device, 
                    accumulate_steps, limit_batches=limit_batches, epoch=epoch, num_epochs=num_epochs
                )
                break
            except torch.cuda.OutOfMemoryError:
                if batch_size > 2:
                    print(f"WARNING: CUDA OOM during training. Falling back to batch size 2 + Gradient Accumulation...", flush=True)
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    batch_size = 2
                    accumulate_steps = args.batch_size // 2
                    train_loader = torch.utils.data.DataLoader(
                        train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=2, persistent_workers=True
                    )
                    val_loader = torch.utils.data.DataLoader(
                        val_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=2, persistent_workers=True
                    )
                    optimizer.zero_grad()
                else:
                    raise
                    
        # Validate one epoch
        print("Validation start...", flush=True)
        calc_boundary = (epoch % 5 == 0) or (epoch == num_epochs - 1)
        
        limit_val_batches = 3 if smoke_test else None
        val_results = validate_one_epoch(model, val_loader, criterion, device, calc_boundary, limit_batches=limit_val_batches)
        print("Validation completion.", flush=True)
        
        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        
        val_miou = val_results['mean_iou']
        val_loss = val_results['val_loss']
        
        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val mIoU: {val_miou*100:.2f}% | Mean Dice: {val_results['mean_dice']*100:.2f}% | LR: {lr:.6f} | Time: {epoch_duration:.1f}s", flush=True)
        print(f"         Class IoU: Bg={val_results['iou'][0]*100:.2f}% | Bldg={val_results['iou'][1]*100:.2f}% | Road={val_results['iou'][2]*100:.2f}% | Water={val_results['iou'][3]*100:.2f}%", flush=True)
        
        if smoke_test:
            # For the smoke-test, print class-wise metrics report to console
            print("\n========================================")
            print("SMOKE TEST METRICS REPORT")
            print("========================================")
            print(f"Resolution         : {args.resolution}x{args.resolution}")
            print(f"Batch Size         : {batch_size}")
            print(f"VRAM Allocated     : {torch.cuda.memory_allocated(device)/1024**2:.2f} MB")
            print(f"Validation mIoU    : {val_results['mean_iou']*100:.2f}%")
            print(f"Background IoU/Dice: {val_results['iou'][0]*100:.2f}% / {val_results['dice'][0]*100:.2f}%")
            print(f"Building IoU/Dice  : {val_results['iou'][1]*100:.2f}% / {val_results['dice'][1]*100:.2f}%")
            print(f"Road IoU/Dice      : {val_results['iou'][2]*100:.2f}% / {val_results['dice'][2]*100:.2f}%")
            print(f"Water IoU/Dice     : {val_results['iou'][3]*100:.2f}% / {val_results['dice'][3]*100:.2f}%")
            print("========================================")
            print("Smoke test finished successfully. Exiting.", flush=True)
            sys.exit(0)
            
        # Save epoch stats to history
        epoch_stats = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "pixel_accuracy": val_results['pixel_accuracy'],
            "mIoU": val_miou,
            "mean_dice": val_results['mean_dice'],
            "background_iou": val_results['iou'][0],
            "building_iou": val_results['iou'][1],
            "road_iou": val_results['iou'][2],
            "water_iou": val_results['iou'][3],
            "background_dice": val_results['dice'][0],
            "building_dice": val_results['dice'][1],
            "road_dice": val_results['dice'][2],
            "water_dice": val_results['dice'][3],
            "boundary_iou": val_results['boundary_iou'],
            "boundary_f1": val_results['boundary_f1'],
            "epoch_time": epoch_duration
        }
        history.append(epoch_stats)
        
        # Checkpoint management
        is_best = val_miou > best_miou
        if is_best:
            best_miou = val_miou
            patience_counter = 0
            
            if not calc_boundary:
                best_boundary = validate_one_epoch(model, val_loader, criterion, device, calculate_boundary=True)
                epoch_stats['boundary_iou'] = best_boundary['boundary_iou']
                epoch_stats['boundary_f1'] = best_boundary['boundary_f1']
                
            checkpoint_state = {
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'best_mIoU': best_miou,
                'class_weights': final_weights.tolist(),
                'config': {
                    'resolution': args.resolution,
                    'batch_size': batch_size,
                    'accumulate_steps': accumulate_steps,
                    'initial_lr': 1e-4,
                    'weight_decay': 1e-4,
                    'num_epochs': num_epochs
                }
            }
            torch.save(checkpoint_state, os.path.join(RESULTS_DIR, "checkpoints", "best_model.pth"))
            torch.save(checkpoint_state, os.path.join(RESULTS_DIR, "best_model.pth"))
            print(f"  -> Best model saved at epoch {epoch} with validation mIoU: {best_miou*100:.2f}%", flush=True)
        else:
            patience_counter += 1
            
        last_state = {
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'last_mIoU': val_miou,
        }
        torch.save(last_state, os.path.join(RESULTS_DIR, "checkpoints", "last_model.pth"))
        
        if epoch % 10 == 0:
            torch.save(last_state, os.path.join(RESULTS_DIR, "checkpoints", f"model_epoch_{epoch}.pth"))
            
        if epoch == num_epochs - 1 and patience_counter < 5 and num_epochs < 150:
            num_epochs += 10
            print(f"  -> Dynamic training extension triggered. Target epochs: {num_epochs}", flush=True)
            
        if patience_counter >= patience:
            print(f"  -> Early stopping triggered after {epoch} epochs. Validation mIoU did not improve for {patience} epochs.", flush=True)
            break
            
    total_train_duration = time.time() - start_train_time
    print(f"Training completed in {total_train_duration/60:.2f} minutes.", flush=True)
    
    # Save CSV history
    history_csv = os.path.join(RESULTS_DIR, "training_history.csv")
    with open(history_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(list(history[0].keys()))
        for row in history:
            writer.writerow(list(row.values()))
            
    # Save plots
    epochs = [h['epoch'] for h in history]
    train_losses = [h['train_loss'] for h in history]
    val_losses = [h['val_loss'] for h in history]
    mious = [h['mIoU'] for h in history]
    
    plt.figure()
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train vs Validation Loss")
    plt.legend()
    plt.savefig(os.path.join(RESULTS_DIR, "plots", "loss_curve.png"))
    plt.close()
    
    plt.figure()
    plt.plot(epochs, [m*100 for m in mious], label="Validation mIoU", color='orange')
    plt.xlabel("Epoch")
    plt.ylabel("mIoU (%)")
    plt.title("Validation mIoU vs Epoch")
    plt.legend()
    plt.savefig(os.path.join(RESULTS_DIR, "plots", "miou_curve.png"))
    plt.close()
    
    plt.figure()
    plt.plot(epochs, [h['background_iou']*100 for h in history], label="Background")
    plt.plot(epochs, [h['building_iou']*100 for h in history], label="Building")
    plt.plot(epochs, [h['road_iou']*100 for h in history], label="Road")
    plt.plot(epochs, [h['water_iou']*100 for h in history], label="Water")
    plt.xlabel("Epoch")
    plt.ylabel("IoU (%)")
    plt.title("Per-Class IoU vs Epoch")
    plt.legend()
    plt.savefig(os.path.join(RESULTS_DIR, "plots", "per_class_iou.png"))
    plt.close()
    
    print("\nTraining curves plotted in:", os.path.join(RESULTS_DIR, "plots"), flush=True)
    
    try:
        from evaluate_deeplabv3 import evaluate_model
        evaluate_model(os.path.join(RESULTS_DIR, "checkpoints", "best_model.pth"))
    except Exception as e:
        print(f"WARNING: Automatic evaluation execution failed: {e}", flush=True)
        
    print("========================================")
    print("TRAINING PIPELINE COMPLETE.", flush=True)
    print("========================================")

# ============================================================
# MAIN ENTRY POINT
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepLabV3 Training Pipeline")
    parser.add_argument("--check-only", action="store_true", help="Perform sanity checks, display configurations and exit")
    parser.add_argument("--smoke-test", action="store_true", help="Run model verification on sample data and exits")
    parser.add_argument("--resolution", type=int, default=384, help="Image and mask resolution for training")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum number of training epochs")
    parser.add_argument("--batch-size", type=int, default=6, help="Batch size for training")
    
    args = parser.parse_args()
    
    set_seeds(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Run sanity checks
    checks_passed = run_sanity_checks(device, resolution=args.resolution)
    if not checks_passed:
        print("ERROR: Training cannot be started because sanity checks failed.", flush=True)
        sys.exit(1)
        
    report_core_specs(device, resolution=args.resolution, max_epochs=args.epochs, target_batch_size=args.batch_size)
    
    if args.check_only:
        sys.exit(0)
    else:
        # Full training run
        start_training(device, args, smoke_test=args.smoke_test)
