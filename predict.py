import os
import sys
import argparse
import csv
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

# Mappings & Colors
COLOR_MAP = {
    0: (255, 0, 0),    # RED: Background
    1: (0, 0, 0),      # BLACK: Building
    2: (0, 255, 0),    # GREEN: Road
    3: (0, 0, 255),    # BLUE: Water
}
CLASS_NAMES = {0: "Background", 1: "Building", 2: "Road", 3: "Water"}

RESULTS_DIR = r"C:\DRONE PROJECT\models\deeplabv3_results"

def colorize_mask(mask_arr):
    h, w = mask_arr.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)
    for val, color in COLOR_MAP.items():
        colored[mask_arr == val] = color
    return Image.fromarray(colored)

def run_inference(image_path, model_path, output_dir):
    print("========================================")
    print("RUNNING RAW-IMAGE INFERENCE...")
    print("========================================")
    print(f"Input Image : {image_path}")
    print(f"Model Path  : {model_path}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device      : {device}")
    
    # 1. Load model
    from train_deeplabv3 import get_deeplabv3_model
    model = get_deeplabv3_model(num_classes=4, pretrained=True).to(device)
    
    if not os.path.exists(model_path):
        print(f"ERROR: Model checkpoint not found at {model_path}!")
        sys.exit(1)
        
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state' in checkpoint:
        model.load_state_dict(checkpoint['model_state'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    
    # 2. Preprocess raw image
    if not os.path.exists(image_path):
        print(f"ERROR: Image not found at {image_path}!")
        sys.exit(1)
        
    orig_img = Image.open(image_path).convert("RGB")
    orig_w, orig_h = orig_img.size
    print(f"Original resolution: {orig_w}x{orig_h}")
    
    config = checkpoint.get('config', {}) if isinstance(checkpoint, dict) else {}
    resolution = config.get('resolution', 384)
    print(f"Running inference at training resolution: {resolution}x{resolution}")
    
    # Resize to training resolution
    img_resized = orig_img.resize((resolution, resolution), Image.Resampling.BILINEAR)
    
    # Normalization
    img_transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
    ])
    img_tensor = img_transform(img_resized).unsqueeze(0).to(device)
    
    # 3. Model forward pass
    with torch.no_grad():
        logits = model(img_tensor)['out'] # shape: [1, 4, resolution, resolution]
        probs = F.softmax(logits, dim=1).squeeze(0) # shape: [4, resolution, resolution]
        
    # Get prediction mask and confidence
    pred_probs, pred_mask = torch.max(probs, dim=0) # shapes: [resolution, resolution]
    
    pred_mask_np = pred_mask.cpu().numpy().astype(np.uint8)
    pred_probs_np = pred_probs.cpu().numpy()
    
    # 4. Generate output folders
    os.makedirs(output_dir, exist_ok=True)
    
    # Save outputs
    # Output 1: prediction_mask.png (Grayscale uint8 class IDs, resolution x resolution)
    mask_png_path = os.path.join(output_dir, "prediction_mask.png")
    Image.fromarray(pred_mask_np).save(mask_png_path)
    
    # Output 2: prediction_colored.png (RED/BLACK/GREEN/BLUE, resolution x resolution)
    colored_mask = colorize_mask(pred_mask_np)
    colored_png_path = os.path.join(output_dir, "prediction_colored.png")
    colored_mask.save(colored_png_path)
    
    # Output 3: prediction_overlay.png (Colored mask blended on original image resized to resolution)
    overlay = Image.blend(img_resized, colored_mask, alpha=0.4)
    overlay_png_path = os.path.join(output_dir, "prediction_overlay.png")
    overlay.save(overlay_png_path)
    
    # Output 4: prediction_confidence.png (Max softmax probability map, resolution x resolution)
    conf_map = (pred_probs_np * 255.0).astype(np.uint8)
    conf_png_path = os.path.join(output_dir, "prediction_confidence.png")
    Image.fromarray(conf_map).save(conf_png_path)
    
    # 5. Calculate class-wise confidence statistics
    stats = []
    for cid, cname in CLASS_NAMES.items():
        pixels_in_class = pred_mask_np == cid
        pixel_count = int(np.sum(pixels_in_class))
        
        if pixel_count > 0:
            c_probs = pred_probs_np[pixels_in_class]
            mean_c = float(np.mean(c_probs))
            median_c = float(np.median(c_probs))
            min_c = float(np.min(c_probs))
            max_c = float(np.max(c_probs))
        else:
            mean_c = median_c = min_c = max_c = 0.0
            
        stats.append([cid, cname, pixel_count, f"{mean_c:.4f}", f"{median_c:.4f}", f"{min_c:.4f}", f"{max_c:.4f}"])
        
    # Write to confidence_report.csv
    csv_path = os.path.join(output_dir, "confidence_report.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Class ID", "Class Name", "Pixel Count", "Mean Confidence", "Median Confidence", "Min Confidence", "Max Confidence"])
        writer.writerows(stats)
        
    print("\nInference Outputs Generated successfully:")
    print(f" - Mask PNG         : {mask_png_path}")
    print(f" - Colored Mask     : {colored_png_path}")
    print(f" - Blended Overlay  : {overlay_png_path}")
    print(f" - Confidence Map   : {conf_png_path}")
    print(f" - Confidence CSV   : {csv_path}\n")
    
    # Print stats table
    print("Class Confidence Statistics:")
    print("--------------------------------------------------------------------------------")
    print(f"{'Class Name':<12} | {'Pixels':<6} | {'Mean Conf':<9} | {'Median Conf':<11} | {'Min/Max':<12}")
    print("--------------------------------------------------------------------------------")
    for row in stats:
        print(f"{row[1]:<12} | {row[2]:<6} | {row[3]:<9} | {row[4]:<11} | {row[5]}/{row[6]}")
    print("--------------------------------------------------------------------------------\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepLabV3 Raw Image Inference CLI")
    parser.add_argument("--image", type=str, required=True, help="Absolute path to input raw RGB image")
    parser.add_argument("--model", type=str, default=os.path.join(RESULTS_DIR, "checkpoints", "best_model.pth"), help="Path to checkpoint weights")
    parser.add_argument("--output-dir", type=str, default=os.path.join(RESULTS_DIR, "reports"), help="Output reports folder")
    
    args = parser.parse_args()
    
    # Fallback weights check
    m_path = args.model
    if not os.path.exists(m_path):
        m_path = os.path.join(RESULTS_DIR, "best_model.pth")
        
    run_inference(args.image, m_path, args.output_dir)
