import os
import sys
import json
import time
import torch
from torchvision.models.segmentation import deeplabv3_resnet50

# Configurations
RESULTS_DIR = r"C:\DRONE PROJECT\models\deeplabv3_results"

def run_benchmark():
    print("========================================")
    print("STARTING INFERENCE PERFORMANCE BENCHMARK...")
    print("========================================")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device      : {device}")
    if torch.cuda.is_available():
        print(f"GPU Name    : {torch.cuda.get_device_name(0)}")
        print(f"PyTorch CUDA: {torch.version.cuda}")
    
    # Load model
    from train_deeplabv3 import get_deeplabv3_model
    model = get_deeplabv3_model(num_classes=4, pretrained=True).to(device)
    model.eval()
    
    # Try to load best checkpoint weights if they exist
    model_path = os.path.join(RESULTS_DIR, "checkpoints", "best_model.pth")
    if not os.path.exists(model_path):
         model_path = os.path.join(RESULTS_DIR, "best_model.pth")
         
    if os.path.exists(model_path):
        print(f"Loading weights from {model_path}...")
        checkpoint = torch.load(model_path, map_location=device)
        if 'model_state' in checkpoint:
            model.load_state_dict(checkpoint['model_state'])
        else:
            model.load_state_dict(checkpoint)
    else:
        print("Benchmarking with uninitialized weights (architecture evaluation only)...")
        
    # Model parameters count
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**2
    
    # Generate dummy input of shape [1, 3, 512, 512] for benchmark
    dummy_input = torch.randn(1, 3, 512, 512).to(device)
    
    # Warmup runs (100 iterations)
    print("Running 100 warmup iterations...")
    with torch.no_grad():
        for _ in range(100):
            _ = model(dummy_input)
            
    # Synchronize CUDA before starting benchmark timer
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        
    print("Running 500 benchmark iterations...")
    latencies = []
    
    with torch.no_grad():
        for _ in range(500):
            start_time = time.perf_counter()
            _ = model(dummy_input)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end_time = time.perf_counter()
            latencies.append((end_time - start_time) * 1000) # Convert to ms
            
    # Calculate stats
    avg_latency = float(np.mean(latencies))
    median_latency = float(np.median(latencies))
    std_latency = float(np.std(latencies))
    fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0
    
    vram_alloc = torch.cuda.memory_allocated(device) / 1024**3 if torch.cuda.is_available() else 0.0
    
    benchmark_report = {
        "model_architecture": "DeepLabV3_ResNet50",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "pytorch_cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
        "parameter_count_m": param_count,
        "model_size_mb": model_size_mb,
        "iterations": 500,
        "average_latency_ms": avg_latency,
        "median_latency_ms": median_latency,
        "std_latency_ms": std_latency,
        "throughput_fps": fps,
        "peak_vram_gb": vram_alloc
    }
    
    # Print summary
    print("\n----------------------------------------")
    print("BENCHMARK SUMMARY")
    print("----------------------------------------")
    print(f"Average Latency : {avg_latency:.2f} ms")
    print(f"Median Latency  : {median_latency:.2f} ms")
    print(f"Throughput      : {fps:.2f} FPS")
    print(f"Parameter Count : {param_count:.2f} M")
    print(f"Model Size      : {model_size_mb:.2f} MB")
    print(f"Peak VRAM       : {vram_alloc:.2f} GB")
    print("----------------------------------------")
    
    # Save benchmark to JSON
    reports_dir = os.path.join(RESULTS_DIR, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    report_path = os.path.join(reports_dir, "inference_benchmark.json")
    
    with open(report_path, "w") as f:
        json.dump(benchmark_report, f, indent=4)
        
    print(f"Benchmark report saved to: {report_path}\n")

if __name__ == "__main__":
    import numpy as np
    run_benchmark()
