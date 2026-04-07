"""
run_evaluation.py

Main script for comprehensive evaluation and comparison of SWIR super-resolution models.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe on headless Windows/Linux
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from src.data.dataset import get_dataloader
from src.models.utils import get_model
from src.training.metrics import calculate_psnr, calculate_ssim
from src.utils.checkpoint import load_checkpoint
from src.utils.config_loader import load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate and compare SR models.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config file.")
    parser.add_argument("--dataset", default="val", choices=["train", "val", "test"], help="Dataset split to evaluate.")
    parser.add_argument("--num_samples", type=int, default=-1, help="Max number of batches to evaluate (-1 for all).")
    parser.add_argument("--vis_samples", type=int, default=5, help="Number of samples to visualize.")
    
    # Checkpoint paths
    hp = "outputs/checkpoints"
    parser.add_argument("--srcnn_path", default=f"{hp}/srcnn_best.pth", help="Path to SRCNN checkpoint")
    parser.add_argument("--unet_path", default=f"{hp}/unet_best.pth", help="Path to UNET checkpoint")
    parser.add_argument("--usrcn_path", default=f"{hp}/usrcn_best.pth", help="Path to USRCN checkpoint")
    
    return parser.parse_args()


def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Converts a (1, C, H, W) tensor to a 2D numpy array."""
    return tensor.detach().cpu().numpy().squeeze()


def visualize_and_save(idx: int, lr: torch.Tensor, hr: torch.Tensor, sr_outputs: dict, save_dir: Path):
    """
    Generate and save a 2-row visualization for a single sample.
    Row 1: LR | SRCNN | UNET | USRCN | HR
    Row 2: None | Error_SRCNN | Error_UNET | Error_USRCN | None
    
    Args:
        lr, hr: (1, 1, H, W) tensors.
        sr_outputs: dict of model_name -> (1, 1, H, W) tensors.
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    
    lr_np = to_numpy(lr)
    hr_np = to_numpy(hr)
    
    models = list(sr_outputs.keys())
    num_models = len(models)
    cols = num_models + 2
    
    fig, axes = plt.subplots(2, cols, figsize=(4 * cols, 8))
    
    # --- Top row: Outputs ---
    axes[0, 0].imshow(lr_np, cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title("LR")
    axes[0, 0].axis('off')
    
    axes[0, cols-1].imshow(hr_np, cmap='gray', vmin=0, vmax=1)
    axes[0, cols-1].set_title("HR (Target)")
    axes[0, cols-1].axis('off')
    
    # --- Bottom row: Placeholders for empty corner cells ---
    axes[1, 0].axis('off')
    axes[1, cols-1].axis('off')
    
    # Plot models
    for i, model_name in enumerate(models):
        sr_np = to_numpy(sr_outputs[model_name])
        error_np = np.abs(sr_np - hr_np)
        
        # Super-resolved prediction
        axes[0, i+1].imshow(sr_np, cmap='gray', vmin=0, vmax=1)
        axes[0, i+1].set_title(f"{model_name.upper()}")
        axes[0, i+1].axis('off')
        
        # Absolute error heatmap
        im = axes[1, i+1].imshow(error_np, cmap='inferno', vmin=0, vmax=0.2)
        axes[1, i+1].set_title(f"Error ({model_name.upper()})")
        axes[1, i+1].axis('off')
        fig.colorbar(im, ax=axes[1, i+1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_dir / f"sample_{idx:03d}.png", dpi=150)
    plt.close()


def load_evaluation_model(name: str, path: str, cfg, device: torch.device):
    """Factory helper to instantiate a model and load weights seamlessly."""
    original_name = cfg.model.name
    try:
        cfg.model.name = name
        model = get_model(name, cfg).to(device)
        model.eval()
    finally:
        cfg.model.name = original_name
        
    p = Path(path)
    if p.exists():
        print(f"Loading {name.upper()} checkpoint from {p}")
        load_checkpoint(p, model, device=device)
    else:
        print(f"WARNING: Checkpoint {p} not found for {name.upper()}. Using initial random weights.")
        
    return model


def main():
    args = parse_args()
    cfg = load_config(args.config)
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n--- Starting Evaluation on {device} ---")
    
    # 1. Load models
    models = {
        "SRCNN": load_evaluation_model("srcnn", args.srcnn_path, cfg, device),
        "UNET":  load_evaluation_model("unet", args.unet_path, cfg, device),
        "USRCN": load_evaluation_model("usrcn", args.usrcn_path, cfg, device)
    }
    
    # 2. Setup DataLoader
    dataset_path = Path(cfg.paths.patch_dir) / f"{args.dataset}.h5"
    if not dataset_path.exists():
        print(f"Error: Dataset not found at {dataset_path}")
        print("Please ensure you have generated dataset patches.")
        return
        
    dataloader = get_dataloader(
        dataset_path, 
        batch_size=cfg.training.batch_size, 
        shuffle=False,
        num_workers=cfg.data.num_workers
    )
    
    num_batches = len(dataloader)
    if args.num_samples > 0:
        num_batches = min(num_batches, args.num_samples)
        
    print(f"\nEvaluating on {num_batches} batches ({args.dataset} set)...")
    
    # Setup metrics / tracking dictionary
    results = {m: {"psnr": 0.0, "ssim": 0.0} for m in models.keys()}
    total_samples = 0
    vis_count = 0
    
    vis_dir = Path("outputs/visualizations")
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    # 3. Evaluation Loop
    with torch.no_grad():
        for i, (lr, hr) in enumerate(tqdm(dataloader, total=num_batches, desc="Evaluating")):
            if i >= num_batches:
                break
                
            lr = lr.to(device, non_blocking=True)
            hr = hr.to(device, non_blocking=True)
            batch_size = lr.size(0)
            
            # Forward pass across all models
            batch_outputs = {}
            for m_name, model in models.items():
                sr = model(lr)
                sr = torch.clamp(sr, 0.0, 1.0)
                batch_outputs[m_name] = sr
                
                # Multiply by batch_size to accumulate true sums
                results[m_name]["psnr"] += calculate_psnr(sr, hr).item() * batch_size
                results[m_name]["ssim"] += calculate_ssim(sr, hr).item() * batch_size
                
            # Perform visualization slicing manually 
            for b in range(batch_size):
                if vis_count < args.vis_samples:
                    # Slice with [b:b+1] to keep tensor dimensionality (1, C, H, W)
                    lr_single = lr[b:b+1]
                    hr_single = hr[b:b+1]
                    sr_single_dict = {m: batch_outputs[m][b:b+1] for m in models.keys()}
                    
                    visualize_and_save(vis_count, lr_single, hr_single, sr_single_dict, vis_dir)
                    vis_count += 1
            
            total_samples += batch_size

    # Average metrics
    for m in models.keys():
        results[m]["psnr"] /= total_samples
        results[m]["ssim"] /= total_samples

    # 4. Print comparison table
    print("\n" + "="*40)
    print(f"{'Model':<15} {'PSNR (dB)':<10} {'SSIM':<10}")
    print("-" * 40)
    for m in models.keys():
        print(f"{m:<15} {results[m]['psnr']:<10.2f} {results[m]['ssim']:<10.4f}")
    print("="*40 + "\n")

    # 5. Save results to disk
    res_dir = Path(cfg.paths.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    
    json_path = res_dir / "results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=4)
        
    csv_path = res_dir / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "PSNR", "SSIM"])
        for m in models.keys():
            writer.writerow([m, f"{results[m]['psnr']:.4f}", f"{results[m]['ssim']:.4f}"])

    print(f"Saved metric output to     : {json_path}")
    print(f"Saved tabular outputs to   : {csv_path}")
    print(f"Saved {vis_count} visualizations to : {vis_dir}")


if __name__ == "__main__":
    main()
