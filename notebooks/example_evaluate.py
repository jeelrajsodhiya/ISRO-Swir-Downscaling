"""
notebooks/example_evaluate.py
=============================
Standalone example demonstrating the complete model evaluation process:
1. Loads two mock models matching configured architectures (SRCNN and U-Net).
2. Generates dummy SR outputs for visual comparison.
3. Benchmarks performance on synthetic data generating full console reports.
4. Plots error maps and saves detailed visual grids.
5. Emits quantitative JSON/CSV + bar charts to `outputs/evaluation/`.

Usage:
    python notebooks/example_evaluate.py
"""

import sys
from pathlib import Path
import logging

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Make sure the project root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import build_srcnn_from_cfg, build_unet_from_cfg
from src.evaluation.compare import compare_models
from src.evaluation.visualize import compare_multiple_outputs, show_sr_comparison
from src.evaluation.report import dump_results_json, dump_results_csv, plot_metric_comparisons
from src.utils.config_loader import load_config
from src.utils.logger import get_logger

log = get_logger(__name__, level=logging.INFO)


def _generate_synthetic_dataset(batch_size: int = 4, num_batches: int = 5):
    """Generates a dummy validation dataset returning LR and HR pairs."""
    lr_data = torch.rand(batch_size * num_batches, 1, 64, 64)
    # Give the HR some slight variance to act as target
    hr_data = torch.clamp(lr_data + (torch.rand_like(lr_data) * 0.1), 0, 1)
    
    dataset = TensorDataset(lr_data, hr_data)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def run_evaluation_demo():
    log.info("Starting Evaluation and Comparison Demo...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    # 1. Setup mock models (normally you would use get_model and load_checkpoint)
    cfg = load_config("configs/config.yaml")
    
    log.info("Initializing models...")
    srcnn_model = build_srcnn_from_cfg(cfg).to(device)
    unet_model = build_unet_from_cfg(cfg).to(device)
    
    # Pack them logically into a dictionary tracking comparisons
    models_dict = {
        "srcnn": srcnn_model,
        "unet": unet_model
    }

    # 2. Get evaluation data manager
    val_loader = _generate_synthetic_dataset()

    # 3. Formally Compare Architectures
    log.info("Benchmarking models across validation dataloader...")
    results = compare_models(models_dict, dataloader=val_loader, device=device)

    # 4. Save structured Reports
    out_dir = Path("outputs/evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    log.info(f"Exporting evaluation reports to {out_dir}/ ...")
    dump_results_json(results, str(out_dir / "metrics.json"))
    dump_results_csv(results, str(out_dir / "metrics.csv"))
    plot_metric_comparisons(results, str(out_dir))

    # 5. Visual Rendering Demonstration
    log.info("Generating side-by-side visual error mapping...")
    
    # Grab one patch manually
    lr_samples, hr_samples = next(iter(val_loader))
    lr_img, hr_img = lr_samples[0:1].to(device), hr_samples[0:1].to(device)
    
    # Acquire predictions
    with torch.no_grad():
        srcnn_pred = torch.clamp(srcnn_model(lr_img), 0, 1)
        unet_pred = torch.clamp(unet_model(lr_img), 0, 1)
        
    outputs_dict = {
        "srcnn": srcnn_pred,
        "unet": unet_pred
    }

    # Generate multi grid
    compare_multiple_outputs(
        lr=lr_img,
        outputs_dict=outputs_dict,
        hr=hr_img,
        save_path=out_dir / "models_comparison_grid.png",
        show=False
    )
    
    # Generate detailed 4-panel explicit error map comparing solely unet's behavior
    show_sr_comparison(
        lr=lr_img, 
        sr=unet_pred, 
        hr=hr_img,
        save_path=out_dir / "unet_error_map.png",
        show=False
    )
    
    log.info("Demo complete. Please inspect `outputs/evaluation/` manually for results/images.")

if __name__ == "__main__":
    run_evaluation_demo()
