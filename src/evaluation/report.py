"""
src/evaluation/report.py
------------------------
Utility definitions capturing benchmark conclusions, dumping to CSV, JSON,
or displaying clean visual bar charts for reporting output statuses.
"""

import csv
import json
from pathlib import Path
from typing import Dict, Any

import matplotlib.pyplot as plt


def dump_results_json(results: Dict[str, Dict[str, float]], save_path: str):
    """Serialize evaluated metric dict locally into json formats."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, "w") as f:
        json.dump(results, f, indent=4)
        

def dump_results_csv(results: Dict[str, Dict[str, float]], save_path: str):
    """Transforms evaluated payload logic tracking CSV structural constraints."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Identify dynamic fields via first element evaluation keys
    if not results:
        return
        
    first_key = list(results.keys())[0]
    metric_keys = list(results[first_key].keys())
    
    fieldnames = ["Model"] + metric_keys
    
    with open(path, "w", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for model_name, metrics in results.items():
            row = {"Model": model_name.upper()}
            row.update(metrics)
            writer.writerow(row)


def plot_metric_comparisons(results: Dict[str, Dict[str, float]], save_dir: str):
    """
    Emits structural analytical bar charts demonstrating competitive deltas 
    for PSNR and SSIM independently.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    models = list(results.keys())
    models_display = [m.upper() for m in models]
    
    psnr_scores = [results[m].get("psnr", 0.0) for m in models]
    ssim_scores = [results[m].get("ssim", 0.0) for m in models]
    
    # PSNR Plot
    plt.figure(figsize=(8, 5))
    bars = plt.bar(models_display, psnr_scores, color=['#4C72B0', '#55A868', '#C44E52', '#8172B2'])
    plt.title("Model PSNR Comparison (Higher is Better)")
    plt.ylabel("PSNR (dB)")
    plt.ylim(max(0, min(psnr_scores) - 5), max(psnr_scores) + 5)
    
    # Label top bars accurately
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.1, f'{yval:.2f}', ha='center', va='bottom')
        
    plt.tight_layout()
    plt.savefig(save_dir / "psnr_comparison.png", dpi=150)
    plt.close()
    
    # SSIM Plot
    plt.figure(figsize=(8, 5))
    bars = plt.bar(models_display, ssim_scores, color=['#4C72B0', '#55A868', '#C44E52', '#8172B2'])
    plt.title("Model SSIM Comparison (Higher is Better)")
    plt.ylabel("SSIM Value")
    plt.ylim(max(0.0, min(ssim_scores) - 0.05), min(1.0, max(ssim_scores) + 0.05))
    
    # Label top bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.005, f'{yval:.4f}', ha='center', va='bottom')
        
    plt.tight_layout()
    plt.savefig(save_dir / "ssim_comparison.png", dpi=150)
    plt.close()
