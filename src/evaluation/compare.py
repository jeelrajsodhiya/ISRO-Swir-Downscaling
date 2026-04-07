"""
src/evaluation/compare.py
-------------------------
Routines for benchmarking and comparing multiple SR models directly.
Provides consolidated outputs scaling from quantitative metrics.
"""

from typing import Dict, Any
import logging

from torch.utils.data import DataLoader

from .evaluator import Evaluator

logger = logging.getLogger(__name__)


def compare_models(models_dict: Dict[str, Any], dataloader: DataLoader, device: str = "cpu") -> Dict[str, Dict[str, float]]:
    """
    Evaluate multiple models and compile their final aggregated metrics.
    
    Args:
        models_dict: A dictionary mapping model names to PyTorch nn.Module loaded checks. 
                     {"srcnn": srcnn_model, "unet": unet_model}
        dataloader: Test or Val DataLoader source.
        device: Device execution state context.
        
    Returns:
        Dictionary of form:
        {
          "srcnn": {"psnr": 28.5, "ssim": 0.91},
          "unet": {"psnr": 30.2, "ssim": 0.94}
        }
    """
    results = {}
    
    logger.info("Initializing comprehensive model comparative evaluation.")
    
    for model_name, model in models_dict.items():
        logger.info(f"Evaluating {model_name}...")
        evaluator = Evaluator(model, device=device)
        metrics = evaluator.evaluate(dataloader)
        results[model_name] = metrics
        
    # Standard format printing
    _print_comparison_table(results)
    return results


def _print_comparison_table(results: Dict[str, Dict[str, float]]):
    """Render a clean CLI representation similar to scholarly tables."""
    print("\n" + "="*40)
    print(f"{'Model':<15} {'PSNR (dB)':<10} {'SSIM':<10}")
    print("-" * 40)
    for model_name, metrics in results.items():
        psnr = f"{metrics.get('psnr', 0):.2f}"
        ssim = f"{metrics.get('ssim', 0):.4f}"
        print(f"{model_name.upper():<15} {psnr:<10} {ssim:<10}")
    print("="*40 + "\n")
