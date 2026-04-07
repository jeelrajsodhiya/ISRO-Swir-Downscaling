"""
src/models/utils.py
====================
Purpose:
    Model registry utilities — factory function, parameter counting,
    and model summary helpers.

    This is the primary interface between the training loop and the
    model zoo.  Adding a new architecture means:
        1. Implement it (inheriting BaseModel).
        2. Add one entry to MODEL_REGISTRY below.
        3. Reference it in config.yaml → model.name.

Public API:
    get_model(name, cfg)      — instantiate a model by name
    count_parameters(model)   — parameter count breakdown
    model_summary(model, ...)  — print layer-by-layer shape table
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple, Type

import torch
import torch.nn as nn

from .base_model import BaseModel
from .srcnn import SRCNN, build_srcnn_from_cfg
from .unet import UNet, build_unet_from_cfg
from .usrcn import USRCN, build_usrcn_from_cfg
from .esrgan import ESRGANGenerator, build_esrgan_from_cfg
from .swinir import SwinIR, build_swinir_from_cfg

logger = logging.getLogger(__name__)


# ===========================================================================
# Model registry
# ===========================================================================

#: Maps config ``model.name`` string → (class, cfg_builder) tuples.
#: To register a new model:
#:   1. Import it at the top of this file.
#:   2. Add an entry: "mymodel": (MyModel, build_mymodel_from_cfg)
#:   3. Reference ``model.name: mymodel`` in config.yaml.
_REGISTRY: Dict[str, Tuple[Type[BaseModel], callable]] = {
    "srcnn":   (SRCNN,           build_srcnn_from_cfg),
    "unet":    (UNet,            build_unet_from_cfg),
    "usrcn":   (USRCN,           build_usrcn_from_cfg),
    "esrgan":  (ESRGANGenerator, build_esrgan_from_cfg),
    "swinir":  (SwinIR,          build_swinir_from_cfg),
}


def get_model(name: str, cfg) -> BaseModel:
    """
    Instantiate a super-resolution model by name using the project config.

    Args:
        name: Model identifier string (e.g. ``'srcnn'``, ``'unet'``).
              Case-insensitive.
        cfg:  OmegaConf DictConfig.  The entire cfg object is passed to the
              model-specific builder so each architecture can read its own
              sub-config section.

    Returns:
        Instantiated and weight-initialised ``BaseModel`` subclass.

    Raises:
        ValueError: If ``name`` is not in the registry.

    Example:
        >>> cfg = load_config("configs/config.yaml")
        >>> model = get_model("unet", cfg)
        >>> type(model)
        <class 'src.models.unet.UNet'>
    """
    key = name.strip().lower()
    if key not in _REGISTRY:
        raise ValueError(
            f"Model '{name}' is not registered. "
            f"Available models: {list(_REGISTRY.keys())}\n"
            "To add a new model, update MODEL_REGISTRY in src/models/utils.py."
        )
    _cls, builder = _REGISTRY[key]
    model = builder(cfg)
    logger.info(
        "Built model '%s' | params: %s",
        key,
        f"{count_parameters(model):,}",
    )
    return model


def list_models() -> list[str]:
    """
    Return a sorted list of all registered model names.

    Returns:
        List of model name strings (e.g. ``['srcnn', 'unet']``).
    """
    return sorted(_REGISTRY.keys())


# ===========================================================================
# Parameter counting
# ===========================================================================

def count_parameters(
    model: nn.Module,
    trainable_only: bool = True,
) -> int:
    """
    Count the number of parameters in a model.

    Args:
        model:          Any ``nn.Module``.
        trainable_only: If True (default), count only parameters with
                        ``requires_grad=True``.

    Returns:
        Total integer parameter count.

    Example:
        >>> model = SRCNN(in_channels=1, out_channels=1)
        >>> count_parameters(model)
        57_408
    """
    return sum(
        p.numel()
        for p in model.parameters()
        if not trainable_only or p.requires_grad
    )


def count_parameters_by_layer(model: nn.Module) -> Dict[str, int]:
    """
    Break down parameter count by named submodule.

    Useful for identifying which layers dominate memory / computation.

    Args:
        model: Any ``nn.Module``.

    Returns:
        Dict mapping module path → parameter count.
        Only non-zero entries are included.

    Example:
        >>> breakdown = count_parameters_by_layer(unet)
        >>> for name, count in breakdown.items():
        ...     print(f"{name:40s} {count:>10,}")
    """
    breakdown: Dict[str, int] = {}
    for name, module in model.named_modules():
        params = sum(p.numel() for p in module.parameters(recurse=False))
        if params > 0:
            breakdown[name] = params
    return breakdown


# ===========================================================================
# Model summary
# ===========================================================================

def model_summary(
    model: nn.Module,
    input_shape: Tuple[int, ...] = (1, 1, 64, 64),
    device: Optional[torch.device] = None,
    max_depth: int = 3,
) -> None:
    """
    Print a concise layer-by-layer output-shape table (no external deps).

    Registers forward hooks on each child module, runs a dummy forward pass,
    and prints the captured output shapes.

    Args:
        model:       Model to summarise.
        input_shape: Input tensor shape including batch dim. Default: (1,1,64,64).
        device:      Device to run the dummy pass on (default: CPU).
        max_depth:   Maximum module nesting depth to print. Default: 3.

    Example:
        >>> model_summary(UNet(1, 1, base_filters=32, depth=2))
        ┌─────────────────────────────────────────────────────────────────┐
        │  Model: UNet  │  Trainable params: 488,641                      │
        ├───── Layer ─────────────────┬── Output shape ──┬── Params ──────┤
        │ stem                        │ (1, 32, 64, 64)  │       37,056   │
        │ encoders.0                  │ (1, 64, 32, 32)  │      147,712   │
        │ ...                         │ ...              │      ...        │
        └─────────────────────────────┴──────────────────┴────────────────┘
    """
    device = device or torch.device("cpu")
    model  = model.to(device).eval()

    # Collect module paths up to max_depth
    hooks   = []
    records = []

    def _make_hook(name: str, num_params: int):
        def hook(module, inp, out):
            shape = tuple(out.shape) if isinstance(out, torch.Tensor) else "N/A"
            records.append((name, shape, num_params))
        return hook

    for name, module in model.named_modules():
        depth = name.count(".")
        if depth > max_depth or name == "":
            continue
        params = sum(p.numel() for p in module.parameters(recurse=False))
        h = module.register_forward_hook(_make_hook(name, params))
        hooks.append(h)

    with torch.no_grad():
        dummy = torch.zeros(*input_shape, device=device)
        try:
            model(dummy)
        except Exception as exc:
            logger.warning("model_summary forward pass failed: %s", exc)

    for h in hooks:
        h.remove()

    # ── Print ──────────────────────────────────────────────────────────
    total = count_parameters(model)
    sep   = "─" * 68
    print(f"\n{sep}")
    print(f"  Model : {model.__class__.__name__}  │  "
          f"Trainable params: {total:,}")
    print(sep)
    print(f"  {'Layer':<32}{'Output shape':<22}{'Params':>10}")
    print(sep)
    for name, shape, params in records:
        print(f"  {name:<32}{str(shape):<22}{params:>10,}")
    print(sep + "\n")
