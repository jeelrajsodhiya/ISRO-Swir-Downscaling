"""
src/utils/config_loader.py
---------------------------
Purpose:
    Load and merge YAML config files using OmegaConf.
    Returns a DotConfig object accessible via dot-notation
    (cfg.training.lr) instead of dict subscripts.
"""

from pathlib import Path

from omegaconf import DictConfig, OmegaConf  # type: ignore


def load_config(config_path: str | Path = "configs/config.yaml") -> DictConfig:
    """
    Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        OmegaConf DictConfig with dot-notation access.

    Raises:
        FileNotFoundError: if config_path does not exist.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    cfg = OmegaConf.load(config_path)
    return cfg


def merge_configs(base: DictConfig, overrides: DictConfig) -> DictConfig:
    """
    Merge an override config on top of a base config.
    Useful for experiment-specific overrides without modifying the base.

    Args:
        base:      Base OmegaConf DictConfig.
        overrides: Override DictConfig (values take precedence).

    Returns:
        Merged DictConfig.
    """
    return OmegaConf.merge(base, overrides)
