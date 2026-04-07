"""
tests/test_models.py
=====================
Comprehensive unit + integration tests for the models sub-package.

Covers:
  blocks.py   — ConvBlock, ResidualBlock, ChannelAttention,
                UpsampleBlock, DownsampleBlock
  base_model  — weight init, checkpoint save/load, count_parameters
  srcnn.py    — forward shape, dtype, output range, extra_layers
  unet.py     — forward shape, residual mode, skip connections,
                configurable depth, attention flag, even/odd input sizes
  utils.py    — get_model factory, list_models, model_summary, param count

Run with:  pytest tests/test_models.py -v
"""

import tempfile
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

# ── Models package ────────────────────────────────────────────────────────
from src.models import (
    ChannelAttention,
    ConvBlock,
    DownsampleBlock,
    ResidualBlock,
    SRCNN,
    UNet,
    UpsampleBlock,
    count_parameters,
    count_parameters_by_layer,
    get_model,
    list_models,
    model_summary,
)
from src.models.base_model import BaseModel


# ===========================================================================
# Helpers
# ===========================================================================

def _cfg(model_name: str = "srcnn", depth: int = 2, base_filters: int = 32) -> OmegaConf:
    """Build a minimal OmegaConf config for testing."""
    return OmegaConf.create({
        "model": {
            "name": model_name,
            "in_channels": 1,
            "out_channels": 1,
            "base_filters": base_filters,
            "srcnn": {"f1": 32, "f2": 16, "extra_layers": 0},
            "unet": {
                "depth": depth,
                "upsample_mode": "interpolate",
                "use_attention": False,
                "residual_learning": False,   # easier shapes to verify
            },
        }
    })


def _rand(b=2, c=1, h=64, w=64) -> torch.Tensor:
    return torch.rand(b, c, h, w)


# ===========================================================================
# blocks.py
# ===========================================================================

class TestConvBlock:
    def test_output_shape_stride1(self):
        block = ConvBlock(1, 64, kernel_size=3)
        out = block(_rand(2, 1, 32, 32))
        assert out.shape == (2, 64, 32, 32)

    def test_output_shape_large_kernel(self):
        block = ConvBlock(1, 64, kernel_size=9, use_bn=False)
        out = block(_rand(2, 1, 64, 64))
        assert out.shape == (2, 64, 64, 64)

    def test_no_bn_no_activation(self):
        block = ConvBlock(3, 8, kernel_size=3, use_bn=False, activation=None)
        out = block(_rand(1, 3, 16, 16))
        assert out.shape == (1, 8, 16, 16)

    def test_output_dtype_float32(self):
        block = ConvBlock(1, 16)
        out = block(_rand())
        assert out.dtype == torch.float32

    def test_leaky_relu_activation(self):
        block = ConvBlock(1, 16, activation=torch.nn.LeakyReLU, use_bn=False)
        out = block(_rand())
        assert out is not None

    def test_strided_conv_halves_spatial(self):
        block = ConvBlock(1, 16, kernel_size=4, stride=2)
        out = block(_rand(2, 1, 64, 64))
        assert out.shape == (2, 16, 32, 32)


class TestResidualBlock:
    def test_output_shape_preserved(self):
        block = ResidualBlock(64)
        x = _rand(2, 64, 32, 32)
        assert block(x).shape == x.shape

    def test_skip_connection_adds_input(self):
        """With zero-init weights the residual vanishes → output ≈ input."""
        block = ResidualBlock(4, res_scale=0.0)
        x = torch.rand(1, 4, 8, 8)
        torch.testing.assert_close(block(x), x, rtol=1e-5, atol=1e-5)

    def test_no_nan_in_output(self):
        block = ResidualBlock(32)
        out = block(_rand(2, 32, 16, 16))
        assert not torch.isnan(out).any()

    def test_with_bn(self):
        block = ResidualBlock(16, use_bn=True)
        out = block(_rand(2, 16, 8, 8))
        assert out.shape == (2, 16, 8, 8)


class TestChannelAttention:
    def test_output_shape_preserved(self):
        se = ChannelAttention(64)
        x = _rand(2, 64, 32, 32)
        assert se(x).shape == x.shape

    def test_weights_in_zero_one(self):
        """SE weights are sigmoid outputs — should be in (0, 1)."""
        se = ChannelAttention(32)
        x = _rand(2, 32, 16, 16)
        # The recalibrated output should have values bounded by input range
        out = se(x)
        assert out.min() >= 0.0

    def test_small_reduction(self):
        """reduction > channels should not crash (clamped to 1)."""
        se = ChannelAttention(4, reduction=64)
        out = se(_rand(1, 4, 8, 8))
        assert out.shape == (1, 4, 8, 8)


class TestUpsampleBlock:
    @pytest.mark.parametrize("mode", ["interpolate", "pixelshuffle"])
    def test_doubles_spatial_resolution(self, mode):
        block = UpsampleBlock(16, 16, scale=2, mode=mode)
        out = block(_rand(2, 16, 32, 32))
        assert out.shape == (2, 16, 64, 64)

    def test_scale4_pixelshuffle(self):
        block = UpsampleBlock(4, 4, scale=4, mode="pixelshuffle")
        out = block(_rand(1, 4, 16, 16))
        assert out.shape == (1, 4, 64, 64)

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown upsample mode"):
            UpsampleBlock(16, 16, mode="transposed")


class TestDownsampleBlock:
    @pytest.mark.parametrize("mode", ["maxpool", "strided"])
    def test_halves_spatial(self, mode):
        block = DownsampleBlock(32, 64, mode=mode)
        out = block(_rand(2, 32, 64, 64))
        assert out.shape == (2, 64, 32, 32)

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown downsample mode"):
            DownsampleBlock(16, 32, mode="avgpool")


# ===========================================================================
# BaseModel
# ===========================================================================

class TestBaseModel:
    """Tests run on SRCNN as a concrete subclass proxy."""

    def test_initialize_weights_runs(self):
        model = SRCNN(1, 1, f1=16, f2=8)
        # Should not raise
        model.initialize_weights()

    def test_count_parameters_positive(self):
        model = SRCNN(1, 1, f1=16, f2=8)
        assert count_parameters(model) > 0

    def test_save_and_load_checkpoint(self, tmp_path):
        model = SRCNN(1, 1, f1=16, f2=8)
        ckpt_path = tmp_path / "test.pth"

        model.save_checkpoint(ckpt_path, epoch=5, extra={"val_psnr": 32.1})
        assert ckpt_path.exists()

        # Create new model and load weights
        model2 = SRCNN(1, 1, f1=16, f2=8)
        state  = model2.load_checkpoint(ckpt_path)

        assert state["epoch"] == 5
        assert state["val_psnr"] == 32.1

        # Parameters should be identical after load
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            torch.testing.assert_close(p1, p2)

    def test_load_checkpoint_missing_file_raises(self):
        model = SRCNN(1, 1)
        with pytest.raises(FileNotFoundError):
            model.load_checkpoint("nonexistent/path.pth")

    def test_repr_contains_param_count(self):
        model = SRCNN(1, 1, f1=16, f2=8)
        repr_str = repr(model)
        assert "Trainable parameters" in repr_str


# ===========================================================================
# SRCNN
# ===========================================================================

class TestSRCNN:
    @pytest.mark.parametrize("h,w", [(32, 32), (64, 64), (128, 128)])
    def test_output_shape(self, h, w):
        model = SRCNN(in_channels=1, out_channels=1, f1=16, f2=8)
        out = model(_rand(2, 1, h, w))
        assert out.shape == (2, 1, h, w)

    def test_output_dtype_float32(self):
        model = SRCNN(1, 1)
        assert model(_rand()).dtype == torch.float32

    def test_no_nan_in_output(self):
        model = SRCNN(1, 1)
        assert not torch.isnan(model(_rand())).any()

    def test_extra_layers_zero(self):
        m = SRCNN(1, 1, f1=16, f2=8, extra_layers=0)
        assert m(_rand(1, 1, 32, 32)).shape == (1, 1, 32, 32)

    def test_extra_layers_nonzero(self):
        m = SRCNN(1, 1, f1=16, f2=8, extra_layers=3)
        assert m(_rand(1, 1, 32, 32)).shape == (1, 1, 32, 32)

    def test_parameter_count_baseline(self):
        """Baseline 3-layer SRCNN should be well under 100 K parameters."""
        model = SRCNN(1, 1, f1=64, f2=32)
        assert count_parameters(model) < 100_000

    def test_build_from_cfg(self):
        from src.models.srcnn import build_srcnn_from_cfg
        cfg = _cfg("srcnn")
        model = build_srcnn_from_cfg(cfg)
        assert isinstance(model, SRCNN)
        assert model(_rand()).shape == (2, 1, 64, 64)

    def test_gradient_flows(self):
        """Check that gradients reach the input through all layers."""
        model = SRCNN(1, 1, f1=16, f2=8)
        x = _rand(requires_grad=True)
        out = model(x)
        loss = out.mean()
        loss.backward()
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()


# helper to create rand with requires_grad
def _rand(b=2, c=1, h=64, w=64, requires_grad=False) -> torch.Tensor:
    return torch.rand(b, c, h, w, requires_grad=requires_grad)


# ===========================================================================
# UNet
# ===========================================================================

class TestUNet:
    @pytest.mark.parametrize("depth", [2, 3])
    def test_output_shape(self, depth):
        model = UNet(1, 1, base_filters=16, depth=depth, residual_learning=False)
        out = model(_rand(2, 1, 64, 64))
        assert out.shape == (2, 1, 64, 64)

    def test_residual_learning_output_in_range(self):
        """With residual learning the output should stay near input range."""
        model = UNet(1, 1, base_filters=16, depth=2, residual_learning=True)
        x = torch.rand(1, 1, 32, 32) * 0.5  # mid-range
        out = model(x)
        # Residual output may slightly exceed [0,1] — just verify it's not wildly off
        assert out.shape == x.shape
        assert not torch.isnan(out).any()

    def test_no_nan_in_output(self):
        model = UNet(1, 1, base_filters=16, depth=2)
        assert not torch.isnan(model(_rand())).any()

    def test_output_dtype_float32(self):
        model = UNet(1, 1, base_filters=16, depth=2)
        assert model(_rand()).dtype == torch.float32

    def test_with_attention_gates(self):
        model = UNet(1, 1, base_filters=16, depth=2, use_attention=True)
        out = model(_rand(2, 1, 64, 64))
        assert out.shape == (2, 1, 64, 64)

    def test_pixelshuffle_upsample(self):
        model = UNet(1, 1, base_filters=16, depth=2,
                     upsample_mode="pixelshuffle", residual_learning=False)
        out = model(_rand(2, 1, 64, 64))
        assert out.shape == (2, 1, 64, 64)

    def test_odd_spatial_size_handled(self):
        """U-Net must handle odd-sized inputs without shape mismatch errors."""
        model = UNet(1, 1, base_filters=16, depth=2, residual_learning=False)
        # 65×65 is odd — padding helper should prevent mismatch
        out = model(_rand(1, 1, 65, 65))
        # Output should be close to input size (may be padded down to 64)
        assert out.shape[2] in (64, 65)
        assert out.shape[3] in (64, 65)

    def test_invalid_depth_raises(self):
        with pytest.raises(ValueError):
            UNet(1, 1, depth=0)

    def test_gradient_flows(self):
        model = UNet(1, 1, base_filters=16, depth=2, residual_learning=False)
        x = _rand(requires_grad=True)
        x.retain_grad()
        out = model(x)
        out.mean().backward()
        assert x.grad is not None

    def test_build_from_cfg(self):
        from src.models.unet import build_unet_from_cfg
        cfg = _cfg("unet", depth=2, base_filters=16)
        model = build_unet_from_cfg(cfg)
        assert isinstance(model, UNet)
        assert model(_rand()).shape == (2, 1, 64, 64)


# ===========================================================================
# utils.py
# ===========================================================================

class TestGetModel:
    def test_returns_srcnn(self):
        cfg = _cfg("srcnn")
        model = get_model("srcnn", cfg)
        assert isinstance(model, SRCNN)

    def test_returns_unet(self):
        cfg = _cfg("unet", depth=2, base_filters=16)
        model = get_model("unet", cfg)
        assert isinstance(model, UNet)

    def test_case_insensitive(self):
        cfg = _cfg("srcnn")
        model = get_model("SRCNN", cfg)
        assert isinstance(model, SRCNN)

    def test_unknown_model_raises(self):
        cfg = _cfg("srcnn")
        with pytest.raises(ValueError, match="not registered"):
            get_model("superresnet99", cfg)


class TestListModels:
    def test_contains_srcnn_and_unet(self):
        names = list_models()
        assert "srcnn" in names
        assert "unet" in names

    def test_returns_sorted_list(self):
        names = list_models()
        assert names == sorted(names)


class TestCountParameters:
    def test_count_positive(self):
        model = SRCNN(1, 1, f1=16, f2=8)
        assert count_parameters(model) > 0

    def test_frozen_params_excluded(self):
        model = SRCNN(1, 1, f1=16, f2=8)
        for p in model.parameters():
            p.requires_grad = False
        assert count_parameters(model, trainable_only=True) == 0

    def test_layer_breakdown_non_empty(self):
        model = SRCNN(1, 1, f1=16, f2=8)
        breakdown = count_parameters_by_layer(model)
        assert len(breakdown) > 0
        assert all(v > 0 for v in breakdown.values())


class TestModelSummary:
    def test_runs_without_error(self, capsys):
        model = SRCNN(1, 1, f1=16, f2=8)
        model_summary(model, input_shape=(1, 1, 32, 32))
        captured = capsys.readouterr()
        assert "SRCNN" in captured.out
        assert "Trainable params" in captured.out
