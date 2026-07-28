"""Tests for CommandCenterAnalyzer's TerraMind wiring: the S2L2A offset and
the diffusion timestep count. These mock terratorch's registry so they run
without downloading or loading the multi-gigabyte pretrained model.
"""
from unittest.mock import MagicMock, patch

from dsi_command_center.pipeline.analyze import CommandCenterAnalyzer


def _analyzer(**kwargs):
    with patch("dsi_command_center.pipeline.analyze.select_device", return_value="cpu"):
        return CommandCenterAnalyzer(**kwargs)


def test_default_timesteps_matches_the_official_notebook():
    """notebooks/terramind_generation.ipynb calls model(..., timesteps=10)."""
    assert _analyzer().timesteps == 10


def test_default_s2l2a_offset_is_a_thousand():
    """This pipeline's imagery carries Sentinel-2 processing baseline 04.00's
    +1000 BOA offset (see CommandCenterAnalyzer's docstring for the STAC
    evidence), so the default must declare it rather than silently ignore it."""
    assert _analyzer().s2l2a_offset == 1000


def test_timesteps_is_overridable():
    assert _analyzer(timesteps=6).timesteps == 6


def test_get_model_declares_the_s2l2a_offset_to_the_registry():
    analyzer = _analyzer()
    fake_registry = MagicMock()
    fake_registry.build.return_value = MagicMock()

    with patch("terratorch.registry.FULL_MODEL_REGISTRY", fake_registry):
        analyzer._get_model(["S2L2A"], ["LULC"])

    _, kwargs = fake_registry.build.call_args
    assert kwargs["offset"] == {"S2L2A": 1000}


def test_get_model_omits_offset_when_disabled():
    """A caller feeding pre-baseline-04.00 scenes (before 2022-01-25) needs
    the offset off; disabling it must not send a stale offset={'S2L2A': 0}
    that would still perturb standardization."""
    analyzer = _analyzer(s2l2a_offset=0)
    fake_registry = MagicMock()
    fake_registry.build.return_value = MagicMock()

    with patch("terratorch.registry.FULL_MODEL_REGISTRY", fake_registry):
        analyzer._get_model(["S2L2A"], ["LULC"])

    _, kwargs = fake_registry.build.call_args
    assert "offset" not in kwargs


def test_get_model_omits_offset_for_non_s2l2a_input():
    """The offset only means something for S2L2A; declaring it for any other
    input modality would just trigger terratorch's "ignoring offset" warning."""
    analyzer = _analyzer()
    fake_registry = MagicMock()
    fake_registry.build.return_value = MagicMock()

    with patch("terratorch.registry.FULL_MODEL_REGISTRY", fake_registry):
        analyzer._get_model(["S1GRD"], ["LULC"])

    _, kwargs = fake_registry.build.call_args
    assert "offset" not in kwargs


def test_generate_passes_the_configured_timesteps_to_the_model_call():
    import numpy as np
    import torch

    analyzer = _analyzer(timesteps=3)
    fake_model = MagicMock(return_value={"LULC": np.zeros((1, 10, 4, 4))})

    with patch.object(analyzer, "_get_model", return_value=fake_model):
        analyzer.generate(torch.zeros((1, 12, 4, 4)))

    _, kwargs = fake_model.call_args
    assert kwargs["timesteps"] == 3
