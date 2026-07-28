"""TerraMind inference and the metric extraction that feeds the three scorers.

The analyzer wraps terratorch's TerraMind generation registry. Everything below
`extract_lulc_classes` is a pure array function so the metrics can be tested
without loading a multi-gigabyte model.
"""
import io
import sys

import numpy as np

from dsi_command_center.core.lulc import (
    DISTURBANCE_CLASSES, FLOODED_VEG_CLASS, PIXEL_AREA_HA, WATER_CLASS,
)
from geo_core.change_detection import compute_footprint_growth
from geo_core.composite_score import (
    compute_boundary_excursion, compute_disturbance_pressure,
)


def select_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class CommandCenterAnalyzer:
    """Wraps TerraMind generation models for the command-center pipeline.

    Mirrors dsi_demo.dsi_analysis.DSITerraMindAnalyzer rather than importing it,
    because the two apps deploy as independent Spaces and must not couple.

    `s2l2a_offset` declares the DN offset baked into our Sentinel-2 L2A input
    before it reaches TerraMind's standardization, exactly like the official
    reference (see notebooks/terramind_generation.ipynb: `offset={'S2L2A':
    1000}  # Optional offset in your data. The offset is also applied to the
    generation.`). Sentinel-2 processing baseline 04.00 (in effect from
    2022-01-25 onward) adds a +1000 DN "BOA offset" to L2A reflectance so
    dark pixels don't clip at zero; true reflectance is `(DN - offset) /
    10000`. Every scene this pipeline fetches comes from the Element84
    earth-search `sentinel-2-l2a` STAC collection (geo_core/s2_ingest.py)
    over date ranges 2023-06-01/2023-12-31 and 2025-06-01/2026-06-30
    (pipeline/fetch_imagery.py), all well after that cutover. Verified
    directly against one of our own scenes' STAC item
    (S2A_48MUA_20260602_0_L2A): `earthsearch:boa_offset_applied: True`,
    `s2:processing_baseline: 05.12`, and `raster:bands` giving `scale:
    0.0001, offset: -0.1` -- i.e. `(DN - 1000) / 10000`. Feeding TerraMind
    raw DN without declaring this offset shifts every band by +1000 relative
    to what the pretraining statistics assume. Default 1000 is therefore
    correct for this pipeline's imagery; pass 0 (or None) only if a caller
    supplies scenes from before the 2022-01-25 baseline-04.00 cutover, which
    do not carry the offset.
    """

    def __init__(self, model_size="base", device=None, timesteps=10, s2l2a_offset=1000):
        self.device = device or select_device()
        self.model_size = model_size
        self.timesteps = timesteps
        self.s2l2a_offset = s2l2a_offset
        self._models = {}
        print(f"[dsi-cc] Device: {self.device} | terramind_v1_{model_size}_generate")

    def _get_model(self, input_modalities, output_modalities):
        from terratorch.registry import FULL_MODEL_REGISTRY

        key = (tuple(input_modalities), tuple(output_modalities))
        if key not in self._models:
            build_kwargs = dict(
                modalities=input_modalities, output_modalities=output_modalities,
                pretrained=True, standardize=True,
            )
            if self.s2l2a_offset and "S2L2A" in input_modalities:
                build_kwargs["offset"] = {"S2L2A": self.s2l2a_offset}
            model = FULL_MODEL_REGISTRY.build(
                f"terramind_v1_{self.model_size}_generate", **build_kwargs,
            )
            self._models[key] = model.to(self.device).eval()
        return self._models[key]

    def generate(self, input_tensor, input_modality="S2L2A", output_modalities=None):
        import torch

        output_modalities = output_modalities or ["LULC"]
        model = self._get_model([input_modality], output_modalities)

        with torch.no_grad():
            original_stderr = sys.stderr
            try:
                sys.stderr = io.StringIO()  # terratorch's progress bars are noisy in batch
                return model(input_tensor.to(self.device),
                             verbose=False, timesteps=self.timesteps)
            finally:
                sys.stderr = original_stderr

    def classify_pair(self, t0_tensor, t1_tensor):
        """Classify both dates, returning (lulc_t0, lulc_t1) as 2D class maps."""
        return (
            extract_lulc_classes(self.generate(t0_tensor)),
            extract_lulc_classes(self.generate(t1_tensor)),
        )


def extract_lulc_classes(lulc_tensor):
    """Reduce whatever TerraMind returned to a 2D array of class IDs.

    Handles: a 4D logit batch (batch, classes, h, w), a 3D unbatched logit
    stack (classes, h, w), an already-classified 2D class map, a dict of
    named outputs (e.g. generate()'s {"LULC": tensor}), and a torch tensor
    in any of the above shapes.
    """
    data = lulc_tensor
    if hasattr(data, "detach"):
        data = data.detach().cpu().numpy()
    if isinstance(data, dict):
        data = next(iter(data.values()))
        if hasattr(data, "detach"):
            data = data.detach().cpu().numpy()
    data = np.asarray(data)

    if data.ndim == 4:      # (batch, classes, h, w)
        return data[0].argmax(axis=0)
    if data.ndim == 3:      # (classes, h, w)
        return data.argmax(axis=0)
    return data             # already (h, w)


def _fraction_pct(mask):
    return round(float(mask.sum()) / mask.size * 100.0, 1) if mask.size else 0.0


def site_change_metrics(lulc_t0, lulc_t1, boundary_mask=None):
    """Extract the four use case 2 components from a classified date pair.

    `excursion_pct` is `None`, not `0.0`, when `boundary_mask` is `None` --
    that is this function's signal that the component is ABSENT (no licensed
    boundary polygon was supplied to measure against), not that excursion was
    MEASURED at zero. `usecases.uc2_landuse_change.review_priority` reads
    that `None` and drops the component from the weighted composite instead
    of treating a missing measurement as a clean bill of health.
    """
    growth = compute_footprint_growth(
        lulc_t0, lulc_t1, PIXEL_AREA_HA, DISTURBANCE_CLASSES)
    new_mask = growth["new_disturbance_mask"]

    pressure = compute_disturbance_pressure(new_mask)
    pressure_mean = round(float(pressure.mean()), 1)

    if boundary_mask is None:
        excursion_pct = None
    else:
        excursion_pct = compute_boundary_excursion(
            new_mask, boundary_mask, PIXEL_AREA_HA)["outside_pct"]

    stress_now = np.isin(lulc_t1, [FLOODED_VEG_CLASS])
    stress_before = np.isin(lulc_t0, [FLOODED_VEG_CLASS])
    stress_pct = max(0.0, _fraction_pct(stress_now) - _fraction_pct(stress_before))

    return {
        "growth_ha": growth["growth_ha"],
        "growth_pct": growth["growth_pct"],
        "pressure_mean": pressure_mean,
        "excursion_pct": excursion_pct,
        "stress_pct": stress_pct,
        "new_disturbance_mask": new_mask,
    }


def eo_signal_for_site(lulc_t1):
    """0-100 observed-condition signal: standing water plus flooded vegetation.

    Feeds `eo_signals` in use case 1. This is the measurement that escalates a
    static susceptibility band into an active corridor warning.
    """
    observed = np.isin(lulc_t1, [WATER_CLASS, FLOODED_VEG_CLASS])
    return min(100.0, _fraction_pct(observed))


def port_metrics(lulc_t0, lulc_t1, coastal_susceptibility, access_exposure):
    """Extract the three use case 3 components for one export terminal.

    `yard_change_pct` is an AREA PROXY for loading activity, not a pile or
    vessel count. `coastal_flood_pct` fuses observed water with the registry's
    coastal susceptibility band, so a dry port in a high-susceptibility zone
    still registers, and an observed flood dominates regardless of band.

    `access_exposure` is `None`, not a fabricated scalar, when no
    access-corridor exposure measurement exists for this build -- there is
    currently no vehicle, queue, or approach-corridor detection anywhere in
    this pipeline. `usecases.uc3_port_bottleneck.bottleneck_score` reads that
    `None` and drops the component from the weighted composite instead of
    treating an unmeasured corridor as a clear one.
    """
    growth = compute_footprint_growth(
        lulc_t0, lulc_t1, PIXEL_AREA_HA, DISTURBANCE_CLASSES)
    yard_change_pct = min(100.0, growth["growth_pct"])

    observed_water_pct = _fraction_pct(np.isin(lulc_t1, [WATER_CLASS, FLOODED_VEG_CLASS]))
    coastal_flood_pct = min(100.0, max(observed_water_pct,
                                       0.5 * float(coastal_susceptibility)))

    return {
        "yard_change_pct": round(yard_change_pct, 1),
        "coastal_flood_pct": round(coastal_flood_pct, 1),
        "access_exposure": (None if access_exposure is None
                            else round(float(access_exposure), 1)),
    }
