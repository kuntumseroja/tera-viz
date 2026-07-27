"""
DSI TerraMind Analysis Engine.

Split into pure `_score_*` functions (unit-tested without a GPU or model
weights) and the DSITerraMindAnalyzer class (Task 9) that calls TerraMind and
delegates to these functions.
"""
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import hex2color, LinearSegmentedColormap
from terratorch.registry import FULL_MODEL_REGISTRY

from geo_core.change_detection import (
    compute_class_area_delta,
    compute_footprint_growth,
    compute_forest_loss,
)
from geo_core.composite_score import (
    compute_boundary_excursion,
    compute_composite_risk,
    compute_disturbance_pressure,
)
from dsi_demo.dsi_config import DISTURBANCE_CLASSES, FOREST_CLASS, PIXEL_AREA_HA

# ---------------------------------------------------------------------------
# Visualization helpers (ported from pln_demo/pln_analysis.py:21-119)
# ---------------------------------------------------------------------------
COLORBLIND_HEX = [
    "#000000", "#3171AD", "#469C76", "#83CA70", "#EAE159",
    "#C07CB8", "#C19368", "#6FB2E4", "#F1F1F1", "#C66526",
]
COLORBLIND_RGB = [hex2color(h) for h in COLORBLIND_HEX]
LULC_CMAP = LinearSegmentedColormap.from_list("lulc", COLORBLIND_RGB, N=10)
LULC_CLASS_NAMES = [
    "No Data", "Water", "Trees", "Grass", "Flooded Veg",
    "Crops", "Scrub", "Built Area", "Bare Ground", "Snow/Ice",
]


def select_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def s2_to_rgb(data, gamma=0.7):
    if isinstance(data, torch.Tensor):
        data = data.cpu().numpy()
    if data.ndim == 4:
        data = data[0]
    rgb = data[[3, 2, 1]].transpose((1, 2, 0))
    lo, hi = np.quantile(rgb, [0.0, 0.99])
    lo = max(lo, 0)
    hi = max(hi, 2000)
    rgb = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
    if gamma:
        rgb = np.power(rgb, gamma)
    return (rgb * 255).round().astype(np.uint8)


def lulc_to_rgb(data, num_classes=10):
    if isinstance(data, torch.Tensor):
        data = data.cpu().numpy()
    while data.ndim > 2:
        if data.shape[0] == num_classes:
            data = data.argmax(axis=0)
        else:
            data = data[0]
    rgb = LULC_CMAP(data / (num_classes - 1))[:, :, :3]
    return (rgb * 255).round().clip(0, 255).astype(np.uint8)


def _extract_lulc_classes(lulc_tensor):
    """Convert a generated LULC tensor (10 softmax channels, or already
    argmaxed) to a 2D class-ID array."""
    lulc_data = lulc_tensor.cpu().numpy()
    if lulc_data.ndim == 4:
        lulc_data = lulc_data[0]
    if lulc_data.shape[0] == 10:
        return lulc_data.argmax(axis=0)
    return lulc_data[0] if lulc_data.ndim == 3 else lulc_data


def _score_export_plausibility(
    lulc_t0, lulc_t1, declared_volume_tonnes, yield_factor_tonnes_per_ha,
    boundary_mask=None, discrepancy_threshold_pct=25.0,
):
    """
    Cross-check a declared export volume against satellite-observed
    disturbed-footprint growth between two dates.

    Args:
        lulc_t0: 2D LULC class array, baseline date
        lulc_t1: 2D LULC class array, current date
        declared_volume_tonnes: exporter-declared production for the period
        yield_factor_tonnes_per_ha: assumed tonnes of production per hectare
            of newly-disturbed footprint (commodity/site-specific estimate)
        boundary_mask: optional 2D bool array restricting analysis to a
            licensed concession boundary
        discrepancy_threshold_pct: |discrepancy| at or above this flags for review

    Returns:
        dict with footprint_growth_ha, estimated_volume_tonnes,
        declared_volume_tonnes, discrepancy_pct, flagged, new_disturbance_mask
    """
    if boundary_mask is not None:
        lulc_t0 = np.where(boundary_mask, lulc_t0, -1)
        lulc_t1 = np.where(boundary_mask, lulc_t1, -1)

    growth = compute_footprint_growth(lulc_t0, lulc_t1, PIXEL_AREA_HA, DISTURBANCE_CLASSES)
    estimated_volume_tonnes = round(growth["growth_ha"] * yield_factor_tonnes_per_ha, 1)

    if estimated_volume_tonnes > 0:
        discrepancy_pct = round(
            (declared_volume_tonnes - estimated_volume_tonnes) / estimated_volume_tonnes * 100, 1
        )
    else:
        discrepancy_pct = 0.0 if declared_volume_tonnes == 0 else 100.0

    flagged = abs(discrepancy_pct) >= discrepancy_threshold_pct

    return {
        "footprint_growth_ha": growth["growth_ha"],
        "estimated_volume_tonnes": estimated_volume_tonnes,
        "declared_volume_tonnes": declared_volume_tonnes,
        "discrepancy_pct": discrepancy_pct,
        "flagged": flagged,
        "new_disturbance_mask": growth["new_disturbance_mask"],
    }


def _score_deforestation_risk(lulc_baseline, lulc_current, estate_boundary_mask):
    """
    Detect forest-to-plantation conversion inside an estate boundary since a
    fixed baseline date (e.g. the EUDR cutoff), for deforestation-free CPO
    certification.
    """
    lulc_baseline_masked = np.where(estate_boundary_mask, lulc_baseline, -1)
    lulc_current_masked = np.where(estate_boundary_mask, lulc_current, -1)

    loss = compute_forest_loss(lulc_baseline_masked, lulc_current_masked, PIXEL_AREA_HA, FOREST_CLASS)
    compliant = loss["forest_loss_ha"] == 0.0

    return {**loss, "eudr_status": "COMPLIANT" if compliant else "NON_COMPLIANT"}


def _score_stockpile_activity(lulc_t0, lulc_t1, port_boundary_mask, stockpile_class=8):
    """
    Track coal stockpile footprint change at an export terminal as a proxy
    for loading/shipment activity.

    NOTE: TerraMind's 10m resolution cannot resolve individual vessels or
    discrete stockpile piles. This is an area-based proxy (bare-ground extent
    within the port boundary), not vessel detection — flagged in the UI too.
    """
    delta = compute_class_area_delta(
        lulc_t0, lulc_t1, stockpile_class, PIXEL_AREA_HA, region_mask=port_boundary_mask
    )
    if delta["delta_ha"] > 0:
        activity = "ACCUMULATION"
    elif delta["delta_ha"] < 0:
        activity = "DEPLETION (likely shipment)"
    else:
        activity = "NO_CHANGE"

    return {**delta, "activity": activity}


def _score_concession_compliance(lulc_current, concession_boundary_mask, weights=None):
    """
    Detect disturbance outside a licensed concession/estate boundary and fuse
    it with a proximity-pressure map into a composite compliance risk score.
    """
    disturbed_mask = np.isin(lulc_current, list(DISTURBANCE_CLASSES))
    excursion = compute_boundary_excursion(disturbed_mask, concession_boundary_mask, PIXEL_AREA_HA)

    pressure_map = compute_disturbance_pressure(excursion["excursion_mask"])
    excursion_score_map = np.where(excursion["excursion_mask"], 100.0, 0.0).astype(np.float32)

    composite = compute_composite_risk(
        {"excursion": excursion_score_map, "disturbance_pressure": pressure_map},
        weights or {"excursion": 0.6, "disturbance_pressure": 0.4},
    )

    return {
        **excursion,
        "composite_map": composite["composite_map"],
        "risk_category": composite["risk_category"],
    }


# ---------------------------------------------------------------------------
# TerraMind model wrapper (ported from pln_demo/pln_analysis.py:154-230)
# ---------------------------------------------------------------------------
class DSITerraMindAnalyzer:
    """Wraps TerraMind generation models for DSI export-governance analysis."""

    def __init__(self, model_size="base", device=None, timesteps=10):
        self.device = device or select_device()
        self.model_size = model_size
        self.timesteps = timesteps
        self._models = {}
        print(f"[DSI Analyzer] Device: {self.device} | Model: terramind_v1_{model_size}_generate")

    def _get_model(self, input_modalities, output_modalities):
        key = (tuple(input_modalities), tuple(output_modalities))
        if key not in self._models:
            model = FULL_MODEL_REGISTRY.build(
                f"terramind_v1_{self.model_size}_generate",
                modalities=input_modalities, output_modalities=output_modalities,
                pretrained=True, standardize=True,
            )
            model = model.to(self.device)
            model.eval()
            self._models[key] = model
        return self._models[key]

    def generate(self, input_tensor, input_modality="S2L2A", output_modalities=None, verbose=None):
        if output_modalities is None:
            output_modalities = ["LULC"]
        if verbose is None:
            try:
                import streamlit.runtime.scriptrunner  # noqa: F401
                verbose = False
            except (ImportError, ModuleNotFoundError):
                verbose = True

        model = self._get_model([input_modality], output_modalities)
        input_tensor = input_tensor.to(self.device)

        with torch.no_grad():
            import io
            _orig_stderr = sys.stderr
            try:
                if not verbose:
                    sys.stderr = io.StringIO()
                generated = model(input_tensor, verbose=verbose, timesteps=self.timesteps)
            except BrokenPipeError:
                sys.stderr = io.StringIO()
                generated = model(input_tensor, verbose=False, timesteps=self.timesteps)
            finally:
                sys.stderr = _orig_stderr

        return generated

    def generate_pair(
        self, input_t0, input_t1, output_modalities=None, on_stage=None,
        stage_t0="Generating baseline land cover...",
        stage_t1="Generating current land cover...",
    ):
        """Run `generate` independently on two dates, reusing the cached model.

        `on_stage`, if given, is called with a human-readable label right
        before each generation step — lets the UI show real per-stage
        progress instead of one opaque spinner covering both model calls.
        """
        if on_stage:
            on_stage(stage_t0)
        generated_t0 = self.generate(input_t0, output_modalities=output_modalities)
        if on_stage:
            on_stage(stage_t1)
        generated_t1 = self.generate(input_t1, output_modalities=output_modalities)
        return generated_t0, generated_t1

    def analyze_export_plausibility(
        self, input_t0, input_t1, declared_volume_tonnes, yield_factor_tonnes_per_ha,
        boundary_mask=None, on_stage=None,
    ):
        """Generate bitemporal LULC and score export plausibility (Task 8)."""
        generated_t0, generated_t1 = self.generate_pair(
            input_t0, input_t1, output_modalities=["LULC"], on_stage=on_stage,
            stage_t0="Generating baseline (T0) land cover...",
            stage_t1="Generating current (T1) land cover...",
        )
        lulc_t0 = _extract_lulc_classes(generated_t0["LULC"])
        lulc_t1 = _extract_lulc_classes(generated_t1["LULC"])

        if on_stage:
            on_stage("Computing footprint growth and export plausibility...")
        result = _score_export_plausibility(
            lulc_t0, lulc_t1, declared_volume_tonnes, yield_factor_tonnes_per_ha, boundary_mask
        )
        result["lulc_t0"] = generated_t0["LULC"]
        result["lulc_t1"] = generated_t1["LULC"]
        result["s2_t0"] = input_t0
        result["s2_t1"] = input_t1
        return result

    def analyze_concession_compliance(
        self, input_current, concession_boundary_mask, weights=None, on_stage=None,
    ):
        """Generate current LULC and score boundary compliance risk (Task 15)."""
        if on_stage:
            on_stage("Generating current land cover...")
        generated = self.generate(input_current, output_modalities=["LULC"])
        lulc_current = _extract_lulc_classes(generated["LULC"])

        if on_stage:
            on_stage("Computing boundary excursion and compliance risk...")
        result = _score_concession_compliance(lulc_current, concession_boundary_mask, weights)
        result["lulc_current"] = generated["LULC"]
        result["s2_current"] = input_current
        return result

    def analyze_deforestation_risk(
        self, input_baseline, input_current, estate_boundary_mask, on_stage=None,
    ):
        """Generate baseline/current LULC and score EUDR deforestation risk (Task 11)."""
        generated_baseline, generated_current = self.generate_pair(
            input_baseline, input_current, output_modalities=["LULC"], on_stage=on_stage,
            stage_t0="Generating baseline land cover...",
            stage_t1="Generating current land cover...",
        )
        lulc_baseline = _extract_lulc_classes(generated_baseline["LULC"])
        lulc_current = _extract_lulc_classes(generated_current["LULC"])

        if on_stage:
            on_stage("Computing forest loss and EUDR compliance...")
        result = _score_deforestation_risk(lulc_baseline, lulc_current, estate_boundary_mask)
        result["lulc_baseline"] = generated_baseline["LULC"]
        result["lulc_current"] = generated_current["LULC"]
        result["s2_baseline"] = input_baseline
        result["s2_current"] = input_current
        return result

    def analyze_stockpile_activity(self, input_t0, input_t1, port_boundary_mask, on_stage=None):
        """Generate bitemporal LULC and score stockpile area change (Task 13)."""
        generated_t0, generated_t1 = self.generate_pair(
            input_t0, input_t1, output_modalities=["LULC"], on_stage=on_stage,
            stage_t0="Generating baseline (T0) land cover...",
            stage_t1="Generating current (T1) land cover...",
        )
        lulc_t0 = _extract_lulc_classes(generated_t0["LULC"])
        lulc_t1 = _extract_lulc_classes(generated_t1["LULC"])

        if on_stage:
            on_stage("Computing stockpile area change...")
        result = _score_stockpile_activity(lulc_t0, lulc_t1, port_boundary_mask)
        result["lulc_t0"] = generated_t0["LULC"]
        result["lulc_t1"] = generated_t1["LULC"]
        result["s2_t0"] = input_t0
        result["s2_t1"] = input_t1
        return result
