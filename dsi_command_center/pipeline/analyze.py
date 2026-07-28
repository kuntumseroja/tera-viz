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


def _fraction_pct(mask, observed_mask=None):
    """What percentage of `observed_mask` (default: every pixel) is True in
    `mask`.

    `observed_mask`, when given, restricts the denominator to pixels this
    scene actually has real imagery for -- a granule that misses part of the
    AOI (see `observed_mask_from_stacks`) must never have its unobserved
    region counted as either "true" or "false" for a percentage a viewer will
    read as measured fact. Restricting only the numerator (e.g. by having
    already forced unobserved pixels to a sentinel class) is not enough on
    its own: a percentage whose denominator still includes unobserved pixels
    understates the true share of whatever it is measuring within the area
    actually seen.
    """
    if observed_mask is not None:
        mask = mask[observed_mask]
    return round(float(mask.sum()) / mask.size * 100.0, 1) if mask.size else 0.0


def observed_mask_from_stacks(*stacks):
    """Which pixels of a site are backed by real imagery, across one or more
    raw band stacks (each shaped (bands, h, w)).

    A pixel counts as observed only if every stack given has real data there
    -- e.g. passing both a site's t0 and t1 raw Sentinel-2 stacks means a
    pixel must be genuinely imaged at BOTH dates before any change metric
    trusts it, since a change computed from one real date and one fill-value
    date is not a measurement of anything. See geo_core.s2_ingest's
    `_observed_coverage` for why "all bands exactly zero" is the correct
    unobserved test for this pipeline's Sentinel-2 L2A imagery (DN 0 implies
    -0.1 reflectance after this pipeline's declared offset, which is not a
    physically plausible real observation).

    Returns a 2D bool array, True where every given stack has real data.
    """
    observed = None
    for stack in stacks:
        stack_observed = ~np.all(np.asarray(stack) == 0, axis=0)
        observed = stack_observed if observed is None else (observed & stack_observed)
    return observed


def mask_unobserved_classes(lulc, observed_mask):
    """Force every pixel `observed_mask` marks unobserved to class 0 ("No
    Data" in TerraMind's own vocabulary -- see core.lulc.LULC_CLASSES),
    overwriting whatever class the model happened to assign there.

    This is what keeps every downstream consumer of a classified scene
    honest without having to know about nodata itself: `DISTURBANCE_CLASSES`
    already excludes class 0 (so growth/pressure never count an unobserved
    pixel as disturbed at either date), and core.lulc.class_shares/
    classes_present already drop class 0 from the legend and its share
    denominator whenever a real class is also present (an existing rule
    written for "the model genuinely saw nothing classifiable here", which
    applies just as well to "the model was fed fill data and must not be
    trusted here"). Returns a new array; `lulc` itself is never mutated.
    """
    masked = np.array(lulc, copy=True)
    masked[~observed_mask] = 0
    return masked


def site_change_metrics(lulc_t0, lulc_t1, boundary_mask=None, observed_mask=None):
    """Extract the four use case 2 components from a classified date pair.

    `excursion_pct` is `None`, not `0.0`, when `boundary_mask` is `None` --
    that is this function's signal that the component is ABSENT (no licensed
    boundary polygon was supplied to measure against), not that excursion was
    MEASURED at zero. `usecases.uc2_landuse_change.review_priority` reads
    that `None` and drops the component from the weighted composite instead
    of treating a missing measurement as a clean bill of health.

    `observed_mask`, when given, is a 2D bool array (see
    `observed_mask_from_stacks`) marking which pixels this site actually has
    real imagery for at both dates. `growth_ha`/`growth_pct`/`pressure_mean`
    are already safe without it -- `lulc_t0`/`lulc_t1` are expected to have
    already had `mask_unobserved_classes` applied (see pipeline.build), which
    forces an unobserved pixel to class 0, outside `DISTURBANCE_CLASSES`, so
    it can never register as "disturbed" at either date. `stress_pct` still
    needs `observed_mask` explicitly: it is a percentage of the SCENE, not of
    disturbed area, so its denominator must exclude unobserved pixels too, or
    an unobserved region (never flooded-vegetation either before or after)
    would silently dilute the percentage toward zero.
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
    stress_pct = max(0.0, _fraction_pct(stress_now, observed_mask)
                      - _fraction_pct(stress_before, observed_mask))

    return {
        "growth_ha": growth["growth_ha"],
        "growth_pct": growth["growth_pct"],
        "pressure_mean": pressure_mean,
        "excursion_pct": excursion_pct,
        "stress_pct": stress_pct,
        "new_disturbance_mask": new_mask,
    }


def eo_signal_for_site(lulc_t1, observed_mask=None):
    """0-100 observed-condition signal: standing water plus flooded vegetation.

    Feeds `eo_signals` in use case 1. This is the measurement that escalates a
    static susceptibility band into an active corridor warning.

    `observed_mask`, when given, restricts the percentage's denominator to
    pixels this scene actually has real imagery for at t1 (see
    `_fraction_pct`) -- `lulc_t1` is expected to have already had
    `mask_unobserved_classes` applied, which keeps an unobserved pixel out of
    the water/flooded-vegetation count itself, but not out of a percentage's
    denominator on its own.
    """
    observed = np.isin(lulc_t1, [WATER_CLASS, FLOODED_VEG_CLASS])
    return min(100.0, _fraction_pct(observed, observed_mask))


def port_metrics(lulc_t0, lulc_t1, coastal_susceptibility, access_exposure,
                  observed_mask=None):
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

    `observed_mask`, when given, restricts `coastal_flood_pct`'s observed-
    water percentage to pixels this port's scene actually has real imagery
    for. This is the fix for a granule that misses part of a coastal AOI
    (e.g. Taboneo Anchorage, whose t1 tile was 46% nodata): without it, the
    unobserved region's pixels -- forced to class 0 by
    `mask_unobserved_classes`, never water -- would still sit in this
    percentage's denominator and silently understate how much of the
    ACTUALLY OBSERVED scene is flooded, and yard_change_pct (via
    `DISTURBANCE_CLASSES` already excluding class 0) would likewise be
    computed only from ground genuinely seen at both dates.
    """
    growth = compute_footprint_growth(
        lulc_t0, lulc_t1, PIXEL_AREA_HA, DISTURBANCE_CLASSES)
    yard_change_pct = min(100.0, growth["growth_pct"])

    observed_water_pct = _fraction_pct(
        np.isin(lulc_t1, [WATER_CLASS, FLOODED_VEG_CLASS]), observed_mask)
    coastal_flood_pct = min(100.0, max(observed_water_pct,
                                       0.5 * float(coastal_susceptibility)))

    return {
        "yard_change_pct": round(yard_change_pct, 1),
        "coastal_flood_pct": round(coastal_flood_pct, 1),
        "access_exposure": (None if access_exposure is None
                            else round(float(access_exposure), 1)),
    }
