"""Hazard intersection and corridor exposure propagation.

Two rules govern everything here:

1. Overlapping hazards take the WORST band, never a sum. A site in both a
   low flood band and a high landslide band is at high exposure, not at 110.
2. Earth-observation signals only ever RAISE exposure. Absence of an observed
   signal is not evidence of safety -- the satellite may simply not have seen
   it -- so `apply_eo_modulation` never lowers a static susceptibility score.
"""
from shapely.geometry import LineString, shape

from dsi_command_center.core.models import HazardBand
from dsi_command_center.core.status import status_for

BAND_SCORE = {"low": 25.0, "medium": 55.0, "high": 85.0}


def active_hazards(hazards, scenarios, active_scenario_ids):
    """Baseline susceptibility plus any activated scenario events.

    A scenario is an additional hazard band layered on top of the baseline;
    it never removes or replaces baseline bands. Unknown ids are ignored so a
    stale URL parameter cannot take the wall down.
    """
    if not active_scenario_ids:
        return hazards

    combined = list(hazards)
    for scenario_id in active_scenario_ids:
        scenario = scenarios.get(scenario_id)
        if scenario is None:
            continue
        combined.append(HazardBand(
            hazard_type=scenario.hazard_type,
            band=scenario.band,
            geometry=scenario.geometry,
        ))
    return combined


def _intersecting(geometry, hazards):
    """Every hazard band whose polygon intersects `geometry`."""
    hit = []
    for hazard in hazards:
        if geometry.intersects(shape(hazard.geometry)):
            hit.append(hazard)
    return hit


def _worst(hazards):
    """Score, band, and hazard types for a set of intersecting bands."""
    if not hazards:
        return 0.0, None, []
    worst = max(hazards, key=lambda h: BAND_SCORE[h.band])
    return (
        BAND_SCORE[worst.band],
        worst.band,
        sorted({h.hazard_type for h in hazards}),
    )


def asset_exposure(asset, hazards):
    """Static hazard exposure of one asset's AOI."""
    score, band, hazard_types = _worst(_intersecting(shape(asset.geometry), hazards))
    return {"score": score, "band": band, "hazard_types": hazard_types}


def coastal_susceptibility_score(asset, hazards):
    """Static flood-hazard susceptibility of one port's AOI, 0-100.

    Feeds use case 3's `coastal_susceptibility` input (see `port_metrics` in
    pipeline/analyze.py), replacing a hardcoded 55.0 with a real read of
    hazard_susceptibility.geojson. Restricted to `hazard_type == "flood"`
    specifically: a port's AOI can equally intersect a wildfire or seismic
    band (see riau_haze, sulawesi_seismic), and neither implies anything
    about coastal/flood exposure. Reuses `asset_exposure`'s worst-band
    scoring, so this reacts to an activated flood scenario exactly like a
    corridor's static susceptibility does in `corridor_exposure`.
    """
    flood_hazards = [h for h in hazards if h.hazard_type == "flood"]
    return asset_exposure(asset, flood_hazards)["score"]


def segment_exposure(segment, hazards):
    """Static hazard exposure of one corridor segment.

    Uses the full LineString, not its endpoints -- a barge route that merely
    transits a flood zone is disrupted just as surely as one that starts in it.
    """
    line = LineString([(lon, lat) for lon, lat in segment.coordinates])
    score, _, hazard_types = _worst(_intersecting(line, hazards))
    return {"score": score, "hazard_types": hazard_types}


def apply_eo_modulation(base_score, eo_signal, eo_gain):
    """Escalate a static score by an observed 0-100 Earth-observation signal.

    Monotonic and clamped: the result is never below `base_score` and never
    above 100.
    """
    return float(min(100.0, base_score + eo_gain * max(0.0, eo_signal)))


def corridor_exposure(corridor, hazards, eo_signals, weights, eo_gain):
    """Fuse per-segment exposure into one corridor score.

    A corridor is only as good as its worst link, so peak segment exposure
    carries most of the weight, with mean exposure representing general
    degradation across the route.
    """
    per_segment = [segment_exposure(segment, hazards) for segment in corridor.segments]
    scores = [entry["score"] for entry in per_segment]

    max_segment = max(scores)
    mean_segment = sum(scores) / len(scores)
    base = weights["max_segment"] * max_segment + weights["mean_segment"] * mean_segment

    score = apply_eo_modulation(base, eo_signals.get(corridor.id, 0.0), eo_gain)

    hazard_types = sorted({
        hazard_type for entry in per_segment for hazard_type in entry["hazard_types"]
    })

    return {
        "corridor_id": corridor.id,
        "score": round(score, 2),
        "status": status_for(score),
        "max_segment": max_segment,
        "mean_segment": round(mean_segment, 1),
        "hazard_types": hazard_types,
        "worst_segment_index": scores.index(max_segment),
    }
