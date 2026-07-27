"""Use case 1 -- Disaster corridor early warning.

Ranks supply corridors by hazard exposure, estimates the disruption each would
suffer, and converts that into a value-at-risk range. Pure: registry and
Earth-observation signals in, scene payload out.

The Earth-observation contribution lives in `eo_signals`, a per-corridor 0-100
score derived by the pipeline from observed standing water and fresh
disturbance near each route. Without it this use case would be a static GIS
overlay; with it, the wall reacts to what the satellite actually saw.
"""
from dsi_command_center.core.corridor_graph import (
    active_hazards, asset_exposure, corridor_exposure,
)
from dsi_command_center.core.status import status_text
from dsi_command_center.core.value_at_risk import (
    aggregate, corridor_var, disruption_days_range, format_range,
)

# Status is the display vocabulary; band is the economics.yaml key. "clear"
# still maps to the "low" disruption band -- a clear corridor is not a
# zero-risk corridor, it just carries the mildest disruption estimate.
BAND_FOR_STATUS = {"high": "high", "medium": "medium", "clear": "low"}


def _alert_line(corridor_entry):
    hazards = ", ".join(h.upper() for h in corridor_entry["hazard_types"]) or "EXPOSURE"
    return (f"{hazards} - {corridor_entry['name']} - "
            f"{corridor_entry['status_text']} - {corridor_entry['var_label']}")


def score(registry, eo_signals, active_scenario_ids=()):
    """Score every corridor and asset against the active hazard picture."""
    economics = registry.economics
    hazards = active_hazards(registry.hazards, registry.scenarios, active_scenario_ids)

    assets_in_hazard = sum(
        1 for asset in registry.assets.values()
        if asset_exposure(asset, hazards)["score"] > 0
    )

    corridor_entries = []
    for corridor in registry.corridors.values():
        exposure = corridor_exposure(
            corridor, hazards, eo_signals,
            economics["corridor_weights"], economics["eo_gain"],
        )
        band = BAND_FOR_STATUS[exposure["status"]]
        days_lo, days_hi = disruption_days_range(
            economics, exposure["hazard_types"], band)
        var = corridor_var(
            corridor.throughput_tpd, corridor.commodity,
            exposure["score"], (days_lo, days_hi), economics,
        )
        corridor_entries.append({
            "id": corridor.id,
            "name": corridor.name,
            "commodity": corridor.commodity,
            "score": exposure["score"],
            "status": exposure["status"],
            "status_text": status_text(exposure["status"]),
            "hazard_types": exposure["hazard_types"],
            "disruption_days": round((days_lo + days_hi) / 2, 1),
            "var_usd": [var[0], var[1]],
            "var_label": format_range(var),
        })

    # Worst-first, with corridor id as a deterministic tiebreak: ties must not
    # rank in whatever order the registry happened to iterate them.
    corridor_entries.sort(key=lambda entry: (-entry["score"], entry["id"]))

    by_commodity = {}
    for entry in corridor_entries:
        current = by_commodity.get(entry["commodity"])
        if current is None or entry["score"] > current["score"]:
            by_commodity[entry["commodity"]] = {
                "score": entry["score"],
                "status": entry["status"],
                "status_text": entry["status_text"],
            }

    total = aggregate([entry["var_usd"] for entry in corridor_entries])
    days = [entry["disruption_days"] for entry in corridor_entries]

    return {
        "corridors": corridor_entries,
        "assets_in_hazard": assets_in_hazard,
        "exposure_by_commodity": by_commodity,
        "alerts": [_alert_line(e) for e in corridor_entries if e["status"] != "clear"],
        "var_usd": [total[0], total[1]],
        "var_label": format_range(total),
        "mean_disruption_days": round(sum(days) / len(days), 1) if days else 0.0,
    }
