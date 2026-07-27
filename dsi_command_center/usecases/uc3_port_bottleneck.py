"""Use case 3 -- Port, coastal, and export corridor bottleneck early warning.

Two of the three components carry a caveat in the payload that reaches the
wall, because neither is what its name might suggest. `yard_change_pct` is an
AREA PROXY: Sentinel-2 at 10 m cannot resolve individual vessels, trucks, or
stockpile piles, so what it measures is how much of the port's yard footprint
changed, not a count of anything. `access_exposure` is not derived from
imagery at all -- it is a scalar supplied by the caller (see `port_metrics` in
pipeline/analyze.py), so presenting it as a measured queue length or a
detected vehicle footprint would be fabricated provenance, not a caveat away
from the truth. Coastal flooding is not a proxy -- open water on a port apron
is directly visible at 10 m -- so it carries no such note.
"""
from dsi_command_center.core.status import status_for, status_text
from dsi_command_center.core.value_at_risk import (
    aggregate, corridor_var, format_range,
)

YARD_CHANGE_NOTE = (
    "Area proxy for loading and stockpile activity. Sentinel-2 at 10 m "
    "cannot resolve individual piles or vessels -- this is a footprint "
    "change percentage, not a vessel count."
)
QUEUE_NOTE = (
    "Access-corridor exposure score, supplied per port rather than derived "
    "from vehicle or queue detection. Not a truck count or a measured queue "
    "length."
)

COMPONENT_KEYS = {
    "yard_change": "yard_change_pct",
    "coastal_flood": "coastal_flood_pct",
    "access": "access_exposure",
}


def _clamp(value):
    return max(0.0, min(100.0, float(value)))


def bottleneck_score(metrics, weights):
    """Weighted 0-100 fusion of yard change, coastal flooding, and access."""
    total = sum(
        weights[name] * _clamp(metrics.get(key, 0.0))
        for name, key in COMPONENT_KEYS.items()
    )
    return round(_clamp(total), 1)


def score_port(asset, metrics, economics):
    """Score one export terminal."""
    score_value = bottleneck_score(metrics, economics["uc3_weights"])
    status = status_for(score_value)
    days_lo, days_hi = economics["bottleneck_disruption_days"][status]

    var = corridor_var(
        asset.throughput_tpd, asset.commodity, score_value,
        (float(days_lo), float(days_hi)), economics,
    )

    return {
        "site_id": asset.id,
        "name": asset.name,
        "commodity": asset.commodity,
        "bottleneck_score": score_value,
        "status": status,
        "status_text": status_text(status),
        "yard_change_pct": round(_clamp(metrics.get("yard_change_pct", 0.0)), 1),
        "yard_change_note": YARD_CHANGE_NOTE,
        "coastal_flood_pct": round(_clamp(metrics.get("coastal_flood_pct", 0.0)), 1),
        "access_exposure": round(_clamp(metrics.get("access_exposure", 0.0)), 1),
        "queue_note": QUEUE_NOTE,
        "days_to_clear": round((float(days_lo) + float(days_hi)) / 2, 1),
        "var_usd": [var[0], var[1]],
        "var_label": format_range(var),
    }


def score(port_entries):
    """Aggregate per-port results into the use case 3 scene payload."""
    # Worst-first, with site id as a deterministic tiebreak: two ports tied
    # on bottleneck_score must not rank in whatever order the caller happened
    # to hand them in -- sorted() alone is stable on input order, which would
    # silently swap the display order of equally-urgent ports.
    ranked = sorted(
        port_entries, key=lambda e: (-e["bottleneck_score"], e["site_id"]))
    total = aggregate([entry["var_usd"] for entry in ranked])

    return {
        "ports": ranked,
        "ports_total": len(ranked),
        "ports_clear": sum(1 for e in ranked if e["status"] == "clear"),
        "var_usd": [total[0], total[1]],
        "var_label": format_range(total),
    }
