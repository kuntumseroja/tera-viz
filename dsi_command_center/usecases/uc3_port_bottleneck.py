"""Use case 3 -- Port, coastal, and export corridor bottleneck early warning.

Two of the three components carry a caveat in the payload that reaches the
wall, because neither is what its name might suggest. `yard_change_pct` is an
AREA PROXY: Sentinel-2 at 10 m cannot resolve individual vessels, trucks, or
stockpile piles, so what it measures is how much of the port's yard footprint
changed, not a count of anything. `access_exposure` currently has no
measurement source at all -- there is no vehicle, queue, or approach-corridor
detection anywhere in this pipeline (see `port_metrics` in
pipeline/analyze.py) -- so it is absent (`None`) rather than a fabricated
scalar, is dropped from the weighted composite, and its caveat says so
plainly rather than presenting it as a measured queue length or a detected
vehicle footprint. Coastal flooding is not a proxy -- open water on a port
apron is directly visible at 10 m -- so it carries no such note.

An absent component's weight is not simply zeroed: that would make "high"
mathematically unreachable for a port maxed out on the components that ARE
measured. Instead the remaining weights are renormalised over what's left,
the same active-weight pattern `geo_core.composite_score.compute_composite_risk`
uses when a caller drops a component. A component that WAS measured, even at
a genuine 0.0, is never dropped -- it still counts at its full weight.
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
    "Access-corridor exposure. Not derived from vehicle or queue detection "
    "-- there is no such model anywhere in this pipeline. When unavailable "
    "(the case for every port in this build) it is excluded from the "
    "bottleneck composite (the remaining components are reweighted to still "
    "sum to full weight) rather than scored as a measured, clear queue. Not "
    "a truck count or a measured queue length."
)

COMPONENT_KEYS = {
    "yard_change": "yard_change_pct",
    "coastal_flood": "coastal_flood_pct",
    "access": "access_exposure",
}


def _clamp(value):
    return max(0.0, min(100.0, float(value)))


def bottleneck_score(metrics, weights):
    """Weighted 0-100 fusion of whichever bottleneck components are present.

    A component is ABSENT when its metric value is `None` (currently always
    true for `access_exposure` -- see the module docstring) and is dropped
    from the sum, with the remaining weights renormalised over what's left. A
    component that was measured, even at a genuine 0.0, is always included at
    its full weight.
    """
    active_weight = 0.0
    total = 0.0
    for name, key in COMPONENT_KEYS.items():
        value = metrics.get(key)
        if value is None:
            continue
        weight = weights[name]
        active_weight += weight
        total += weight * _clamp(value)

    if active_weight <= 0:
        return 0.0
    return round(_clamp(total / active_weight), 1)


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
        # 0.0 when access_exposure is None means "excluded from the
        # bottleneck composite, not measured" -- see QUEUE_NOTE, always
        # attached alongside so the figure is never read as a measured,
        # clear queue.
        "access_exposure": (0.0 if metrics.get("access_exposure") is None
                            else round(_clamp(metrics.get("access_exposure")), 1)),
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
