"""Use case 2 -- Land-use, environmental footprint, and operational change.

Fuses four observed signals per site into one review priority, then converts
that priority into a value-at-risk range representing the operational cost of
leaving the change unmanaged.

Every component is clamped to 0-100 before weighting. Footprint growth in
particular is unbounded in nature -- a site can triple its footprint -- and an
unclamped component would let one site dominate the whole national picture.
"""
from dsi_command_center.core.status import status_for, status_text
from dsi_command_center.core.value_at_risk import (
    aggregate, corridor_var, format_range,
)

COMPONENT_KEYS = {
    "growth": "growth_pct",
    "pressure": "pressure_mean",
    "excursion": "excursion_pct",
    "stress": "stress_pct",
}


def _clamp(value):
    return max(0.0, min(100.0, float(value)))


def review_priority(metrics, weights):
    """Weighted 0-100 fusion of the four change components."""
    total = sum(
        weights[name] * _clamp(metrics.get(key, 0.0))
        for name, key in COMPONENT_KEYS.items()
    )
    return round(_clamp(total), 1)


def score_site(asset, metrics, economics):
    """Score one monitored site from its observed change metrics."""
    priority = review_priority(metrics, economics["uc2_weights"])
    status = status_for(priority)
    days_lo, days_hi = economics["change_disruption_days"][status]

    var = corridor_var(
        asset.throughput_tpd, asset.commodity, priority,
        (float(days_lo), float(days_hi)), economics,
    )

    return {
        "site_id": asset.id,
        "name": asset.name,
        "commodity": asset.commodity,
        "changed_ha": round(float(metrics.get("growth_ha", 0.0)), 1),
        "growth_pct": round(float(metrics.get("growth_pct", 0.0)), 1),
        "excursion_pct": round(float(metrics.get("excursion_pct", 0.0)), 1),
        "stress_pct": round(float(metrics.get("stress_pct", 0.0)), 1),
        "review_priority": priority,
        "status": status,
        "status_text": status_text(status),
        "var_usd": [var[0], var[1]],
        "var_label": format_range(var),
    }


def score(site_entries):
    """Aggregate per-site results into the use case 2 scene payload."""
    # Worst-first, with site id as a deterministic tiebreak: two sites tied
    # on review_priority must not rank in whatever order the caller happened
    # to hand them in -- sorted() alone is stable on input order, which would
    # silently swap the display order of equally-urgent sites.
    ranked = sorted(
        site_entries, key=lambda e: (-e["review_priority"], e["site_id"]))
    total = aggregate([entry["var_usd"] for entry in ranked])

    return {
        "sites": ranked,
        "total_changed_ha": round(sum(e["changed_ha"] for e in ranked), 1),
        "sites_for_review": sum(1 for e in ranked if e["status"] != "clear"),
        "var_usd": [total[0], total[1]],
        "var_label": format_range(total),
    }
