"""Use case 2 -- Land-use, environmental footprint, and operational change.

Fuses four observed signals per site into one review priority, then converts
that priority into a value-at-risk range representing the operational cost of
leaving the change unmanaged.

Every component is clamped to 0-100 before weighting. Footprint growth in
particular is unbounded in nature -- a site can triple its footprint -- and an
unclamped component would let one site dominate the whole national picture.

`excursion_pct` is absent, not measured at zero, whenever no licensed
boundary polygon is available for a site (see `BOUNDARY_MASK` in
pipeline/build.py and the docstring on `pipeline.analyze.site_change_metrics`).
Pinning the weight of an unmeasurable component to a hardcoded zero would
make "high" mathematically unreachable even for a site maxed out on
everything it can actually see -- so an absent component is dropped and the
remaining weights are renormalised over what's left, the same active-weight
pattern `geo_core.composite_score.compute_composite_risk` uses when a caller
drops a component (e.g. SAR unavailable). A component that WAS measured, even
at a genuine 0.0, is never dropped -- it still counts at its full weight.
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

EXCURSION_NOTE = (
    "Change falling outside the licensed AOI. Measured only when a licensed "
    "boundary polygon is supplied for this site (see BOUNDARY_MASK in "
    "pipeline/build.py) -- currently none are. When unavailable, this "
    "component is excluded from review priority (the remaining components "
    "are reweighted to still sum to full weight) rather than scored as a "
    "measured, clean zero."
)


def _clamp(value):
    return max(0.0, min(100.0, float(value)))


def review_priority(metrics, weights):
    """Weighted 0-100 fusion of whichever change components are present.

    A component is ABSENT when its metric value is `None` (e.g. `excursion_pct`
    when no boundary polygon was supplied) and is dropped from the sum, with
    the remaining weights renormalised over what's left -- see the module
    docstring. A component that was measured, even at a genuine 0.0, is
    always included at its full weight.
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


def score_site(asset, metrics, economics):
    """Score one monitored site from its observed change metrics."""
    priority = review_priority(metrics, economics["uc2_weights"])
    status = status_for(priority)
    days_lo, days_hi = economics["change_disruption_days"][status]

    var = corridor_var(
        asset.throughput_tpd, asset.commodity, priority,
        (float(days_lo), float(days_hi)), economics,
    )

    excursion_value = metrics.get("excursion_pct")
    return {
        "site_id": asset.id,
        "name": asset.name,
        "commodity": asset.commodity,
        "changed_ha": round(float(metrics.get("growth_ha", 0.0)), 1),
        "growth_pct": round(float(metrics.get("growth_pct", 0.0)), 1),
        # 0.0 when excursion_value is None means "excluded from review
        # priority, not measured" -- see EXCURSION_NOTE, always attached
        # alongside so the figure is never read as a clean, measured zero.
        "excursion_pct": (0.0 if excursion_value is None
                          else round(float(excursion_value), 1)),
        "excursion_note": EXCURSION_NOTE,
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
