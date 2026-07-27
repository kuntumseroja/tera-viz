"""The single source of truth for turning a 0-100 score into a status.

Three levels only. Every consumer renders both the status and its text label,
because the wall must stay readable for colour-blind viewers and in
photographs of the screen.
"""

HIGH_THRESHOLD = 65.0
MEDIUM_THRESHOLD = 40.0

STATUS_TEXT = {
    "high": "High exposure",
    "medium": "Elevated",
    "clear": "Baseline",
}


def status_for(score):
    """Map a 0-100 score onto 'high', 'medium', or 'clear'."""
    if score >= HIGH_THRESHOLD:
        return "high"
    if score >= MEDIUM_THRESHOLD:
        return "medium"
    return "clear"


def status_text(status):
    """The human-readable label that must accompany every status indicator."""
    return STATUS_TEXT[status]
