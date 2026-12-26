"""Turns raw, unweighted measurements of one step into reward parts and a total.

Saving the raw measurements (RAW_KEYS) is enough to re-score old data with new weights.
"""
from .config import RewardWeights

PROGRESS = ("reach", "attached", "carry", "fine")
RAW_KEYS = tuple(f"{k}_before" for k in PROGRESS) + tuple(f"{k}_after" for k in PROGRESS) + (
    "success", "failure", "step", "force", "jerk")
PART_KEYS = PROGRESS + ("success", "failure", "step", "force", "jerk")


def score(raw, w: RewardWeights = RewardWeights()):
    """raw: dict of numbers (or arrays of them) per RAW_KEYS. Returns (total, parts)."""
    parts = {}
    for k in PROGRESS:
        # "discount x new - old": over an episode this adds up to the final score only, so
        # moving back and forth earns nothing. A failure sets the new score to zero.
        after = raw[f"{k}_after"] * (1 - raw["failure"])
        parts[k] = getattr(w, k) * (w.discount * after - raw[f"{k}_before"])
    for k in ("success", "failure", "step", "force", "jerk"):
        parts[k] = getattr(w, k) * raw[k]
    return sum(parts.values()), parts


def discounted(rewards, discount=RewardWeights.discount):
    total = 0.0
    for r in reversed(list(rewards)):
        total = r + discount * total
    return total
