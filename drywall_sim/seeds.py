"""The one list of random starts (seeds) and what each may be used for.

Rules: a seed belongs to exactly one group, every version of a run stays in its run's group, and the
final test seeds only work inside scripts/final_evaluation.py (stage 8).
"""
import sys
from pathlib import Path

GROUPS = {
    # Used while building stages 1-4. Never for validation or the final test.
    "used_stage_1": [*range(0, 100), *range(1000, 1020)],
    "used_stage_2": [*range(2000, 2010), *range(3000, 3100)],
    "used_stage_4_tests": [*range(9000, 9010)],
    # Stage 4 recordings. Accepted, successful replays of `recordings` are the BC data.
    "recordings": [*range(10000, 10100)],
    "recordings_bad": [*range(10100, 10120)],
    "recordings_high_error": [*range(10200, 10220)],   # reported only, never trained on
    # Fresh recordings to test the finished converter once. Never for training, validation or the final test.
    "converter_check": [*range(50000, 50050)],
    # Second BC round: extra ordinary recordings (the MORE set). Used in order until 264 have succeeded.
    "recordings_more": [*range(60000, 60400)],
    # Stage 6: new runs for the offline dataset. B noisy BC, C varied script, D rescues.
    "offline": [*range(70000, 73700)],
    # Later stages.
    "training": [*range(20000, 22000)],                # simulator data for offline RL
    "validation": [*range(30000, 30100)],              # choosing models and settings
    "validation_2": [*range(31000, 31100)],            # stage 7: fresh ones, the first were used too often
    "final_test": [*range(40000, 40100)],              # stage 8 only
}
MAY_TRAIN_ON = ("recordings", "recordings_more", "offline", "training")

_FINAL = frozenset(GROUPS["final_test"])
_FINAL_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "final_evaluation.py"


def group_of(seed):
    return next((g for g, seeds in GROUPS.items() if seed in seeds), None)


def check_seed(seed):
    """Called by every reset. Refuses final test seeds anywhere but in the stage 8 script."""
    if seed is not None and int(seed) in _FINAL:
        main = getattr(sys.modules.get("__main__"), "__file__", None)
        if main is None or Path(main).resolve() != _FINAL_SCRIPT:
            raise PermissionError(f"seed {seed} is reserved for the final test (stage 8, {_FINAL_SCRIPT.name})")
    return seed
