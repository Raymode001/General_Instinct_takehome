import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def record():
    """Save a test's measured numbers, pass or fail, for scripts/report.py."""
    def save(name, data):
        out = ROOT / "outputs/test_results"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}.json").write_text(json.dumps(data, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    return save
