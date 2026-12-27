"""Stage 7: copies the 12 chosen policies to policies/stage7 and locks them by checksum. Refuses if already locked."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P, OUT = ROOT / "policies", ROOT / "policies/stage7"

if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists(), "already frozen"
    OUT.mkdir(parents=True, exist_ok=True)
    pick, src = json.loads((ROOT / "outputs/iql/selection.json").read_text())["picked"], {}
    for s in (1, 2, 3):
        src[f"bc_unchanged_s{s}.pt"] = f"policies/bc2/corrections_a1_noprev_s{s - 1}.pt"
        for name, g in (("bc_all_data", "all"), ("bc_successes", "success"), ("iql", "iql")):
            src[f"{name}_s{s}.pt"] = f"policies/iql/{pick[g]['method']}_s{s}_c{pick[g]['checkpoint']}.pt"
    for a, b in src.items():
        shutil.copyfile(ROOT / b, OUT / a)
    sums = {a: hashlib.sha256((OUT / a).read_bytes()).hexdigest() for a in src}
    (OUT / "LOCK.json").write_text(json.dumps(dict(copied_from=src, sha256=sums), indent=1))
