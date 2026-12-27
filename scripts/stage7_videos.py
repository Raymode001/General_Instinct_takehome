"""Videos of one IQL success and one typical IQL failure on validation_2. stage7_videos.py STILLS_FOLDER"""
import json
from collections import Counter
from pathlib import Path

from stage5_videos import ROOT, video

OUT = ROOT / "outputs/iql"

if __name__ == "__main__":
    p = json.loads((OUT / "selection.json").read_text())["picked"]["iql"]
    names = [f"{p['method']}_s{s}_c{p['checkpoint']}" for s in (1, 2, 3) if (OUT / f"{p['method']}_s{s}_c{p['checkpoint']}.json").exists()]
    rows = [(n, r) for n in names for r in json.loads((OUT / f"{n}.json").read_text())]
    common = Counter(r["cause"] for _, r in rows if r["ending"] != "success").most_common(1)[0][0]
    good = next(((n, r["seed"]) for n, r in rows if r["ending"] == "success" and r["clean"]), None)
    bad = next((n, r["seed"]) for n, r in rows if r["cause"] == common)
    if good:
        video(*good, OUT / "iql_success.mp4", f"Success: IQL, training seed {good[0][-4]}, start {good[1]}", "policies/iql")
    video(*bad, OUT / "iql_typical_failure.mp4", f"Typical failure: IQL, training seed {bad[0][-4]}, start {bad[1]}", "policies/iql")
