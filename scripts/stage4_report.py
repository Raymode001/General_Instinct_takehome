"""Summarizes outputs/stage4_*.json: rejections, replay results and their causes, corrections, smoothing."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "outputs"


def cause(r):
    """Plain-language reason for a replay's ending, from what was measured."""
    if r["ending"] == "success":
        return "success"
    if r["attach_step"] is None:
        side = "" if r["ending"] == "timeout" else f", ended by {r['ending']}"
        return "never attached" + side
    if r["ending"] == "timeout":
        return "attached, never released: panel not flush for 0.3 s"
    if r["ending"] == "wall_force":
        return "pressed the wall above 20 N"
    return f"attached, then {r['ending']}"


def pct(v, unit="mm"):
    v = np.array(v)
    return f"median {np.median(v):.2f}, largest {v.max():.2f} {unit}"


def main():
    for group in ("recordings", "recordings_bad", "recordings_high_error"):
        rows = json.loads((OUT / f"stage4_{group}.json").read_text())
        print(f"\n=== {group}: {len(rows)} recordings")
        rej = [r for r in rows if r["status"] == "rejected"]
        print("  accepted", sum(r["status"] == "replayed" for r in rows), "| rejected", len(rej), "| script failed",
              sum(r["status"] == "script_failed" for r in rows))
        for r in rej:
            c = r["corrected"]
            tag = "" if r["spoil"] is None else " RIGHT" if r["spoil"] == c["reason"] else f" WRONG (made as {r['spoil']})"
            print(f"    seed {r['seed']}: {c['reason']} - {c['detail']}{tag}")
        for r in rows:
            if r["spoil"] and r["status"] != "rejected":
                print(f"    seed {r['seed']}: NOT rejected, made as {r['spoil']}")
        if group == "recordings_bad":
            continue
        for name in ("corrected", "uncorrected"):
            got = [r[name] for r in rows if r.get(name, {}).get("status") == "replayed"]
            ok = [g for g in got if g["ending"] == "success"]
            print(f"  replay, contact correction {'ON ' if name == 'corrected' else 'OFF'}: success {len(ok)}/{len(got)}, clean {sum(g['clean'] for g in ok)}")
            for k, n in Counter(cause(g) for g in got).most_common():
                print(f"      {n:3d}  {k}")
        good = [r["corrected"] for r in rows if r["status"] == "replayed"]
        st = lambda k: [g["stats"][k] for g in good]
        print("  contact correction at attach:", pct(st("correction_attach_mm")), "|", pct(st("correction_attach_deg"), "deg"))
        print("  contact correction at wall:  ", pct(st("correction_wall_mm")), "|", pct(st("correction_wall_deg"), "deg"))
        print("  smoothing moved the path, whole recording: median", f"{np.median(st('smoothing_median_mm')):.2f}, largest {max(st('smoothing_max_mm')):.2f} mm")
        print("  smoothing, last 20 mm before attach:", f"typical {np.median(st('smoothing_attach_median_mm')):.2f}, largest per recording:", pct(st("smoothing_attach_max_mm")))
        print("  smoothing, last 20 mm before wall:  ", f"typical {np.median(st('smoothing_wall_median_mm')):.2f}, largest per recording:", pct(st("smoothing_wall_max_mm")))
        print(f"  slowed down: {sum(st('slowed_steps'))} of {sum(st('steps'))} steps, in {sum(s > 0 for s in st('slowed_steps'))}/{len(good)} recordings")
        ok = [g for g in good if g["ending"] == "success"]
        if ok:
            for ev in ("attach", "release"):
                d = [(g[f"{ev}_step"] - g[f"human_{ev}_step"]) * 0.1 for g in ok]
                print(f"  {ev}: rule acts {np.median(d):+.1f} s after the person's signal (range {min(d):+.1f} to {max(d):+.1f})")
            print("  successes: wall force", pct([g["peak_wall"] for g in ok], "N"), "| placed", pct([g["final_mm"] for g in ok]))


if __name__ == "__main__":
    main()
