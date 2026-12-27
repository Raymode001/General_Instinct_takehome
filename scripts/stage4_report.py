"""Summarizes outputs/stage4_replay_*.json: results per method and their causes, rejections, path changes."""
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


LABEL = dict(uncorrected="no contact correction, moves played as they are", blind="contact correction, moves played as they are",
             recover="contact correction, lost movement recovered", recover_steady="the same plus option A, steady contacts")


def main():
    res = {m: json.loads((OUT / f"stage4_replay_{m}.json").read_text()) for m in LABEL}
    for group, title in (("recordings", "100 recordings"), ("recordings_high_error", "20 high-error recordings (report only)")):
        print(f"=== {title}")
        for m, label in LABEL.items():
            got = [r for r in res[m][group] if r["status"] == "replayed"]
            ok = [r for r in got if r["ending"] == "success"]
            print(f"  {label}: success {len(ok)}/{len(got)}, clean {sum(r['clean'] for r in ok)}")
            for k, n in Counter(cause(r) for r in got).most_common():
                print(f"      {n:3d}  {k}")
    print("\n=== 100 recordings, change from one method to the next (same seeds)")
    for a, b in (("blind", "recover"), ("recover", "recover_steady"), ("blind", "recover_steady")):
        x, y = ({r["seed"]: r.get("ending") == "success" for r in res[m]["recordings"]} for m in (a, b))
        print(f"  {a} -> {b}: gained {sum(y[s] and not x[s] for s in x)}, lost {sum(x[s] and not y[s] for s in x)}")
    print("\n=== 20 bad recordings")
    for m in LABEL:
        right = [r["status"] == "rejected" and r["reason"] == ("tracking_lost" if r["seed"] % 2 == 0 else "out_of_reach") for r in res[m]["recordings_bad"]]
        print(f"  {m}: rejected for the right reason {sum(right)}/20")
    for r in res["recover_steady"]["recordings_bad"]:
        print(f"    seed {r['seed']}: {r.get('reason')} - {r.get('detail')}")
    good = [r for r in res["recover_steady"]["recordings"] if r["status"] == "replayed"]
    print(f"\n=== path changes, final method ({len(good)} accepted, "
          f"rejected: {[(r['seed'], r['reason']) for r in res['recover_steady']['recordings'] if r['status'] == 'rejected']})")
    st = lambda k: [g["stats"][k] for g in good]
    print("  contact correction at attach:", pct(st("correction_attach_mm")), "|", pct(st("correction_attach_deg"), "deg"))
    print("  contact correction at wall:  ", pct(st("correction_wall_mm")), "|", pct(st("correction_wall_deg"), "deg"))
    print("  smoothing, last 20 mm before attach, largest per recording:", pct(st("smoothing_attach_max_mm")))
    print("  smoothing, last 20 mm before wall, largest per recording:  ", pct(st("smoothing_wall_max_mm")))
    print("  steady contacts moved the path at most:", pct(st("steady_max_mm")), "(mostly timing along the way to the wall)")
    print("  hold while attaching:", pct(st("hold_attach_s"), "s"), "| approach speed over the last 20 mm:", pct(st("wall_approach_mm_s"), "mm/s"))
    print(f"  slowed down: {sum(st('slowed_steps'))} of {sum(st('steps'))} steps, in {sum(s > 0 for s in st('slowed_steps'))}/{len(good)} recordings")
    ok = [g for g in good if g["ending"] == "success"]
    for ev in ("attach", "release"):
        d = [(g[f"{ev}_step"] - g[f"human_{ev}_step"]) * 0.1 for g in ok]
        print(f"  {ev}: rule acts {np.median(d):+.1f} s after the person's signal (range {min(d):+.1f} to {max(d):+.1f})")
    print("  successes: wall force", pct([g["peak_wall"] for g in ok], "N"), "| placed", pct([g["final_mm"] for g in ok]))


if __name__ == "__main__":
    main()
