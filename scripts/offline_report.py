"""Stage 6 report and plot from the locked dataset: outputs/offline/report.txt, wall_approach.png"""
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.offline_data import KINDS, checksum, load_offline, load_runs

OUT = ROOT / "outputs/offline"
NAMES = dict(A_stage4="A stage 4 replays", A_more="A MORE", A_corrections="A CORRECTIONS", B="B noisy BC", C="C varied script", D="D rescues")
GRID = np.arange(1.0, 40.5, 1.0)      # mm still to go to flush


def rot(x):
    a, b = x[..., :3], x[..., 3:]
    return np.stack([a, b, np.cross(a, b)], -1)


def panel_in_target(obs):
    """(position mm, tilt deg) of the panel seen from the target. z points into the wall, 0 = flush."""
    Rt, Rp = rot(obs[:, 3:9]), rot(obs[:, 12:18])
    p = obs[:, :3] + np.einsum("nij,nj->ni", Rt, obs[:, 9:12])
    R = Rt @ Rp
    return p * 1e3, np.rad2deg(np.arccos(np.clip(R[:, 2, 2], -1, 1)))


def approach(d, runs):
    """Per run that touched the wall: sideways offset, tilt and speed at each distance on the last way in."""
    out = {True: [], False: []}
    order = np.argsort(d["run"], kind="stable")
    ids, start = np.unique(d["run"][order], return_index=True)
    for i, a, b in zip(ids, start, [*start[1:], len(order)]):
        r = runs[i]
        if not r["reached"]["touched_wall"]:
            continue
        o = order[a:b]
        o = o[(d["step"][o] < r["reached"]["touched_wall"]) & (d["obs"][o, 18] > 0.5)]
        if len(o) < 5:
            continue
        p, tilt = panel_in_target(d["obs"][o])
        q, _ = panel_in_target(d["next_obs"][o])
        go = -p[:, 2]
        far = np.flatnonzero(go > 40)
        o0 = far[-1] if len(far) else 0          # only the last time it comes in
        go, k = go[o0:], np.argsort(go[o0:])
        v = np.linalg.norm(q - p, axis=1)[o0:] * 10
        side = np.hypot(p[:, 0], p[:, 1])
        curve = [np.r_[np.interp(GRID, go[k], x[k], left=np.nan, right=np.nan), x[-1]] for x in (side[o0:], tilt[o0:], v)]     # last entry: just before the touch
        out[r["ending"] == "success"].append(curve)
    return {k: np.array(v) for k, v in out.items()}


def main():
    runs, d = load_runs(), load_offline(split=None)
    L = [f"Combined checksum {checksum()['all']}", "", f"{'kind':20s}{'runs':>6s}{'steps':>8s}{'removed':>9s}{'placed':>8s}{'near miss':>11s}{'other fail':>12s}{'mean score':>12s}"]
    score = np.bincount(d["run"], d["reward"], len(runs))
    near = lambda r: r["ending"] != "success" and r["reached"]["touched_wall"] is not None
    for k in (*KINDS, None):
        m = [r for r in runs if k in (None, r["kind"])]
        ok, nm = sum(r["ending"] == "success" for r in m), sum(map(near, m))
        L.append(f"{NAMES.get(k, 'all'):20s}{len(m):6d}{sum(r['kept_steps'] for r in m):8d}{sum(r['steps'] - r['kept_steps'] for r in m):9d}{ok:8d}{nm:11d}{len(m)-ok-nm:12d}{np.mean([score[r['run']] for r in m]):12.1f}")
    L += ["", "near miss = touched the wall with the panel held, but not placed", "", "Causes per kind"]
    for k in KINDS:
        L.append(f"  {NAMES[k]}: " + "; ".join(f"{n} {c}" for c, n in Counter(r["cause"] for r in runs if r["kind"] == k).most_common()))
    L += ["", "D by reason for the takeover"]
    for tr in ("stuck before attaching", "stuck on the rack", "near the wall", None):
        m = [r for r in runs if r["kind"] == "D" and r["how"]["trouble"] == tr]
        L.append(f"  {tr or 'run ended before any takeover'}: {len(m)} runs, {sum(r['ending'] == 'success' for r in m)} placed")
    L += ["", "Good and bad examples", f"{'kind':20s}{'rack: got off':>14s}{'rack: weld broke or stuck':>27s}{'wall: placed':>14s}{'wall: touched, not placed':>27s}"]
    for k in (*KINDS, None):
        m = [r for r in runs if k in (None, r["kind"]) and r["reached"]["attached"]]
        lifted = [r for r in m if r["reached"]["lifted"] and r["cause"] != "weld broke at the rack"]
        L.append(f"{NAMES.get(k, 'all'):20s}{len(lifted):14d}{len(m)-len(lifted):27d}{sum(r['ending'] == 'success' for r in m):14d}{sum(map(near, m)):27d}")
    s = Counter((r["split"]) for r in runs)
    L += ["", f"Split by starting seed: {s['train']} runs to train, {s['check']} to check ({sum(r['kept_steps'] for r in runs if r['split'] == 'check')} steps)",
          f"Real endings {int(d['terminal'].sum())}, time-outs {int(d['timeout'].sum())}, runs whose last step was removed {len(runs) - int(d['terminal'].sum() + d['timeout'].sum())}"]
    curves = approach(d, runs)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    for j, (title, top) in enumerate((("Off to the side (mm)", 10), ("Tilt against the wall (deg)", 2), ("Panel speed (mm/s)", 50))):
        for ok, col, name in ((True, "#257de0", "placed"), (False, "#f47230", "touched, not placed")):
            c = curves[ok][:, j, :-1]
            lo, mid, hi = np.nanpercentile(c, (25, 50, 75), axis=0)
            # Tilted panels touch early and drop out. Stop where fewer than 70 % of the runs are left.
            lo[np.isfinite(c).mean(0) < 0.7] = mid[np.isfinite(c).mean(0) < 0.7] = np.nan
            ax[j].fill_between(GRID, lo, hi, color=col, alpha=0.2, lw=0)
            ax[j].plot(GRID, mid, color=col, lw=2, label=f"{name} ({len(c)} runs)")
        ax[j].set(xlim=(40, 0), ylim=(0, top), xlabel="panel's distance to its flush position (mm)")
        ax[j].set_title(title, loc="left", fontsize=11)
        ax[j].grid(color="#e6e6e6")
        ax[j].spines[["top", "right"]].set_visible(False)
    ax[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Final wall approach, up to the first touch: median and middle half (curves end where under 70 % of runs are left)", x=0.01, ha="left", weight="bold")
    fig.savefig(OUT / "wall_approach.png", dpi=130)
    L += ["", "One step before the first touch, median (placed / touched, not placed)"]
    for j, n in enumerate(("off to the side mm", "tilt deg", "speed mm/s")):
        L.append(f"  {n}: {np.nanmedian(curves[True][:, j, -1]):.2f} / {np.nanmedian(curves[False][:, j, -1]):.2f}")
    print("\n".join(L))
    (OUT / "report.txt").write_text("\n".join(L))


if __name__ == "__main__":
    main()
