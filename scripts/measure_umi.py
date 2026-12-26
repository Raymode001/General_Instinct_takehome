"""Hand movement in real UMI recordings (cup_in_the_wild; Chi et al., arXiv 2402.10329).

Usage: measure_umi.py FOLDER, with episode_ends.npy, robot0_eef_pos.npy,
robot0_eef_rot_axis_angle.npy and robot0_gripper_width.npy. All rules below were fixed before running.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt, welch
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drywall_sim.umi_convert import chain, relative_actions, resample, smooth

FS = 60.0
N_DRAW, SEED = 200, 0
JUMP_SPEED, JUMP_TURN = 2.0, np.deg2rad(720)   # m/s, rad/s between two samples: not a hand
STILL_SPEED = 0.03                             # m/s, "nearly still" after removing > 2 Hz
PAUSE_MIN, SWAY_MIN = 0.3, 2.0                 # s

d = Path(sys.argv[1])
pos, rot, grip, ends = (np.load(d / f"{n}.npy").astype(float) for n in
                        ("robot0_eef_pos", "robot0_eef_rot_axis_angle", "robot0_gripper_width", "episode_ends"))
ends = ends.astype(int)
starts = np.r_[0, ends[:-1]]
band = lambda lo, hi: butter(4, [lo, hi], "bandpass", fs=FS, output="sos")
low2 = butter(2, 2.0, fs=FS, output="sos")
TREMOR, FLOOR = band(6, 10), band(15, 25)


def runs(mask):
    e = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(e[::2], e[1::2]))


def turn_vectors(R):
    """Orientation wobble: rotation vectors relative to a 0.1 s smoothed orientation (degrees)."""
    q = R.as_quat()
    q[1:] *= np.where(np.cumsum(np.sum(q[1:] * q[:-1], axis=1) < 0) % 2, -1.0, 1.0)[:, None]
    return np.rad2deg((Rot.from_quat(gaussian_filter1d(q, 0.1 * FS, axis=0)).inv() * R).as_rotvec())


rms = lambda x: float(np.sqrt(np.mean(np.sum(x**2, axis=1))))
out, psd, skipped = [], [], dict(jump=0, too_short=0)
for i in np.random.default_rng(SEED).choice(len(ends), N_DRAW, replace=False):
    p, R, g = pos[starts[i]:ends[i]], Rot.from_rotvec(rot[starts[i]:ends[i]]), grip[starts[i]:ends[i], 0]
    if len(p) < 2 * FS:
        skipped["too_short"] += 1
        continue
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) * FS
    w = (R[:-1].inv() * R[1:]).magnitude() * FS
    if v.max() > JUMP_SPEED or w.max() > JUMP_TURN:
        skipped["jump"] += 1
        continue
    slow = np.linalg.norm(np.gradient(sosfiltfilt(low2, p, axis=0), axis=0), axis=1) * FS
    still = slow < STILL_SPEED
    tp, tr = sosfiltfilt(TREMOR, p, axis=0) * 1e3, sosfiltfilt(TREMOR, turn_vectors(R), axis=0)
    r = dict(rec=int(i), seconds=len(p) / FS, speed=float(np.mean(slow)), speed_peak=float(np.percentile(slow, 95)),
             moving_speed=float(np.median(slow[~still])) if (~still).any() else np.nan,
             tremor_mm=rms(tp), tremor_deg=rms(tr), floor_mm=rms(sosfiltfilt(FLOOR, p, axis=0) * 1e3))
    if still.sum() > 0.5 * FS:
        r |= dict(tremor_still_mm=rms(tp[still]), tremor_still_deg=rms(tr[still]))
    seg = [(a, b) for a, b in runs(still) if (b - a) / FS >= PAUSE_MIN]
    inner = [(b - a) / FS for a, b in seg if a > 0 and b < len(p)]
    r |= dict(pauses=len(inner), pause_s=inner)
    sway = []
    for a, b in seg:
        if (b - a) / FS >= SWAY_MIN:
            x, t = p[a:b] * 1e3, np.linspace(-1, 1, b - a)
            sway.append(rms(gaussian_filter1d(x - np.column_stack([np.polyval(np.polyfit(t, c, 1), t) for c in x.T]), 0.2 * FS, axis=0)))
    r["sway_mm"] = sway
    k = int(np.argmin(np.gradient(gaussian_filter1d(g, 3))))        # fastest closing of the grip
    r["speed_at_grip"] = float(slow[max(0, k - 15):k + 15].mean())
    out.append(r)
    f, P = welch(p * 1e3, FS, nperseg=120, axis=0)
    psd.append(P.sum(axis=1))

print(f"drew {N_DRAW} of {len(ends)}; skipped {skipped}; used {len(out)}")
all_v = [np.linalg.norm(np.diff(pos[a:b], axis=0), axis=1).max() * FS for a, b in zip(starts, ends)]
print(f"whole dataset: {np.mean(np.array(all_v) > JUMP_SPEED):.1%} of recordings contain a position jump")


def line(name, vals, unit, k=1.0):
    vals = np.array([v for v in vals if v is not None and np.isfinite(v)]) * k
    a, m, b = np.percentile(vals, [10, 50, 90])
    print(f"{name:42s} median {m:7.3f}  middle 80% {a:7.3f} to {b:7.3f} {unit}  (n={len(vals)})")
    return dict(median=m, p10=a, p90=b, n=len(vals), unit=unit)


col = lambda k: [r.get(k) for r in out]
res = {}
for name, vals, unit, k in [
    ("recording length", col("seconds"), "s", 1), ("mean speed", col("speed"), "cm/s", 100),
    ("median speed while moving", col("moving_speed"), "cm/s", 100), ("fast speed (95th pct)", col("speed_peak"), "cm/s", 100),
    ("tremor 6-10 Hz, whole recording, RMS", col("tremor_mm"), "mm", 1), ("  same, turning", col("tremor_deg"), "deg", 1),
    ("tremor 6-10 Hz, nearly still, RMS", col("tremor_still_mm"), "mm", 1), ("  same, turning", col("tremor_still_deg"), "deg", 1),
    ("15-25 Hz content (tracker noise hint)", col("floor_mm"), "mm", 1),
    ("pauses per recording", col("pauses"), "", 1), ("pause length", sum(col("pause_s"), []), "s", 1),
    ("slow drift in still spells >= 2 s, RMS", sum(col("sway_mm"), []), "mm", 1),
    ("speed while the grip closes", col("speed_at_grip"), "cm/s", 100)]:
    res[name.strip() + (" (still)" if name == "  same, turning" and "same, turning" in res else "")] = line(name, vals, unit, k)
print("recordings with a still spell >= 2 s:", sum(bool(r["sway_mm"]) for r in out), "of", len(out))
P = np.median(psd, axis=0)
print("position spectrum, mm^2/Hz:", ", ".join(f"{f[j]:.0f} Hz {P[j]:.3g}" for j in (2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 30, 40, 50)))

# One real recording through our own reading, smoothing, resampling and relative-action steps.
i = min(out, key=lambda r: abs(r["seconds"] - np.median(col("seconds"))))["rec"]
p, q = pos[starts[i]:ends[i]], Rot.from_rotvec(rot[starts[i]:ends[i]]).as_quat(scalar_first=True)
t = np.arange(len(p)) / FS
sp, sq = smooth(p, q, 1 / FS)
tn, poses = resample(t, sp, sq, 0.1)
act = relative_actions(poses)
back = chain(poses[0], act)
dev = np.linalg.norm(sp - p, axis=1) * 1e3
print(f"\nreal recording {i}: {len(p)} samples at 60 Hz -> {len(act)} actions at 10 Hz")
print(f"  chained actions vs resampled path: {max(np.linalg.norm(a[0]-b[0]) for a, b in zip(back, poses))*1e3:.2e} mm")
print(f"  moved by smoothing: median {np.median(dev):.2f}, max {dev.max():.2f} mm")
print(f"  tremor left after smoothing: {rms(sosfiltfilt(TREMOR, p, axis=0))*1e3:.3f} -> {rms(sosfiltfilt(TREMOR, sp, axis=0))*1e3:.3f} mm")
mv, tu = np.linalg.norm(act[:, :3], axis=1), np.rad2deg(np.linalg.norm(act[:, 3:], axis=1))
print(f"  largest action {mv.max()*1e3:.1f} mm / {tu.max():.1f} deg; over our 25 mm / 6 deg limit: {np.mean((mv > .025) | (tu > 6)):.0%} of actions")
o = Path(__file__).resolve().parents[1] / "outputs/umi_human_movement.json"
o.write_text(json.dumps(dict(source="cup_in_the_wild", drawn=N_DRAW, seed=SEED, skipped=skipped, used=len(out), stats=res), indent=1))
