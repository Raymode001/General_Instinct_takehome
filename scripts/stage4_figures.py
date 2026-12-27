"""Stage 4 pictures: side-by-side video, one path plot, one rejected recording, one failed replay."""
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.geometry import compose, inverse, mat_to_quat, quat_to_mat
from drywall_sim.task import DrywallTask
from drywall_sim.umi_convert import SIGNAL_DELAY, convert
from drywall_sim.umi_data import BC_METHOD, METHODS, load_recording
from drywall_sim.umi_layout import TOOL_TO_CAMERA
from drywall_sim.umi_record import HumanEffects, capture, make_recording
from drywall_sim.umi_replay import RobotSheet, replay

OUT, INK, MUTED, GRID = ROOT / "outputs", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, CRITICAL = "#257de0", "#f47230", "#c62828"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 11})


def side_by_side(seed, group, out, title):
    """Wrist view | fixed view | robot replay, lined up by recording time."""
    folder, task = ROOT / "data/umi" / group / str(seed), DrywallTask()
    wrist, fixed = ([f for f in imageio.get_reader(folder / f"{n}.mp4")] for n in ("wrist", "fixed"))
    c = convert(load_recording(folder), RobotSheet(task.sim), **METHODS[BC_METHOD]["convert"])
    font, small = ImageFont.load_default(18), ImageFont.load_default(15)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    S, frames, trace = 448, [], []
    with mujoco.Renderer(task.sim.m, S, S) as r:
        def on(k, info):
            s = info["sim"]
            trace.append((k * 0.1, s["weld_torque"], s["weld_force"], info["wall_force_peak"]))
            src = c.source_time[min(k, len(c.source_time) - 1)]
            i = min(int(src * 10), len(wrist) - 1)
            r.update_scene(task.sim.d, "overview", opt)
            canvas = Image.new("RGB", (3 * S, S + 72), "#191919")
            for j, im in enumerate((wrist[i], fixed[i], r.render())):
                canvas.paste(Image.fromarray(np.asarray(im)).resize((S, S)), (j * S, 36))
            d = ImageDraw.Draw(canvas)
            for j, name in enumerate(("Recording: wrist view", "Recording: fixed view", "Robot replay of the converted actions")):
                d.text((j * S + 10, 8), name, fill="white", font=font)
            state = info["ending"] or ("held by fixture" if info["fixture_on"] else "attached" if task.sim.weld.active else "not attached")
            d.text((10, S + 44), f"{title}   |   t = {k*0.1:4.1f} s   |   {state}   |   weld {s['weld_torque']:.1f} Nm (limit 5)   |   "
                   f"wall {info['wall_force_peak']:4.1f} N (limit 20)", fill="white", font=small)
            frames.append(np.asarray(canvas))
        result = replay(task, seed, c, METHODS[BC_METHOD]["recover"], on)
    frames += [frames[-1]] * 15
    imageio.mimwrite(out, frames, fps=10, quality=8, macro_block_size=8)
    return result, np.array(trace), c


def rebuild(seed):
    """The same recording again, with the true path next to it (truth is never saved to disk)."""
    truth, task = capture(seed), DrywallTask()
    rec, st, _ = make_recording(truth, task.sim.cfg, HumanEffects())
    to_robot = compose(rec.marker_in_robot, inverse(rec.marker_in_recording))
    ok = np.isfinite(rec.pos[:, 0])
    raw = np.full((len(rec.t), 3), np.nan)
    for i in np.flatnonzero(ok):
        raw[i] = compose(to_robot, compose((rec.pos[i], quat_to_mat(rec.quat[i])), inverse(TOOL_TO_CAMERA)))[0]
    true = np.column_stack([np.interp(st, truth.t, x) for x in truth.tool_pos.T])
    return rec, raw, true, convert(rec, RobotSheet(task.sim), **METHODS[BC_METHOD]["convert"])


def path_plot(seed):
    rec, raw, true, c = rebuild(seed)
    conv = np.array([p[0] for p in c.poses])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), width_ratios=(1, 1.7), layout="constrained")
    for x, col, w, name in ((raw, ORANGE, 2, "shaky recording"), (conv, BLUE, 2, "converted"), (true, INK, 1, "original")):
        ax[0].plot(x[:, 0], x[:, 1], color=col, lw=w, label=name)
    ax[0].set(title="Tool path from above (metres)", xlabel="towards the wall", ylabel="towards the rack (down)", aspect="equal")
    ax[0].annotate("rack", true[np.argmin(np.abs(rec.t - rec.attach_signal))][:2], (8, -4), textcoords="offset points")
    ax[0].annotate("wall", true[np.argmin(np.abs(rec.t - rec.release_signal))][:2], (-8, 8), textcoords="offset points", ha="right")
    ax[0].legend(frameon=False, loc="upper left")
    off = lambda t, x: (x - np.column_stack([np.interp(t, rec.t, k) for k in true.T]))[:, 0] * 1e3
    ax[1].axhline(0, color=INK, lw=1)
    ax[1].plot(rec.t, off(rec.t, raw), color=ORANGE, lw=1.2, label="shaky recording (gaps = tracking lost)")
    ax[1].plot(c.source_time[1:], off(c.source_time, conv)[1:], color=BLUE, lw=2, label="converted")
    both = np.r_[off(rec.t, raw), off(c.source_time, conv)[1:]]
    lo, hi = np.nanmin(both), np.nanmax(both)
    ax[1].text(c.source_time[np.argmin(off(c.source_time, conv))] - 0.8, lo, "steady approach:\nsame line, different timing", color=MUTED, ha="right", va="bottom")
    for te, name in ((rec.attach_signal, "attach"), (rec.release_signal, "release")):
        ax[1].axvline(te - SIGNAL_DELAY, color=MUTED, lw=1, ls=":")
        ax[1].text(te - SIGNAL_DELAY + 0.1, hi + 0.12 * (hi - lo), name, color=MUTED)
    ax[1].set(title="Distance from the original path, towards the wall (mm; 0 = original)", xlabel="recording time (s)",
              ylim=(lo - 0.1 * (hi - lo), hi + 0.35 * (hi - lo)))
    ax[1].legend(frameon=False, loc="upper right", ncols=2)
    fig.suptitle(f"One path: original, shaky recording, converted (seed {seed})", x=0.01, ha="left", weight="bold")
    fig.savefig(OUT / "stage4_path.png", dpi=140)


def rejected_plot(seed, detail):
    rec = load_recording(ROOT / "data/umi/recordings_bad" / str(seed))
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    d = np.linalg.norm(rec.pos - rec.pos[0], axis=1)
    lost = np.flatnonzero(~np.isfinite(d))
    for g in np.split(lost, np.flatnonzero(np.diff(lost) > 1) + 1):
        a, b = rec.t[g[0]], rec.t[g[-1]]
        ax.axvspan(a, b, color=CRITICAL if b - a > 0.5 else MUTED, alpha=0.18, lw=0)
        if b - a > 0.5:
            ax.text((a + b) / 2, np.nanmax(d) * 1.05, "tracking lost\nfor too long", ha="center", va="bottom", color=CRITICAL)
    ax.plot(rec.t, d, color=BLUE, lw=2)
    ax.set(title=f"Rejected recording {seed}: {detail}\n", xlabel="recording time (s)", ylabel="camera distance from start (m)",
           ylim=(0, np.nanmax(d) * 1.3))
    ax.text(0.01, 0.95, "grey: short losses, bridged", transform=ax.transAxes, color=MUTED, va="top")
    fig.savefig(OUT / "stage4_rejected.png", dpi=140)


def failed_plot(seed, trace, ending):
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, layout="constrained")
    for ax, col, limit, name in ((axes[0], 1, 5, "Weld torque (Nm)"), (axes[1], 2, 60, "Weld force (N)"), (axes[2], 3, 20, "Wall force (N)")):
        ax.plot(trace[:, 0], trace[:, col], color=BLUE, lw=2)
        ax.axhline(limit, color=CRITICAL, lw=1.2, ls="--")
        ax.text(0.05, limit, " limit", color=CRITICAL, va="bottom")
        ax.set_title(name)
        ax.set_ylim(0, max(limit, trace[:, col].max()) * 1.25)
    axes[2].set_xlabel("replay time (s)")
    fig.suptitle(f"Failed replay {seed}: ended by {ending} at {trace[-1, 0]:.1f} s", x=0.01, ha="left", weight="bold")
    fig.savefig(OUT / "stage4_failed_replay.png", dpi=140)


if __name__ == "__main__":
    res = json.loads((OUT / f"stage4_replay_{BC_METHOD}.json").read_text())
    rows = {r["seed"]: r for r in res["recordings"]}
    good = next(s for s, r in rows.items() if r.get("ending") == "success")
    bad = next(s for s, r in rows.items() if r.get("ending") == "wall_force")
    rej = res["recordings_bad"][0]
    r, _, _ = side_by_side(good, "recordings", OUT / "stage4_side_by_side.mp4", f"recording {good}")
    assert r["ending"] == "success"
    r, trace, _ = side_by_side(bad, "recordings", OUT / "stage4_failed_replay.mp4", f"recording {bad}, failed")
    failed_plot(bad, trace, r["ending"])
    path_plot(good)
    rejected_plot(rej["seed"], rej["detail"])
    print("success example", good, "| failed", bad, r["ending"], trace[-4:].round(1).tolist(), "| rejected", rej["seed"])
