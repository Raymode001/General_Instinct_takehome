"""Stage 5 videos: one success and one typical failure, from validation starts."""
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.bc import Policy
from drywall_sim.evaluate import rollout
from drywall_sim.task import DrywallTask


def video(name, seed, out, label):
    task, frames, S = DrywallTask(), [], 480
    fonts, opt = [ImageFont.load_default(x) for x in (18, 15)], mujoco.MjvOption()
    opt.geomgroup[3] = 0
    with mujoco.Renderer(task.sim.m, S, S) as r:
        def on(info):
            canvas = Image.new("RGB", (2 * S, S + 72), "#191919")
            for j, cam in enumerate(("overview", "wrist")):
                r.update_scene(task.sim.d, cam, opt)
                canvas.paste(Image.fromarray(r.render()), (j * S, 36))
            d, a = ImageDraw.Draw(canvas), task.prev_action
            state = info["ending"] or ("held by fixture" if info["fixture_on"] else "attached" if task.sim.weld.active else "not attached")
            d.text((10, 8), label, fill="white", font=fonts[0])
            d.text((10, S + 44), f"t = {task.steps*0.1:4.1f} s  |  {state}  |  to grab point {task.sim.grab_error()[0]*1e3:4.0f} mm  |  commanded move "
                   f"{np.linalg.norm(a[:3])*25:4.1f} mm per step  |  wall {info['wall_force_peak']:4.1f} N", fill="white", font=fonts[1])
            frames.append(np.asarray(canvas))
        res = rollout(task, Policy(ROOT / f"policies/bc/{name}.pt"), seed, on)
    imageio.mimwrite(out, frames + frames[-1:] * 15, fps=10, quality=8, macro_block_size=8)
    print(out.name, name, seed, res["cause"], f"{res['final_mm']:.1f} mm, {res['peak_wall']:.1f} N")
    Image.fromarray(frames[len(frames) // 2]).save(sys.argv[1] + f"/{out.stem}.png")


if __name__ == "__main__":
    rows = lambda n: json.loads((ROOT / f"outputs/bc/{n}.json").read_text())
    good = next(r["seed"] for r in rows("a8_prev_s0") if r["ending"] == "success")
    bad = next(r["seed"] for r in rows("a1_prev_s0") if r["cause"] == "time ran out: never attached")
    video("a8_prev_s0", good, ROOT / "outputs/bc/success.mp4", f"Success: 8-action version, start {good} (the main version has none)")
    video("a1_prev_s0", bad, ROOT / "outputs/bc/typical_failure.mp4", f"Typical failure: main version, start {bad}")
