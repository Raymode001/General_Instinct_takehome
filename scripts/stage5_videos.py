"""Videos of one success and one typical failure of the final BC policy, from validation starts."""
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


def video(name, seed, out, label, folder="policies/bc2"):
    task, frames, S = DrywallTask(), [], 640
    fonts, opt = [ImageFont.load_default(x) for x in (17, 15)], mujoco.MjvOption()
    opt.geomgroup[3] = 0
    with mujoco.Renderer(task.sim.m, S, S) as r:
        def on(info):
            canvas = Image.new("RGB", (S, S + 96), "#191919")
            for j, cam in enumerate(("overview",)):
                r.update_scene(task.sim.d, cam, opt)
                canvas.paste(Image.fromarray(r.render()), (j * S, 36))
            d, a = ImageDraw.Draw(canvas), task.prev_action
            state = info["ending"] or ("held by fixture" if info["fixture_on"] else "attached" if task.sim.weld.active else "not attached")
            d.text((10, 8), label, fill="white", font=fonts[0])
            d.text((10, S + 44), f"t = {task.steps*0.1:4.1f} s  |  {state}  |  to grab point {task.sim.grab_error()[0]*1e3:4.0f} mm\n"
                   f"commanded move {np.linalg.norm(a[:3])*25:4.1f} mm per step  |  wall {info['wall_force_peak']:4.1f} N", fill="white", font=fonts[1])
            frames.append(np.asarray(canvas))
        res = rollout(task, Policy(ROOT / folder / f"{name}.pt"), seed, on)
    imageio.mimwrite(out, frames + frames[-1:] * 15, fps=10, quality=8, macro_block_size=8)
    print(out.name, name, seed, res["cause"], f"{res['final_mm']:.1f} mm, {res['peak_wall']:.1f} N")
    Image.fromarray(frames[len(frames) // 2]).save(sys.argv[1] + f"/{out.stem}.png")
    return res


if __name__ == "__main__":
    name = "corrections_a1_noprev_s2"      # = policies/bc_final.pt
    rows = json.loads((ROOT / f"outputs/bc2/{name}.json").read_text())
    good = next(r["seed"] for r in rows if r["ending"] == "success" and r["clean"])
    bad = next(r["seed"] for r in rows if r["cause"] == "weld broke at the wall")
    video(name, good, ROOT / "outputs/bc2/success.mp4", f"Success: final BC policy, start {good}")
    video(name, bad, ROOT / "outputs/bc2/typical_failure.mp4", f"Typical failure: final BC policy, start {bad}")
