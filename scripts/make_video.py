"""Films test 3 (the same fixed start and script) to outputs/test3_scripted_placement.mp4."""
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drywall_sim.env import DrywallEnv
from drywall_sim.script import ScriptRun

FPS, OUT = 25, ROOT / "outputs/test3_scripted_placement.mp4"


def main():
    env = DrywallEnv()
    env.reset(start=(0.0, np.deg2rad(11.5), 0.0))
    renderer = mujoco.Renderer(env.m, 720, 1280)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0  # hide the arm's collision shapes
    font = ImageFont.load_default(26)
    writer = imageio.get_writer(OUT, fps=FPS, quality=8, macro_block_size=8)
    every, count, run = round(1 / FPS / env.cfg.sim_dt), [0], ScriptRun(env)
    phase = ["approach"]
    physics = env._physics_step

    def filmed(info):
        physics(info)
        if count[0] % every == 0:
            renderer.update_scene(env.d, "overview", opt)
            img = Image.fromarray(renderer.render())
            holder = "fixture" if env.fixture.active else "tool" if env.weld.active else "none"
            text = (f"t = {env.d.time:4.1f} s   phase: {phase[0]}\npanel held by: {holder}\n"
                    f"weld force: {np.linalg.norm(env.weld.wrench()[0]):4.1f} N (limit {env.cfg.weld_max_force:.0f})\n"
                    f"wall force: {env.wall_force():4.1f} N (limit 20)")
            ImageDraw.Draw(img).multiline_text((24, 20), text, fill=(255, 255, 255), font=font,
                                               stroke_width=2, stroke_fill=(0, 0, 0))
            writer.append_data(np.asarray(img))
        count[0] += 1

    env._physics_step = filmed
    step = run._step
    run._step = lambda p, pose: (phase.__setitem__(0, p), step(p, pose))[1]
    result = run.run()
    writer.close()
    print("success:", result["success"], "->", OUT)


if __name__ == "__main__":
    main()
