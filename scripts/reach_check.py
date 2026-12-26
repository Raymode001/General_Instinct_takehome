"""Can the arm attach, carry and place the panel at the extremes of the start range?

Geometry only (no forces): walk the whole path in 1 cm steps, solve IK at each step,
put the panel where the tool holds it, and measure distances and collisions.
"""
import itertools
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drywall_sim.config import Config
from drywall_sim.geometry import compose, inverse, mat_to_quat
from drywall_sim.home import HOME_Q
from drywall_sim.ik import IKSolver
from drywall_sim.scene import build_model, panel_on_rack, rack_pose
from drywall_sim.waypoints import approach_path, back_off, carry_path, interpolate

cfg = Config()
m = build_model(cfg)
d = mujoco.MjData(m)
ik = IKSolver(m, HOME_Q)
pj = m.joint("panel_free").qposadr[0]
gid = lambda n: m.geom(n).id
solid = [g for g in range(m.ngeom) if m.geom_contype[g]]
group = {}
for g in solid:
    n = m.geom(g).name
    group[g] = "rack" if n.startswith("rack") else n if n in ("panel", "wall", "floor") else \
        "cup" if n == "tool_cup" else "arm"
G = lambda k: [g for g in solid if group[g] == k]
base = [g for g in G("arm") if m.geom_bodyid[g] in (m.body("link0").id, m.body("link1").id)]
moving = [g for g in G("arm") if g not in base] + G("cup")


def clearance(A, B):
    return min(mujoco.mj_geomDistance(m, d, a, b, 0.3, None) for a in A for b in B)


def run(side, lean, yaw, home=HOME_Q, ik=ik):
    r = dict(ik_mm=0.0, ik_deg=0.0, limit_deg=999.0, sing=9.0, arm_env=0.3, arm_panel=0.3,
             panel_rack=0.3, panel_wall=0.3, hits=set())
    p, R = rack_pose(cfg, yaw)
    m.body("rack").pos, m.body("rack").quat = p, mat_to_quat(R)
    panel = panel_on_rack(cfg, side, lean, yaw)
    q = home.copy()
    pose = ik.fk(q)
    app = approach_path(cfg, panel)
    tip = app[-1][1]
    in_tool = compose(inverse(tip), panel)
    path, goal = carry_path(cfg, tip, inverse(in_tool))
    for phase, wp, _ in app + path + [("final", goal, 0), ("retreat", back_off(goal, 0.08), 0)]:
        for pose in interpolate(pose, wp, 0.01, np.deg2rad(3)):
            q, ep, er = ik.solve(pose, q)
            carried = phase not in ("approach", "retreat")
            pp = compose(pose, in_tool) if carried else panel if phase == "approach" else compose(goal, in_tool)
            d.qpos[:7], d.qpos[pj:pj + 3], d.qpos[pj + 3:pj + 7] = q, pp[0], mat_to_quat(pp[1])
            mujoco.mj_forward(m, d)
            for c in d.contact:
                k = tuple(sorted((group[c.geom1], group[c.geom2])))
                ok = (k == ("panel", "rack") and phase in ("approach", "lift")) or \
                     (k == ("panel", "wall") and phase in ("final", "retreat"))
                if not ok and c.dist < 0:
                    r["hits"].add((phase,) + k)
            r["ik_mm"], r["ik_deg"] = max(r["ik_mm"], ep * 1e3), max(r["ik_deg"], np.rad2deg(er))
            r["limit_deg"] = min(r["limit_deg"], np.rad2deg(np.min([q - m.jnt_range[:7, 0], m.jnt_range[:7, 1] - q])))
            r["sing"] = min(r["sing"], np.linalg.svd(ik.jacobian(q), compute_uv=False)[-1])
            r["arm_env"] = min(r["arm_env"], clearance(moving, G("rack") + G("wall") + G("floor")))
            r["arm_panel"] = min(r["arm_panel"], clearance([g for g in moving if group[g] == "arm"], G("panel")))
            if phase == "carry":
                r["panel_rack"] = min(r["panel_rack"], clearance(G("panel"), G("rack")))
                r["panel_wall"] = min(r["panel_wall"], clearance(G("panel"), G("wall")))
    return r


def main():
    lo, hi = cfg.start_lean
    cases = [(0, (lo + hi) / 2, 0)] + list(itertools.product((-cfg.start_side, cfg.start_side), (lo, hi),
                                                          (-cfg.start_yaw, cfg.start_yaw)))
    rng = np.random.default_rng(0)
    cases += [(rng.uniform(-1, 1) * cfg.start_side, rng.uniform(lo, hi), rng.uniform(-1, 1) * cfg.start_yaw)
              for _ in range(30)]
    print("side_cm lean yaw | IK err mm/deg | joint-limit margin deg | min singular | clearance mm: arm-env arm-panel panel-rack panel-wall | hits")
    bad = 0
    for side, lean, yaw in cases:
        r = run(side, lean, yaw)
        ok = not r["hits"] and r["ik_mm"] < 1 and r["ik_deg"] < 0.5
        bad += not ok
        print(f"{side*100:5.0f} {np.rad2deg(lean):5.1f} {np.rad2deg(yaw):4.0f} | {r['ik_mm']:.2f}/{r['ik_deg']:.2f} | "
              f"{r['limit_deg']:5.1f} | {r['sing']:.3f} | {r['arm_env']*1e3:5.0f} {r['arm_panel']*1e3:5.0f} "
              f"{r['panel_rack']*1e3:5.0f} {r['panel_wall']*1e3:5.0f} | {sorted(r['hits']) or 'none'} {'OK' if ok else 'FAIL'}")
    print(f"{len(cases) - bad}/{len(cases)} starts reachable without collision")
    return bad


if __name__ == "__main__":
    sys.exit(main())
