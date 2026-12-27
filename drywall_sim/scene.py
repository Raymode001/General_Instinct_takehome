"""Builds the MuJoCo model: Panda + tool, panel, rack, wall, and the two welds.

Frames: the panel's x is its width, y its height, z points out of its BACK face
(towards rack or wall). The tool's z points out of the cup. So a tool held flush
and square on the panel has the same orientation as the panel.
"""
from pathlib import Path

import mujoco
import numpy as np

from .config import Config
from .geometry import facing, mat_to_quat, rotvec_to_mat

PANDA = Path(__file__).resolve().parents[1] / "third_party/franka_emika_panda/panda_nohand.xml"
BOX = mujoco.mjtGeom.mjGEOM_BOX
CYL = mujoco.mjtGeom.mjGEOM_CYLINDER


def build_model(cfg: Config):
    spec = mujoco.MjSpec.from_file(str(PANDA))
    for key in list(spec.keys):
        spec.delete(key)
    spec.option.timestep = cfg.sim_dt
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]

    # A real Franka cancels its own weight, so the arm links get gravity compensation.
    # The panel does not: its weight is a real load on the arm.
    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1.0

    # Menagerie's motors are far stiffer than a Franka doing contact work (see DECISIONS.md).
    for act in spec.actuators:
        act.gainprm = np.array(act.gainprm) * cfg.motor_scale
        act.biasprm = np.array(act.biasprm) * cfg.motor_scale

    flange = spec.body("attachment")
    # The extra spin keeps joint 7 near the middle of its range when the tool is upright.
    tool = flange.add_body(name="tool", pos=[0, 0, cfg.tool_length], gravcomp=1.0,
                           quat=mat_to_quat(rotvec_to_mat([0, 0, np.pi / 2])))
    L, r = cfg.tool_length, cfg.cup_radius
    tool.add_geom(name="tool_stem", type=CYL, size=[0.015, (L - 0.02) / 2, 0],
                  pos=[0, 0, -0.02 - (L - 0.02) / 2], mass=0.2, rgba=[0.3, 0.3, 0.3, 1])
    tool.add_geom(name="tool_cup", type=CYL, size=[r, 0.01, 0], pos=[0, 0, -0.01],
                  mass=0.1, rgba=[0.1, 0.1, 0.1, 1])
    tool.add_site(name="tool_tip")

    w = spec.worldbody
    w.add_light(pos=[-0.5, -0.5, 2.5], dir=[0.3, 0.2, -1])
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.55, 0.57, 0.6, 1])
    w.add_geom(name="wall", type=BOX, size=[0.05, 0.9, 0.6], pos=[cfg.wall_x + 0.05, 0, 0.6],
               rgba=[0.80, 0.78, 0.72, 1])
    pw, ph, pt = cfg.panel_size
    # Painted target: visual only, it cannot be touched.
    w.add_geom(name="target_region", type=BOX, size=[0.0004, pw / 2, ph / 2],
               pos=[cfg.wall_x, 0, cfg.target_z], rgba=[0.2, 0.75, 0.3, 1], contype=0, conaffinity=0)

    rack = w.add_body(name="rack")  # placed by place_rack()
    grey = [0.45, 0.3, 0.2, 1]
    rack.add_geom(name="rack_shelf", type=BOX, size=[0.4, 0.01, 0.085], pos=[0, -0.01, -0.05], rgba=grey)
    rack.add_geom(name="rack_bar", type=CYL, size=[cfg.bar_radius, 0.4, 0], pos=[0, cfg.bar_height, 0],
                  quat=mat_to_quat(rotvec_to_mat([0, np.pi / 2, 0])), rgba=grey)
    for i, x in enumerate((-0.4, 0.4)):
        h = (cfg.shelf_z + cfg.bar_height) / 2
        rack.add_geom(name=f"rack_post{i}", type=BOX, size=[0.012, h, 0.012],
                      pos=[x, h - cfg.shelf_z, 0.03], rgba=grey)

    panel = w.add_body(name="panel")
    panel.add_freejoint(name="panel_free")
    panel.add_geom(name="panel", type=BOX, size=[pw / 2, ph / 2, pt / 2], mass=cfg.panel_mass,
                   friction=[0.6, 0.005, 0.0001], rgba=[0.93, 0.93, 0.9, 1])

    for name, other in (("tool_weld", "tool"), ("fixture_weld", "world")):
        spec.add_equality(name=name, type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                          name1=other, name2="panel", active=False, solref=[0.005, 1])

    w.add_camera(name="overview", pos=[-1.15, -1.25, 1.35], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
                 targetbody="rack_view")
    w.add_body(name="rack_view", pos=[0.25, -0.2, 0.45])
    # Moved by hand when rendering recordings: the camera on the hand-held tool.
    cam = w.add_body(name="umi_camera", mocap=True)
    cam.add_camera(name="wrist", fovy=100)
    return spec.compile()


def rack_pose(cfg: Config, yaw=0.0):
    """Rack frame: x sideways, y up, z away from the robot. Origin on the shelf, under the bar."""
    c, s = np.cos(cfg.rack_azimuth), np.sin(cfg.rack_azimuth)
    p = np.array([c * cfg.rack_distance, s * cfg.rack_distance, cfg.shelf_z])
    return p, facing(cfg.rack_azimuth + yaw)


def panel_on_rack(cfg: Config, side, lean, yaw):
    """Pose where the bottom back edge just touches the shelf and the back face the bar."""
    h, t = cfg.panel_size[1] / 2, cfg.panel_size[2] / 2
    c, s = np.cos(lean), np.sin(lean)
    y = h * c + t * s
    z = -(t + cfg.bar_radius + (cfg.bar_height - y) * s) / c
    p, R = rack_pose(cfg, yaw)
    return p + R @ np.array([side, y, z]), R @ rotvec_to_mat([lean, 0, 0])


def target_pose(cfg: Config):
    return np.array([cfg.wall_x - cfg.panel_size[2] / 2, 0, cfg.target_z]), facing(0.0)
