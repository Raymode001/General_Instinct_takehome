"""Every tunable number in the simulator, in SI units (metres, radians, kg, N)."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Config:
    # timing
    sim_dt: float = 0.002
    control_dt: float = 0.1  # 10 Hz

    # panel: width, height, thickness
    panel_size: tuple = (0.6, 0.4, 0.01)
    panel_mass: float = 1.0

    # layout. The robot base is at the origin; heights are above the floor.
    wall_x: float = 0.62            # wall surface
    target_z: float = 0.55          # height of the target centre
    rack_azimuth: float = -np.pi / 2  # rack is to the robot's right
    rack_distance: float = 0.62     # robot base to the rack's rest bar
    shelf_z: float = 0.30
    bar_height: float = 0.30        # rest bar above the shelf
    bar_radius: float = 0.012

    # start randomization
    start_side: float = 0.05
    start_lean: tuple = (np.deg2rad(8), np.deg2rad(15))
    start_yaw: float = np.deg2rad(10)

    # tool
    tool_length: float = 0.08
    cup_radius: float = 0.03

    # action caps per 0.1 s step
    max_dpos: float = 0.025
    max_drot: float = np.deg2rad(6)

    # joint motor stiffness and damping, as a fraction of Menagerie's values
    motor_scale: float = 0.133

    # Mass the arm controller believes it carries while attached (like Franka's setLoad).
    # Separate from panel_mass on purpose: a real robot only has an estimate.
    payload_estimate: float = 1.0
    payload_ramp: float = 0.2       # s, to phase it in after attaching

    # how far the commanded tool pose may get ahead of the actual one
    max_lead_pos: float = 0.003
    max_lead_rot: float = np.deg2rad(2)
    smooth_rate: float = 25.0       # 1/s, how briskly the motor command follows the requested path

    # attachment
    attach_dist: float = 0.01
    attach_angle: float = np.deg2rad(10)
    weld_max_force: float = 60.0
    weld_max_torque: float = 5.0

    # fixture
    fixture_dist: float = 0.02
    fixture_angle: float = np.deg2rad(5)
    fixture_gap: float = 0.003

    settle_time: float = 0.5        # physics run inside reset()
