"""Things known by construction, not measured: how the camera is mounted, where the marker is glued."""
import numpy as np

from .geometry import rotvec_to_mat

# Camera on the hand-held tool: 9 cm above and 10 cm behind the cup, looking forward, tilted 25 deg down.
# (Camera axes as in MuJoCo: x right, y up, looking along -z.)
TOOL_TO_CAMERA = (np.array([0.0, 0.09, -0.10]),
                  np.diag([-1.0, 1.0, -1.0]) @ rotvec_to_mat([-np.deg2rad(25), 0, 0]))
# The marker is on the wall, 45 cm beside the centre of the target; same axes as the target.
MARKER_TO_TARGET = (np.array([0.45, 0.0, 0.0]), np.eye(3))

RECORD_HZ = 60.0
SIGNAL_DELAY = 0.10          # s, average delay of the attach/release signal (known because we chose it)
INSTRUCTION = "Pick up the drywall panel from the rack and place it flush on the green target."
