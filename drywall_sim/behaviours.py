"""Hand-made good and bad behaviours, used to check that the reward ranks them sensibly."""
import numpy as np

from .script import EpisodeOver, TaskScript


def _to_wall(b):
    b.pick_and_carry()


def success(b):
    b.pick_and_carry()
    b.place()
    b.hold()


def hover(b):
    """Carry the panel to 6 mm from the wall, then stay there."""
    _to_wall(b)
    b.hold()


def hover_wobble(b):
    """Same, but keep moving back and forth 2 cm, trying to farm the progress score."""
    _to_wall(b)
    for k in range(10**6):
        b.act([0, 0, -0.4 if (k // 2) % 2 == 0 else 0.4, 0, 0, 0])


def nothing(b):
    b.hold()


def hit_wall(b):
    """Carry the panel to the wall, then drive it in at full speed."""
    _to_wall(b)
    while True:
        b.act([0, 0, 1, 0, 0, 0])


def drop_carried(b):
    """Lose the panel mid-carry: a 100 N tug at 6 s breaks the weld."""
    old = b.on_step

    def tug(out):
        if old:
            old(out)
        if b.t.steps == 60:
            b.s.d.xfrc_applied[b.s.panel_body, 2] = -100
    b.on_step = tug
    success(b)


def knock_off(b):
    """Shove the panel off the rack without attaching (a push on the panel itself)."""
    b.s.d.xfrc_applied[b.s.panel_body, :3] = -15 * b.s.panel_pose()[1][:, 2]
    b.hold()


def fail_early(b):
    """Dive at full speed so that the robot hits something as soon as possible."""
    while True:
        b.act([0, -1, 0, 0, 0, 0])


BEHAVIOURS = [success, hover, hover_wobble, nothing, hit_wall, drop_carried, knock_off, fail_early]
EXPECTED = dict(success="success", hover="timeout", hover_wobble="timeout", nothing="timeout", hit_wall="wall_force",
                drop_carried="weld_broken", knock_off="dropped", fail_early="robot_hit")
HAND = dict(success=40, hover=-1, nothing=-3, hit_wall=-13, drop_carried=-20, fail_early=-25)


def play(task, behaviour, **reset):
    """Returns a list of (reward, info), one per step."""
    log = []
    task.reset(**reset)
    try:
        behaviour(TaskScript(task, on_step=lambda out: log.append((out[1], out[4]))))
    except EpisodeOver:
        pass
    task.sim.d.xfrc_applied[:] = 0
    return log
