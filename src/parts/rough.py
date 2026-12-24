"""What closes the bus from below. It is rough, as it lies in the dark and hardly shows."""
import numpy as np

import shell
import sizes as s
from body import hem
from kit import box, mesh


def build():
    underside()


def underside():
    """A dark floor that closes the shell, and a dark box below it."""
    p = shell.point(np.linspace(-shell.REAR_S, shell.REAR_S, 480, endpoint=False), .50, -.05)
    x, y = p[:, 0], p[:, 1]
    for axle in (s.FRONT_AXLE, s.REAR_AXLE):
        y = np.where(np.abs(x - axle) < s.ARCH_HALF_WIDTH + .06, np.clip(y, -.6, .6), y)          # room for the wheels
    mesh('rough_floor', [(a, b, .47) for a, b in zip(x, y)], [tuple(range(len(x)))[::-1]], 'shadow_black')
    # behind the lower edge at the front corners, where the inside of the far side would show below the bumper
    for sign in (1, -1):
        x = np.linspace(.95, 2.45, 60); low, high = shell.point(sign * x, hem(x) + .004, -.022), shell.point(sign * x, np.full(60, .48), -.050); n = np.arange(59)
        mesh(f'rough_skirt_{sign}', np.concatenate([low, high]).tolist(), np.stack([n, n + 1, n + 61, n + 60], 1).tolist(), 'shadow_black')
    box('rough_underside', (-4.9, 4.6), (-1.0, 1.0), (0.3, 0.45), 'shadow_black')
