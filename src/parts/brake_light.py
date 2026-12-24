"""The high brake light behind the lower edge of the rear window. It is switched off.

A long, slim lamp that follows the glass: a dark housing with a rounded lip, inside it the edge of the red lens, a bright red field at each end and a darker,
deeper middle with two bars and a row of small lights. A clear cover lies over all of it. There are 4 cm between the glass and the curtains.
"""
import numpy as np

import kit
import shell
from lines import END
from skin import strip

HALF, HIGH, LOW = .553, .062, 2.754                   # half the width, the height in the middle, the lower edge there; the rings of the window show the scale
MIDDLE = .258                                         # half the width of the darker middle
DEEP = -.0560                                         # floor of the middle; the glass is at -.028, the curtains begin at -.071


def full(a):
    """How high the lamp is at a, its distance from the middle, compared with the middle: a long even arch with slightly blunt tips."""
    return np.clip(1 - np.clip(np.abs(a) / HALF, 0, 1) ** 3.2, 0, 1) ** .60


def low(a):
    return LOW + .006 * (a / HALF) ** 2 + .12 * HIGH * (1 - full(a))


def reach(d):
    """Where the tips are of an outline that lies d inside the edge."""
    return HALF * (1 - min(1, 2 * d / HIGH) ** (1 / .60)) ** (1 / 3.2)


def at(a, v, d):
    """The height of a place: v from 0, the lower edge, to 1, the upper one, both moved inside by d."""
    return low(a) + d + v * np.maximum(HIGH * full(a) - 2 * d, 0)


def ring(d, n=70):
    """The outline d inside the edge, with more points at the tips."""
    w = np.linspace(-1, 1, n); a = reach(d) * np.sign(w) * (1 - (1 - np.abs(w)) ** 2.4)
    return np.concatenate([np.stack([a, at(a, 0, d)], 1), np.stack([a[-2:0:-1], at(a[-2:0:-1], 1, d)], 1)])


def loft(name, rows, material, angle=50):
    """A frame along the outline. rows: (distance inside the edge, lift), from the outside to the inside."""
    p = [shell.point(END + r[:, 0], r[:, 1], np.full(len(r), h)) for r, h in ((ring(d), h) for d, h in rows)]; n = len(p[0]); j = np.arange(n); k = (j + 1) % n
    f = np.concatenate([np.stack([i * n + j, i * n + k, i * n + n + k, i * n + n + j], 1) for i in range(len(p) - 1)])
    return kit.sharp(kit.mesh(name, np.concatenate(p).tolist(), f.tolist(), material, smooth=True), angle)


def sheet(name, a0, a1, d, lift, material, columns, rows, light=None):
    """A face between the lower and the upper edge from a0 to a1; with a0 > a1 it looks into the bus. lift and light are functions of (a, v)."""
    a, v = np.meshgrid(np.linspace(a0, a1, columns + 1), np.linspace(0, 1, rows + 1)); a, v = a.ravel(), v.ravel(); q = lambda i, j: j * (columns + 1) + i
    p = shell.point(END + a, at(a, v, d), lift(a, v))
    o = kit.mesh(name, p.tolist(), [(q(i, j), q(i + 1, j), q(i + 1, j + 1), q(i, j + 1)) for j in range(rows) for i in range(columns)], material, smooth=True)
    return kit.tone(o, p, light(a, v)) if light else o


def build():
    red, inner = [], .0078
    loft('brake_case', [(.004, -.0690), (0, -.0660), (0, -.0385), (.0004, -.0369), (.0012, -.0361), (.0032, -.0360), (.0041, -.0366), (.0046, -.0380), (.0046, -.0470)], 'in_brake_case')
    sheet('brake_back', reach(.004), -reach(.004), .004, lambda a, v: 0 * a - .0690, 'in_brake_case', 60, 3)      # seen through the side windows
    red.append(loft('brake_edge', [(.0046, -.0470), (.0048, -.0400), (.0054, -.0388), (.0064, -.0385), (.0073, -.0391), (inner, -.0404), (inner, -.0580)], 'in_brake'))
    for side in (1, -1):
        ends = sorted((side * MIDDLE, side * reach(inner)))
        # brighter in the middle, darker towards the tip and the edges, like a shallow reflector
        glow = lambda a, v: (1 - .30 * (2 * v - 1) ** 2) * np.interp(np.abs(a), [MIDDLE, .30, .44, HALF], [1.0, 1.0, .85, .55])
        sheet('brake_field', *ends, inner, lambda a, v: -.0470 - .0035 * (1 - (2 * v - 1) ** 2), 'in_brake_prism', 48, 8, glow)
        a = np.full(2, side * MIDDLE); red.append(strip('brake_wall', np.stack([END + a, at(a, np.array([0, 1]), inner)], 1), .0012, .0090, 'in_brake', DEEP, coarse=True))
    sheet('brake_floor', -MIDDLE, MIDDLE, inner, lambda a, v: 0 * a + DEEP, 'in_brake_dark', 60, 4)
    a = np.linspace(-MIDDLE + .003, MIDDLE - .003, 40)
    for v in (.27, .73):
        red.append(strip('brake_bar', np.stack([END + a, at(a, v, inner)], 1), .0016, .0060, 'in_brake', DEEP, step=.013, coarse=True))
    for a in np.arange(-15.5, 16) * .0160:
        s, t = np.array([END + a]), np.array([at(a, .5, inner)]); kit.turned('brake_led', shell.point(s, t, np.array([DEEP]))[0], [(.0034, 0), (.0034, .0010), (.0024, .0012), (.0021, .0021), (.0012, .0029), (0, .0031)], 'in_brake_led', 1, 12, 40, axis=shell.normal(s, t)[0])
    for o in red:
        kit.tone(o, [(0, 0, 0)], [1.0])
    kit.bright(red, .30)
    cover = sheet('brake_cover', -reach(.0056), reach(.0056), .0056, lambda a, v: -.0382 + .0040 * (1 - (2 * v - 1) ** 2) * full(a), 'clear_brake', 90, 10)
    kit.bright([cover], .70)                          # the glass right in front of it would leave it no light
