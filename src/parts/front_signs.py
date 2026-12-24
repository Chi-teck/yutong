"""The YUTONG letters below the windscreen and the round logo on the silver panel."""
import numpy as np

import sizes as s
from body import front_panel
from kit import join
from letters import write
from skin import distance, patch, place, to_object

ANGLES = np.linspace(0, 2 * np.pi, 150, endpoint=False)
# the three arches of the logo: half width and height outside, then inside
ARCHES = ((.0780, .0850, .0735, .0635), (.0560, .0515, .0515, .0355), (.0340, .0295, .0295, .0155))
FOOT = -.0215                                       # the arches stand this far below the middle


def logo(name, middle, z, a, b, base):
    """The logo with its middle at (middle, z), half as wide as a and half as high as b; base is the lift of the body there. All other sizes follow from the width."""
    k = a / .107; wide = .0085 * k
    ellipse = lambda a, b: np.stack([middle + a * np.cos(ANGLES), z + b * np.sin(ANGLES)], 1)
    ring, inner = ellipse(a, b), ellipse(a - wide, b - wide); closed = [np.concatenate([o, o[:1]]) for o in (ring, inner)]
    dome = lambda x, t: base(x, t) + .0035 + .0060 * k * (1 - ((np.abs(x) - middle) / a) ** 2 - ((t - z) / b) ** 2)

    def rim(x, t):
        d = np.minimum(*(distance(c, x, t) for c in closed)) / (wide / 2)
        return base(x, t) + .0030 + .0060 * k * np.sqrt(np.clip(1 - (1 - np.minimum(d, 1)) ** 2, 0, 1))
    parts = [patch(f'{name}_ring', ring, 'chrome', rim, step=.01, holes=(inner,), flange=.012, h=4e-4, rows=tuple(k * d for d in (.0004, .0011, .0022, .0036)))]
    patch(f'{name}_disc', ellipse(a - wide + .002, b - wide + .002), 'panel_black', dome, step=.008, flange=0, h=2e-3)
    for i, (w0, h0, w1, h1) in enumerate(ARCHES * np.array([1, b / .083 / k, 1, b / .083 / k]) * k):
        # a net of rows along the arch and across it, closer together at the edges
        ends = np.array([0, .0004, .0012, .0026]) * k / h0; c = np.linspace(0, np.pi, 46)[2:-2]; c = np.concatenate([ends, c, np.pi - ends[::-1]]); foot = z + FOOT * b / .083
        outer = np.stack([middle + w0 * np.cos(c), foot + h0 * np.sin(c)], 1); under = np.stack([middle + w1 * np.cos(c), foot + h1 * np.sin(c)], 1); edge = np.concatenate([outer, under[::-1], outer[:1]])
        crown = lambda x, t, edge=edge: dome(x, t) + .0008 + .0038 * k * (1 - (1 - np.clip(distance(edge, x, t) / (.0085 * k), 0, 1)) ** 2)
        q = np.array([0, .02, .06, .13, .24, .37, .5]); q = np.concatenate([q, 1 - q[-2::-1]]); m = len(q); v = (outer[:, None] * (1 - q[:, None]) + under[:, None] * q[:, None]).reshape(-1, 2)
        p = (np.arange(len(c) - 1)[:, None] * m + np.arange(m - 1)).ravel(); f = np.concatenate([np.stack([p, p + m, p + m + 1], 1), np.stack([p, p + m + 1, p + 1], 1)])
        parts.append(to_object(f'{name}_arch{i}', *place(*v.T, crown, 4e-4), f, 'chrome', .004))
    join(f'{name}_chrome', parts)


def build():
    logo('logo', 0, s.FRONT_EMBLEM[2], s.FRONT_EMBLEM_WIDTH / 2, s.FRONT_EMBLEM_HEIGHT / 2, front_panel)
    _, end, middle = s.FRONT_LETTERS
    write('front_yutong', 'YUTONG', -end, end, middle, s.FRONT_LETTERS_HEIGHT, -.004)
