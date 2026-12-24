"""Blue curtains: tied back at every pillar of the side windows, drawn shut behind the rear window."""
import numpy as np

import kit
import shell
import sizes as s
from driver_seat import curve, grid_normals
from lines import END

TIE = 2.72                                           # height of the white bands
LOW, TOP = 1.96, 3.125
WIDTH = [(LOW, .185), (2.30, .165), (2.55, .120), (TIE, .085), (2.86, .140), (3.0, .215), (TOP, .245)]       # half the width of a bunch
AT = (4.03, *s.GLASS_SEAMS, -5.62)                  # X of the pillars
WALL = 1.140                                         # Y of the middle of the folds


def cloth(name, p, outside, through):
    """A grid of points (rows, columns, 3) as cloth; outside: a direction that the lit side looks to; through: how much brighter it is because light from the other side shines through."""
    r, c, _ = p.shape; n = grid_normals(p); n = n if np.sum(n @ np.asarray(outside, float)) > 0 else -n; i, j = np.meshgrid(np.arange(r - 1), np.arange(c - 1), indexing='ij'); q = lambda a, b: ((i + a) * c + j + b).ravel()
    f = np.stack([q(0, 0), q(0, 1), q(1, 1), q(1, 0)], 1); v = p.reshape(-1, 3); turn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 3]] - v[f[:, 0]]); f = f if np.sum(turn * n.reshape(-1, 3)[f[:, 0]]) > 0 else f[:, ::-1]
    o = kit.mesh(name, v.tolist(), f.tolist(), 'in_blue', smooth=True); o.data.normals_split_custom_set_from_vertices(n.reshape(-1, 3).tolist()); o.data.attributes.new('tone', 'FLOAT', 'POINT').data.foreach_set('value', [through] * len(v)); return o


def bunch(x, side, seed):
    """One curtain at a pillar, held together by its band."""
    rng = np.random.default_rng(seed); z = np.array([LOW, 2.12, 2.24, 2.36, 2.46, 2.55, 2.62, 2.67, 2.705, 2.735, 2.77, 2.82, 2.88, 2.94, 3.0, 3.06, TOP]); folds = 8; u = np.linspace(-1, 1, folds * 6 + 1); half = curve(z, WIDTH)[:, None]
    phase = np.pi * folds * u + .8 * np.sin(2.1 * u + rng.uniform(0, 6)); deep = np.minimum((.010 + .055 * half) * (1 + .35 * np.sin(5 * u + rng.uniform(0, 6))), .032 - .012 * np.clip((z[:, None] - 2.9) / .12, 0, 1)); lean = np.sign(u) * np.abs(u) ** 1.15
    across = x + half * lean + .30 * deep * np.sin(2 * phase); y = WALL + deep * np.sin(phase) - .012 * np.cos(np.pi * u / 2); return cloth('curtain', np.stack([across, side * y, np.repeat(z[:, None], len(u), 1)], 2), (0, side, 0), 1.3)


def band(x, side):
    w = np.linspace(0, 2 * np.pi, 21)[:-1]; ring = np.stack([x + .094 * np.sign(np.cos(w)) * np.abs(np.cos(w)) ** .6, side * (WALL - .004 + .026 * np.sin(w))], 1); n = len(ring); v = [(a, b, z) for z in (TIE - .024, TIE + .024) for a, b in ring]
    return kit.sharp(kit.mesh('curtain_band', v, [((i, (i + 1) % n, (i + 1) % n + n, i + n) if side > 0 else (i + n, (i + 1) % n + n, (i + 1) % n, i)) for i in range(n)], 'in_light', smooth=True), 60)


def shut(side):
    """One of the two curtains behind the rear window."""
    a = np.linspace(.050, .93, 17 * 6 + 1); t = np.array([2.56, 2.80, 3.05, 3.31]); fold = 2 * np.pi * 17 * np.linspace(0, 1, len(a)); wave = fold + .9 * np.sin(fold / 7.3 + side)
    rows = [shell.point(side * (END - a - .004 * np.sin(2 * wave) - .010 * k * np.sin(fold / 5)), np.full(len(a), h), -.088 + (.013 + .004 * np.sin(fold / 4.1)) * np.sin(wave)) for k, h in enumerate(t)]
    return cloth('curtain_rear', np.array(rows), (-1, 0, 0), 1.7)


def build():
    for side in (1, -1):
        for i, x in enumerate(AT):
            bunch(x, side, 7 * i + side + 1); band(x, side)
        shut(side)
