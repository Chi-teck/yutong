"""The body as one smooth surface. Plain numpy, no Blender here.

A place on the surface is (s, t), both close to metres:
  s  runs around the bus from the middle of the front (0): plus on the left side, minus on the right.
     On the sides s = SIDE_S - x, exactly. The middle of the rear is REAR_S.
  t  is the height, up to T_WALL. Above it, t goes on over the roof edge to the middle of the roof (T_TOP).

point(s, t, lift) gives X, Y, Z; lift moves the point out of the surface (minus: into the body).
The shape is the table in shell.json, written by fit_shell.py: horizontal sections of the body at the levels t.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
X_FRONT, X_REAR = 4.30, -5.00        # between these the sides are straight
S_FRONT, S_REAR = 2.80, 2.20         # length of s from the middle of the front (rear) to the straight side
SIDE_S = X_FRONT + S_FRONT
REAR_S = SIDE_S - X_REAR + S_REAR

T_BOTTOM, T_WALL, T_TOP = 0.355, 3.20, 4.72
LEVELS = np.array([.355, .50, .70, .90, 1.15, 1.45, 1.80, 2.20, 2.60, 2.95, 3.20, 3.36, 3.48, 3.58, 3.68, 3.85, 4.15, 4.45, 4.72])
# z: height; w: half the width; then for each end: x in the middle, sag of the front (rear) towards its edges, and the
# length of the round corner along the bus (cx) and across it (cy, as a part of w)
COLUMNS = ['z', 'w', 'xf', 'sagf', 'cxf', 'cyf', 'xr', 'sagr', 'cxr', 'cyr']
ROUND_F, ROUND_R = 2.3, 2.3          # 2 is an ellipse; more makes the corner start softer


def spline_matrix(knots, at):
    """Matrix M with values(at) = M @ values(knots), natural cubic spline."""
    n = len(knots); h = np.diff(knots)
    A = np.zeros((n, n)); B = np.zeros((n, n)); A[0, 0] = A[-1, -1] = 1
    for i in range(1, n - 1):
        A[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        B[i, i - 1:i + 2] = 6 / h[i - 1], -6 / h[i - 1] - 6 / h[i], 6 / h[i]
    second = np.linalg.solve(A, B)
    at = np.clip(at, knots[0], knots[-1]); k = np.clip(np.searchsorted(knots, at) - 1, 0, n - 2)
    a = (knots[k + 1] - at) / h[k]; b = 1 - a; e = np.eye(n)
    return (a[:, None] * e[k] + b[:, None] * e[k + 1]
            + ((a ** 3 - a)[:, None] * second[k] + (b ** 3 - b)[:, None] * second[k + 1]) * (h[k] ** 2)[:, None] / 6)


def half_end(x, sag, cx, cy, w, power, n_flat, n_corner):
    """From the middle of one end to where its corner meets the side; arguments are columns, result (rows, points) of
    the distance into the bus and of y."""
    x, sag, cx, cy, w = (np.asarray(v)[:, None] for v in (x, sag, cx, cy, w))
    start = 1 - np.clip(cy, .02, .98)
    a = np.linspace(0, np.pi / 2, n_corner)[None]
    eta = np.concatenate([np.linspace(0, 1, n_flat, endpoint=False)[None] * start, start + (1 - start) * np.sin(a) ** (2 / power)], 1)
    into = np.concatenate([np.zeros((len(x), n_flat)), np.repeat(1 - np.cos(a) ** (2 / power), len(x), 0) * cx], 1)
    return sag * eta ** 2 + into, eta * w


def load():
    return np.array(json.loads((HERE / 'shell.json').read_text())['table'])


_table = None


def _section(s, t):
    """X, Y, Z for arrays s >= 0 and t."""
    global _table
    if _table is None:
        _table = load()
    z, w, xf, sf, cxf, cyf, xr, sr, cxr, cyr = (spline_matrix(LEVELS, t) @ _table).T
    w = np.maximum(w, 1e-5)
    out = np.stack([SIDE_S - s, w, z], 1)
    for sel, x, sag, cx, cy, power, sign, x_side, length, along in (
            (s < S_FRONT, xf, sf, cxf, cyf, ROUND_F, 1, X_FRONT, S_FRONT, s),
            (s > SIDE_S - X_REAR, xr, sr, cxr, cyr, ROUND_R, -1, X_REAR, S_REAR, REAR_S - s)):
        i = np.flatnonzero(sel)
        if not len(i):
            continue
        d, y = half_end(x[i], sag[i], cx[i], cy[i], w[i], power, 60, 240)
        px = np.concatenate([x[i][:, None] - sign * d, np.full((len(i), 1), x_side)], 1)
        py = np.concatenate([y, w[i][:, None]], 1)
        run = np.concatenate([np.zeros((len(i), 1)), np.cumsum(np.hypot(np.diff(px), np.diff(py)), 1)], 1)
        want = np.clip(along[i] / length, 0, 1) * run[:, -1]
        k = np.clip((run < want[:, None]).sum(1) - 1, 0, run.shape[1] - 2); r = np.arange(len(i))
        f = (want - run[r, k]) / np.maximum(run[r, k + 1] - run[r, k], 1e-12)
        out[i, 0] = px[r, k] + f * (px[r, k + 1] - px[r, k])
        out[i, 1] = py[r, k] + f * (py[r, k + 1] - py[r, k])
    return out


def _base(s, t):
    out = np.empty((len(s), 3))
    for i in range(0, len(s), 20000):
        a = np.abs(s[i:i + 20000])
        a = np.where(a > REAR_S, 2 * REAR_S - a, a)          # past the middle of the rear: the other side
        flip = np.where(np.abs(s[i:i + 20000]) > REAR_S, -1, 1) * np.where(s[i:i + 20000] < 0, -1, 1)
        out[i:i + 20000] = _section(a, t[i:i + 20000]) * np.stack([np.ones(len(a)), flip, np.ones(len(a))], 1)
    return out


def normal(s, t, h=8e-3):                                # h spans several of the straight pieces that half_end is made of
    s, t = np.broadcast_arrays(np.atleast_1d(np.asarray(s, float)), np.atleast_1d(np.asarray(t, float)))
    t = np.clip(t, T_BOTTOM + h, T_TOP - .01)
    n = np.cross(_base(s + h, t) - _base(s - h, t), _base(s, t + h) - _base(s, t - h))
    return n / np.linalg.norm(n, axis=1, keepdims=True)


_calm = None


def shine(s, t):
    """Normals for light and reflections: on the upper edges and the roof they are averaged over about 10 cm, or lamps would be mirrored there in kinks and swirls. The shape stays."""
    global _calm
    step, low, over = .02, 2.55, .6                       # of the grid; it goes on past the middle of the front and the rear
    if _calm is None:
        S, T = np.arange(-over, REAR_S + over, step), np.arange(low, T_TOP - .01, step)
        n = normal(*(g.ravel() for g in np.meshgrid(S, T))).reshape(len(T), len(S), 3)
        n = np.where(((n[..., 2] < 0) & (T[:, None] > 3.5))[..., None], -n, n)      # the middle of the roof is folded
        blur = lambda x, wide: (lambda k: k / k.sum(1, keepdims=True))(np.exp(-((x[:, None] - x) / wide) ** 2 / 2))
        n = np.stack([blur(S, .07 + .20 * np.clip((t - 3.4) / .4, 0, 1)) @ row for t, row in zip(T, n)])      # s runs faster on the roof, where the sections are smaller
        _calm = np.einsum('ij,jkl->ikl', blur(T, .07), n)
    s, t = np.broadcast_arrays(np.atleast_1d(np.asarray(s, float)), np.atleast_1d(np.asarray(t, float)))
    a = np.where(np.abs(s) > REAR_S, 2 * REAR_S - np.abs(s), np.abs(s)); flip = np.where((np.abs(s) > REAR_S) != (s < 0), -1, 1)
    i, j = (np.clip((v - v0) / step, 0, size - 1.001) for v, v0, size in ((t, low, _calm.shape[0]), (a, -over, _calm.shape[1])))
    k, m = i.astype(int), j.astype(int); i, j = (i - k)[:, None], (j - m)[:, None]
    c = (_calm[k, m] * (1 - j) + _calm[k, m + 1] * j) * (1 - i) + (_calm[k + 1, m] * (1 - j) + _calm[k + 1, m + 1] * j) * i
    c = c * np.stack([np.ones(len(a)), flip, np.ones(len(a))], 1) / np.linalg.norm(c, axis=1, keepdims=True)
    part = np.clip((t - 2.70) / .25, 0, 1)[:, None]; n = normal(s, t) * (1 - part) + c * part
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def point(s, t, lift=0.0):
    s, t = np.broadcast_arrays(np.atleast_1d(np.asarray(s, float)), np.atleast_1d(np.asarray(t, float)))
    p = _base(s, t)
    return p + normal(s, t) * np.reshape(lift, (-1, 1)) if np.any(lift) else p


def indoors(p, depth=.07):
    """Points of floors and walls (n, 3), those outside the body or in its skin pulled in sideways until they lie depth inside: for corners that would stick out where the body is round."""
    p = np.array(p, float); s = np.linspace(0, REAR_S, 900)
    for z in np.unique(p[:, 2].round(3)):
        here = np.abs(p[:, 2] - z) < 6e-4; edge = point(s, np.full(900, np.clip(z, T_BOTTOM + .02, T_WALL)), -depth); w = np.interp(-p[here, 0], -edge[:, 0], edge[:, 1]); p[here, 1] = np.clip(p[here, 1], -w, w)
    return p


def on_roof(x, y):
    """(s, t) of places on the roof given by X and Y."""
    x, y = (np.atleast_1d(np.asarray(v, float)) for v in np.broadcast_arrays(x, y))
    s, t = (g.ravel() for g in np.meshgrid(np.linspace(-REAR_S, REAR_S, 400), np.linspace(3.36, T_TOP - .02, 40)))
    p = _base(s, t); near = ((p[None, :, 0] - x[:, None]) ** 2 + (p[None, :, 1] - y[:, None]) ** 2).argmin(1)
    v = np.stack([s[near], t[near]], 1); h = 1e-4
    for _ in range(15):
        q = _base(*v.T); r = np.stack([x, y], 1) - q[:, :2]
        J = np.stack([(_base(*(v + h * e).T) - q)[:, :2] / h for e in np.eye(2)], 2)
        v = v + np.clip(np.stack([np.linalg.lstsq(j, e, rcond=1e-4)[0] for j, e in zip(J, r)]), -.05, .05)
    return v


def on_side(x, z):
    """(s, t) of places on the left side given by X and Z; Z below T_WALL."""
    x, z = (np.atleast_1d(np.asarray(v, float)) for v in np.broadcast_arrays(x, z))
    low, high = np.full(len(x), .7), np.full(len(x), REAR_S - .7)          # X falls all the way as s grows
    for _ in range(40):
        s = (low + high) / 2; behind = _base(s, z)[:, 0] < x
        low, high = np.where(behind, low, s), np.where(behind, s, high)
    return np.stack([(low + high) / 2, z], 1)


def on_front(y, z):
    """(s, t) of places on the left half of the front given by Y and Z; Z below T_WALL."""
    y, z = (np.atleast_1d(np.asarray(v, float)) for v in np.broadcast_arrays(y, z))
    low, high = np.zeros(len(y)), np.full(len(y), S_FRONT / 2)             # Y grows all the way as s grows
    for _ in range(40):
        s = (low + high) / 2; short = _base(s, z)[:, 1] < y
        low, high = np.where(short, s, low), np.where(short, high, s)
    return np.stack([(low + high) / 2, z], 1)
