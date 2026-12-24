"""The traced lines (lines.json) and helpers to draw outlines in (s, t) on the body surface."""
import json
from pathlib import Path

import numpy as np

import shell

LINE = {k: np.array(v) for k, v in json.loads((Path(__file__).parent / 'lines.json').read_text()).items()}
END = shell.REAR_S
BOTTOM = shell.T_BOTTOM - .1                          # below the lower edge: outlines that go down to it are cut off there

join = lambda *parts: np.concatenate([np.atleast_2d(np.asarray(p, float)) for p in parts])


def corner(a, b, c, radius, n=9):
    """Rounds the corner at b between a and c."""
    a, b, c = (np.asarray(p, float) for p in (a, b, c)); u, v = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
    k = np.linspace(0, 1, n)[:, None]
    return b + u * radius * (1 - k) ** 2 + v * radius * k ** 2


def rounded(points, radius, n=9):
    """A closed outline with all its corners rounded; radius is one number or one for each corner, n: points of a corner."""
    r = np.broadcast_to(radius, len(points)); m = len(points)
    return join(*(corner(points[i - 1], points[i], points[(i + 1) % m], r[i], n) for i in range(m)))


def even(outline, step):
    """A closed outline with points at even distances: for places where the surface bends along straight edges."""
    p = np.concatenate([outline, outline[:1]]); run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    at = np.linspace(0, run[-1], int(run[-1] / step), endpoint=False)
    return np.stack([np.interp(at, run, v) for v in p.T], 1)


def spaced(outline, step):
    """A closed outline that keeps its points and gets more on edges longer than step: for boxes with round corners."""
    p = np.concatenate([outline, outline[:1]]); return join(*(a + (b - a) * np.arange(k)[:, None] / k for a, b in zip(p, p[1:]) for k in [max(1, int(np.ceil(np.hypot(*(b - a)) / step)))]))


def dotted(line, step):
    """An open line with points at even distances."""
    p = np.asarray(line, float); run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))]); at = np.linspace(0, run[-1], int(np.ceil(run[-1] / step)) + 1)
    return np.stack([np.interp(at, run, v) for v in p.T], 1)


def upright(x, t0, t1, step=.1):
    """A line at the same X from t0 to t1."""
    t = np.linspace(t0, t1, max(2, int(np.ceil(abs(t1 - t0) / step)) + 1))
    return shell.on_side(np.full(len(t), x), t)


def level(t, s0, s1, step=.2):
    """A line at the same height from s0 to s1."""
    s = np.linspace(s0, s1, max(2, int(np.ceil(abs(s1 - s0) / step)) + 1))
    return np.stack([s, np.full(len(s), t)], 1)


def s_at(x, t):
    return shell.on_side(x, t)[0, 0]


def across(name, t):
    """s where a traced line passes the height t."""
    line = LINE[name]; line = line[np.argsort(line[:, 1])]
    return np.interp(t, line[:, 1], line[:, 0])
