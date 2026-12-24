"""Building blocks of the hangar and of the things in it: patches that keep their own points, collected in `patches`. Used by hangar.py and things.py.

A thing is made in its own axes, inside placed(): x to the right, y out of the wall towards the viewer, z up. Without placed() these are the axes of the bus. Metres.
"""
from collections import namedtuple
from contextlib import contextmanager

import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import tessellate_polygon

import materials

KINDS = ('plain', 'sheet', 'plinth', 'gate', 'steel', 'metal', 'rubber', 'hazard', 'pane', 'glow', 'spring',
         'paint', 'chrome', 'plastic', 'wood', 'board', 'card', 'tread', 'worn')     # surfaces; the page draws each in its own way
GLOW = {'lamp': (30, 30, 29), 'sky': (4.2, 4.6, 5.0), 'window': (2.0, 2.2, 2.4)}     # brightness of what shines, a white wall is about 1
COLOUR = {
    'wall': '#DFE2E3', 'plinth': '#55616C', 'edge': '#3B4249', 'steel': '#66727D', 'truss': '#A9B1B8', 'deck': '#E9EBEB', 'gate': '#CDD2D5', 'frame': '#3B4249',
    'duct': '#B4BABE', 'pipe_red': '#A3231F', 'pipe_grey': '#8E9599', 'yellow': '#E8B010', 'black': '#17191B', 'white': '#F1F2F2',
    'zinc': '#B4B9BC', 'kerb': '#767D82', 'wood': '#A98455', 'rubber': '#1D1E1F', 'cabinet': '#79838B', 'metal': '#A2A8AC', 'card': '#B48F62', 'carton_light': '#C2A075', 'carton_dark': '#A27F55',
    'cabinet_red': '#A5241C', 'cabinet_blue': '#23508F', 'board': '#7C8891', 'dark': '#262A2E', 'hole': '#050506', 'beech': '#B78B57', 'pallet': '#B79A6E', 'tape': '#CDB182', 'handle_red': '#B3261D',
    'handle_yellow': '#D9A514', 'handle_blue': '#1F4FA3', 'sign_red': '#C1201A', 'sign_green': '#0B7A45', 'glass_green': '#B9D64A', 'drum_blue': '#1F4C8C', 'drum_green': '#2C6A4C', 'brass': '#B08A45',
    'cone': '#E4561A', 'crate': '#5F6C77', 'uprights': '#24508C'}

Patch = namedtuple('Patch', 'points probes normals triangles colour glow calm kind wall scene group pattern')
patches = []
look = {'kind': 'plain', 'wall': 0, 'scene': 'both', 'group': 0}     # group: what is drawn together: 0 the hall, 1-4 a wall with its things
frame = [np.zeros(3), np.eye(3)]                                     # of the thing that is being made, see placed()
linear = lambda name: np.array(materials.linear(COLOUR[name])[:3])


# ---- building blocks

@contextmanager
def surface(**k):
    """What is made inside gets this kind (see KINDS), takes its light from the picture of this wall (1-4, 0: from its points), and is
    only in the 'page' (small grooves), only in the 'light' calculation (what lies behind the grooves) or in 'both'."""
    before = dict(look); look.update(k)
    try:
        yield
    finally:
        look.update(before)


@contextmanager
def placed(at=(0, 0, 0), turn=(0, 0, 0), axes=None):
    """What is made inside stands at this place, turned by degrees around x, then y (clockwise for the viewer), then z. axes: the directions of x, y and z."""
    before = list(frame); R = np.eye(3)
    for axis, angle in enumerate(np.radians(turn)):
        one = np.eye(3); a, b = (axis + 1) % 3, (axis + 2) % 3; one[a, a] = one[b, b] = np.cos(angle); one[a, b], one[b, a] = np.sin(angle), -np.sin(angle); R = R @ one
    frame[:] = [before[0] + np.asarray(at, float) @ before[1], (R if axes is None else R @ np.asarray(axes, float)) @ before[1]]
    try:
        yield
    finally:
        frame[:] = before


def add(P, probes, n, triangles, colour, glow=None, calm=False, pattern=None):
    """Stores a patch, with the front of all triangles on the side of the normals. pattern: two numbers from 0 to 1 for each point, for surfaces with a pattern of their own (tread)."""
    P, probes, n, f = np.asarray(P, float) @ frame[1] + frame[0], np.asarray(probes, float) @ frame[1] + frame[0], np.asarray(n, float) @ frame[1], np.asarray(triangles)
    away = (np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]]) * n[f].sum(1)).sum(1) < 0
    f = np.where(away[:, None], f[:, [0, 2, 1]], f)
    kind = 'glow' if glow and look['kind'] == 'plain' else look['kind']
    patches.append(Patch(P, probes, n, f, colour / linear('white') if kind == 'glow' else colour, glow, calm, pattern=pattern, **{**look, 'kind': kind}))


def grid(P, colour, towards=None, away=None, glow=None, shade=1.0, calm=False, inset=.03):
    """A patch given by its points as an array (rows, columns, 3). Its front looks towards or away from a point. calm: large and flat, see smooth().
    inset: light is measured this far inside the patch, or neighbouring pieces would cover the points at its edge."""
    P = np.asarray(P, float); n = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)); n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)
    lost = np.linalg.norm(n, axis=2) < .5                                # the tip of a round body has no direction of its own
    if lost.any():
        n[lost] = (lambda q: q / max(np.linalg.norm(q), 1e-9))(n.reshape(-1, 3).sum(0))
    facing = (np.asarray(towards) - P) if towards is not None else (P - np.asarray(away))
    if (facing * n).sum() < 0:
        n = -n
    Q = P.copy()
    for a, b in ((Q[0], Q[1]), (Q[-1], Q[-2]), (Q[:, 0], Q[:, 1]), (Q[:, -1], Q[:, -2])):
        d = b - a; l = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9); a += d * np.minimum(.4, inset / l)
    r, c = P.shape[:2]; i = np.arange(r * c).reshape(r, c); a, b, d, e = (x.ravel() for x in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
    add(P.reshape(-1, 3), (Q + n * .004).reshape(-1, 3), n.reshape(-1, 3), np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, e], 1)]), linear(colour) * shade, glow, calm)


def steps(a, b, step):
    return np.linspace(a, b, max(2, int(np.ceil(abs(b - a) / step)) + 1))


def face(p, u, v, colour, step=.8, **k):
    """A flat patch from corner p along the vectors u and v."""
    p, u, v = (np.asarray(x, float) for x in (p, u, v)); a, b = steps(0, np.linalg.norm(u), step), steps(0, np.linalg.norm(v), step)
    grid(p + (a / a[-1])[:, None, None] * u + (b / b[-1])[None, :, None] * v, colour, **k)


def block(x, y, z, colour, step=1.0, skip=''):
    """A box; skip names the sides that nobody sees, such as '-z'."""
    lo, hi = np.array([min(q) for q in (x, y, z)], float), np.array([max(q) for q in (x, y, z)], float); middle = (lo + hi) / 2
    for axis in range(3):
        u, v = np.zeros(3), np.zeros(3); u[(axis + 1) % 3], v[(axis + 2) % 3] = (hi - lo)[(axis + 1) % 3], (hi - lo)[(axis + 2) % 3]
        for name, end in (('-', lo), ('+', hi)):
            if name + 'xyz'[axis] not in skip:
                p = lo.copy(); p[axis] = end[axis]; face(p, u, v, colour, step, away=middle)


def beam(a, b, size, colour, step=1.6):
    """A square bar between two points."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = (b - a) / np.linalg.norm(b - a)
    u = np.cross(d, (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0)); u /= np.linalg.norm(u); v = np.cross(d, u); k = steps(0, 1, step / np.linalg.norm(b - a))
    for q, w in ((u, v), (-u, v), (v, u), (-v, u)):
        grid(np.stack([a + (b - a) * k[:, None] + (q + w * e) * size / 2 for e in (-1, 1)], 1), colour, away=(a + b) / 2, inset=.2)


def lathe(profile, centre, colour, axis='z', around=20, length_step=None, calm=False):
    """A round body: profile is a list of (radius, height along the axis)."""
    t = np.linspace(0, 2 * np.pi, around + 1); r, h = np.array(profile, float).T
    P = np.stack([np.outer(r, np.cos(t)), np.outer(r, np.sin(t)), np.outer(h, np.ones_like(t))], 2)
    P = P if axis == 'z' else P[..., [2, 0, 1]] if axis == 'x' else P[..., [1, 2, 0]]
    P = P + np.asarray(centre, float); n = len(profile)
    for i in range(n - 1):                                              # every ring on its own: sharp edges between them
        if r[i] != r[i + 1] or h[i] != h[i + 1]:
            ends = P[i:i + 2]; k = steps(0, 1, (length_step or 9) / max(np.linalg.norm(ends[1, 0] - ends[0, 0]), 1e-6))[:, None, None]
            middle = ends.mean((0, 1)); mostly_flat = abs(h[i + 1] - h[i]) < .3 * abs(r[i + 1] - r[i])
            inner = np.array(centre, float) + 0; inner['xyz'.index(axis)] += (h.min() + h.max()) / 2
            grid(ends[0] + k * (ends[1] - ends[0]), colour, away=inner if mostly_flat else middle, calm=calm)


def spin(profile, colour, centre=(0, 0, 0), axis='z', around=20, step=9, crease=35, pattern=False, inset=.008):
    """A round body with smooth sides. The profile (radius, height along the axis) runs up the outside, then inwards over the top; it is smooth where it bends by less than crease degrees."""
    p = np.array(profile, float); long = np.linalg.norm(np.diff(p, axis=0), axis=1); p = np.concatenate([p[:1]] + [a + (b - a) * steps(0, 1, step / l)[1:, None] for a, b, l in zip(p, p[1:], long)])
    d = np.diff(p, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); n = np.stack([d[:, 1], -d[:, 0]], 1); t = np.linspace(0, 2 * np.pi, around + 1)
    ends = [0] + [i for i in range(1, len(n)) if n[i - 1] @ n[i] < np.cos(np.radians(crease))] + [len(n)]; share = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]); turned = lambda r, h: (lambda q: q if axis == 'z' else q[:, [2, 0, 1]] if axis == 'x' else q[:, [1, 2, 0]])(np.stack([np.outer(r, np.cos(t)), np.outer(r, np.sin(t)), np.outer(h, np.ones_like(t))], 2).reshape(-1, 3))
    for a, b in zip(ends, ends[1:]):
        q, m = p[a:b + 1], np.stack([n[max(i - 1, a)] + n[min(i, b - 1)] for i in range(a, b + 1)]); m /= np.linalg.norm(m, axis=1, keepdims=True); c = q.copy()
        for i, k in ((0, 1), (-1, -2)):
            c[i] += (q[k] - q[i]) * min(.4, inset / max(np.linalg.norm(q[k] - q[i]), 1e-9))
        N = turned(m[:, 0], m[:, 1]); i = np.arange(len(q) * (around + 1)).reshape(len(q), -1); w, x, y, z = (k.ravel() for k in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
        f = np.concatenate([np.stack([w, x, y], 1)[(q[1:, 0] > 1e-6).repeat(around)], np.stack([w, y, z], 1)[(q[:-1, 0] > 1e-6).repeat(around)]])
        add(turned(q[:, 0], q[:, 1]) + centre, turned(c[:, 0], c[:, 1]) + centre + N * .004, N, f, linear(colour), pattern=np.stack([np.repeat(share[a:b + 1] / share[-1], around + 1), np.tile(t / t[-1], len(q))], 1) if pattern else None)


def rbox(x, y, z, colour, r=.004, step=9, skip='', inset=.03):
    """A box with rounded edges of radius r; skip names the sides that nobody sees, such as '-z'. step: the largest distance between two points, for sides on which the light changes."""
    lo, hi = np.array([min(q) for q in (x, y, z)], float), np.array([max(q) for q in (x, y, z)], float); r = min(r, .45 * (hi - lo).min()); P, Q, N, F = [], [], [], []; count = 0; border = {}
    there = lambda axis, s: '-+'[s] + 'xyz'[axis] not in skip; g = [steps(lo[a] + r * there(a, 0), hi[a] - r * there(a, 1), step) for a in range(3)]
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for s in (0, 1):
            if there(a, s):
                m = (len(g[b]), len(g[c])); p = np.zeros((*m, 3)); p[..., a] = (lo, hi)[s][a]; p[..., b], p[..., c] = np.meshgrid(g[b], g[c], indexing='ij'); n = np.zeros(3); n[a] = 2 * s - 1; q = p.copy()
                for k in (b, c):
                    e = min(inset, .3 * (hi[k] - lo[k])); q[..., k] = np.clip(q[..., k], lo[k] + max(e, r), hi[k] - max(e, r))
                i = np.arange(m[0] * m[1]).reshape(m) + count; count += i.size; w, x_, y_, z_ = (k.ravel() for k in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:])); F += [np.stack([w, x_, y_], 1), np.stack([w, y_, z_], 1)]
                P.append(p.reshape(-1, 3)); Q.append(q.reshape(-1, 3) + n * .004); N.append(np.tile(n, (i.size, 1)))
                for e in (0, 1):
                    border[a, s, b, e], border[a, s, c, e] = i[-e], i[:, -e]
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for s in (0, 1):
            for e in (0, 1):
                if there(a, s) and there(b, e):
                    u, v = border[a, s, b, e], border[b, e, a, s]; F += [np.stack([u[:-1], u[1:], v[1:]], 1), np.stack([u[:-1], v[1:], v[:-1]], 1)]
                    F += [np.array([[u[-k], v[-k], border[c, k, a, s][-e]]]) for k in (0, 1) if a == 0 and there(c, k)]
    add(np.concatenate(P), np.concatenate(Q), np.concatenate(N), np.concatenate(F), linear(colour))


def prism(outline, y, colour, r=.002, holes=(), crease=40):
    """A flat piece with an outline of points (x, z), from y[0] at the back, which is left open, to y[1], where its edge is rounded by r."""
    area = lambda p: (p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum(); loops = [np.array(outline, float), *(np.array(h, float) for h in holes)]
    loops = [p if (area(p) > 0) == (i == 0) else p[::-1] for i, p in enumerate(loops)]; inner, P, N, F = [], [], [], []; count = sum(map(len, loops)); start = 0; to = lambda q, d: np.stack([q[:, 0], np.full(len(q), d), q[:, 1]], 1)
    for p in loops:
        k = len(p); e = np.roll(p, -1, 0) - p; e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9); out = np.stack([e[:, 1], -e[:, 0]], 1); m = out + np.roll(out, 1, 0); m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)
        same = (out * np.roll(out, 1, 0)).sum(1) > np.cos(np.radians(crease)); inner.append(p - m * r / np.maximum((m * out).sum(1, keepdims=True), .5)); after = np.roll(np.arange(k), -1)
        n0, n1 = np.where(same[:, None], m, out), np.where(same[after, None], m[after], out)
        P += [to(p, y[1] - r), to(p[after], y[1] - r), to(p, y[0]), to(p[after], y[0])]; N += [to(n0, 0), to(n1, 0)] * 2; a = count + np.arange(k); i = start + np.arange(k); j = start + after
        F += [np.stack(t, 1) for t in ((i, j, a + k), (i, a + k, a), (a, a + k, a + 3 * k), (a, a + 3 * k, a + 2 * k))]; count += 4 * k; start += k
    front = np.concatenate(inner); F.insert(0, np.array(tessellate_polygon([[Vector((*q, 0)) for q in p] for p in inner]))); P = np.concatenate([to(front, y[1]), *P]); N = np.concatenate([np.tile((0, 1, 0), (len(front), 1)), *N])
    add(P, P + N * .004, N, np.concatenate(F), linear(colour))


def flat(outline, y, colour, holes=()):
    """Something printed: a flat outline of points (x, z) at y. It is left out of the light calculation, or the points behind it would turn black."""
    loops = [np.array(p, float) for p in (outline, *holes)]; p = np.concatenate(loops); P = np.stack([p[:, 0], np.full(len(p), y), p[:, 1]], 1); n = np.tile((0., 1, 0), (len(P), 1))
    with surface(scene='page'):
        add(P, P + n * .006, n, tessellate_polygon([[Vector((*q, 0)) for q in p] for p in loops]), linear(colour))


def tube(path, radius, colour, around=6, smooth=0, caps=True):
    """A pipe, hose or handle along a path; smooth: this many pieces between two points, on a curve through all of them."""
    p = np.array(path, float)
    if smooth:
        q = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]]); t = np.linspace(0, 1, smooth, endpoint=False)[:, None]
        p = np.concatenate([.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(q, q[1:], q[2:], q[3:])] + [p[-1:]])
    for a, b, i in ((p[0], p[1], 1), (p[-1], p[-2], len(p))):             # the ends are often inside something and dark: that ends after 4 cm
        if (long := np.linalg.norm(b - a)) > .15:
            p = np.insert(p, i if i == 1 else len(p) - 1, a + (b - a) * .04 / long, 0)
    d = np.stack([p[min(i + 1, len(p) - 1)] - p[max(i - 1, 0)] for i in range(len(p))]); d /= np.linalg.norm(d, axis=1, keepdims=True); u = np.cross(d[0], (0, 0, 1) if abs(d[0][2]) < .9 else (1, 0, 0)); N = []; angles = np.linspace(0, 2 * np.pi, around + 1)[:, None]
    for e in d:
        u = u - e * (u @ e); u /= np.linalg.norm(u); N.append(np.cos(angles) * u + np.sin(angles) * np.cross(e, u))
    N = np.array(N); P = p[:, None] + N * radius; i = np.arange(P[..., 0].size).reshape(len(p), -1); a, b, c, e = (k.ravel() for k in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
    add(P.reshape(-1, 3), (P + N * .004).reshape(-1, 3), N.reshape(-1, 3), np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, e], 1)]), linear(colour))
    for k, s in ((0, -1), (-1, 1)) if caps else ():
        ring = P[k, :-1]; n = np.tile(d[k] * s, (around, 1)); add(ring, ring + n * .004, n, [(0, j, j + 1) for j in range(1, around - 1)], linear(colour))


def arc(x, z, r, a, b, n=8):
    """Points on a circle, from a to b degrees, anticlockwise from the right."""
    t = np.radians(np.linspace(a, b, n)); return [(x + r * np.cos(q), z + r * np.sin(q)) for q in t]


def rounded(x, z, r, n=4):
    """The outline of a rectangle with round corners."""
    return arc(x[1] - r, z[1] - r, r, 0, 90, n) + arc(x[0] + r, z[1] - r, r, 90, 180, n) + arc(x[0] + r, z[0] + r, r, 180, 270, n) + arc(x[1] - r, z[0] + r, r, 270, 360, n)


def text(words, height, place, colour, fine=6):
    """Flat letters in Inter, which comes with Blender; place turns (across, up) into a point. fine: pieces of a curve."""
    words = words.replace('I', '\u0399')                                 # this Inter draws I with serifs; the Greek capital iota is a plain stroke of the same height
    curve = bpy.data.curves.new('text', 'FONT'); curve.font = bpy.data.fonts.load(bpy.utils.system_resource('DATAFILES', path='fonts') + '/Inter.woff2', check_existing=True); curve.body, curve.size, curve.align_x, curve.align_y = words, height, 'CENTER', 'CENTER'; curve.resolution_u = fine
    o = bpy.data.objects.new('text', curve); m = o.to_mesh(); m.calc_loop_triangles()
    p = np.array([v.co[:2] for v in m.vertices]); f = np.array([t.vertices for t in m.loop_triangles])
    P = np.array([place(*q) for q in p]); n = np.cross(np.subtract(place(1, 0), place(0, 0)), np.subtract(place(0, 1), place(0, 0)))
    n = n / np.linalg.norm(n) * (1 if np.array_equal(frame[1], np.eye(3)) else -1); add(P, P + n * .01, np.tile(n, (len(P), 1)), f, linear(colour)); o.to_mesh_clear(); bpy.data.objects.remove(o)      # the axes of a thing are mirrored


def label(words, height, x, y, z, colour, fine=2):
    """Letters on a thing, facing the viewer."""
    with surface(scene='page'):
        text(words, height, lambda a, b: (x + a, y, z + b), colour, fine)
