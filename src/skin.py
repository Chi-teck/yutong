"""Pieces of the body surface (shell.py) as Blender objects.

map_out   cuts the whole surface into regions that share their edges exactly; gap() makes the gaps between panels
patch     lays one small piece on the surface
strip     lays a raised strip along a line on the surface
Outlines are lists of (s, t). A lift is a number or a function of (s, t): metres out of the surface, minus is into the body.
"""
from collections import namedtuple

import numpy as np
from mathutils.geometry import delaunay_2d_cdt

import kit
import shell

# material None makes a hole; with only='name' (or several names) the region covers nothing outside the regions of that name
# side: 0 both sides of the bus, 1 only the left, -1 only the right
# round > 0 makes a gap or an opening: the pieces next to it get edges rounded with this radius, which reach into it
# regions with the same name and material become one object
Region = namedtuple('Region', 'name material outline lift only side round', defaults=(0.0, None, 0, 0.0))
FLANGE = .045            # edges are folded into the body this far, so that steps and holes show a thickness
TIGHT = ((12.35, 13.45, 3.12, 3.95, .013), (1.10, 2.30, 3.10, 3.75, .013),      # (s from, to, t from, to, step) of places that need a fine mesh for reflections and shadows: roof corners at the rear and the front,
         (.70, 1.27, .43, .78, .008), (0, .26, .755, .97, .010), (0, .34, .42, .72, .012),      # fog lamp pockets, around the logo and the front plate
         (13.39, 13.90, 1.17, 1.87, .012), (13.93, 14.28, 1.17, 1.60, .012), (13.10, 13.46, .55, .82, .010),      # around the rear grilles, the plate and the round rear lamps,
         (13.47, 13.72, 2.03, 2.13, .009), (13.53, 14.28, .87, 1.06, .016))      # the ends of the slope at the top of the engine cover, the badges
FLOOR = .075             # the sides of gaps go down to this depth below the smooth surface, deeper than any gap


def ramp(a, b, x):
    """0 below a, 1 above b, smooth between."""
    x = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def distance(line, s, t):
    """How far the points are from a line."""
    line = np.asarray(line, float); p = np.stack([s, t], 1); a, b = line[:-1], line[1:]; d = b - a
    out = np.full(len(p), np.inf)
    for i in range(0, len(p), 4000):
        q = p[i:i + 4000, None] - a[None]
        k = np.clip((q * d).sum(2) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
        out[i:i + 4000] = np.linalg.norm(q - k[..., None] * d, axis=2).min(1)
    return out


def inside(outline, s, t):
    o = np.asarray(outline, float); hit = np.zeros(len(s), bool)
    box = np.flatnonzero((s >= o[:, 0].min()) & (s <= o[:, 0].max()) & (t >= o[:, 1].min()) & (t <= o[:, 1].max()))
    if len(box) < len(s):
        hit[box] = inside(o, s[box], t[box]) if len(box) else False
        return hit
    for (s0, t0), (s1, t1) in zip(o, np.roll(o, -1, 0)):
        if t0 != t1:
            hit ^= ((t0 > t) != (t1 > t)) & (s < s0 + (t - t0) * (s1 - s0) / (t1 - t0))
    return hit


def offset(line, d):
    """The line moved by d to the left of its direction; corners stay corners. A closed line ends at its first point."""
    p = np.asarray(line, float); u = np.diff(p, axis=0); u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    closed = np.allclose(p[0], p[-1])
    a, b = np.concatenate([u[-1:] if closed else u[:1], u]), np.concatenate([u, u[:1] if closed else u[-1:]])
    m = a + b; m /= np.maximum((m * m).sum(1, keepdims=True), .5) / 2
    return p + d * np.stack([-m[:, 1], m[:, 0]], 1)


def ribbon(line, half):
    """Outline of a strip with the line in its middle."""
    return np.concatenate([offset(line, half), offset(line, -half)[::-1]])


def gap(line, width=.008, round=.005, depth=.03, side=0, name='gaps', material='shadow_black'):
    """A gap between two panels, seen as wide as width, with rounded edges and a dark bottom."""
    return Region(name, material, ribbon(line, width / 2 + round), -depth, None, side, round)


def dense(outline):
    """More points on long edges, so that they follow the curve of the body; many where it curls in at the bottom."""
    o = np.asarray(outline, float); out = []
    for a, b in zip(o, np.roll(o, -1, 0)):
        up = abs(b[1] - a[1]); k = max(1, int(np.ceil(max(abs(b[0] - a[0]) / .2, up / (.012 if min(a[1], b[1]) < .40 else .06)))))
        out.append(a + (b - a) * np.arange(k)[:, None] / k)
    return np.concatenate(out)


def beside(line, offsets):
    """Points in rows on both sides of a line, for a fine mesh where the surface bends. Lines that reach the middle of the
    front or the rear get a row of points exactly there. An offset below 0 makes only the row to the right of the line's direction."""
    line = np.asarray(line, float); d = np.gradient(line, axis=0); n = np.stack([-d[:, 1], d[:, 0]], 1); n /= np.linalg.norm(n, axis=1, keepdims=True)
    p = np.concatenate([line + n * o * k for o in offsets for k in ((1, -1) if o > 0 else (1,))])
    p = p[(p[:, 0] > .012) & (p[:, 0] < shell.REAR_S - .012)]
    for end in (line[0], line[-1]):
        for middle in (0, shell.REAR_S):
            if abs(end[0] - middle) < .04:
                p = np.concatenate([p, [(middle, end[1] + o * k) for o in offsets for k in (1, -1)]])
    return p


def triangles(points, outlines):
    """Triangles over the points that keep the outlines as edges. Gives points, triangles."""
    verts, edges = [tuple(p) for p in np.concatenate([points, *outlines])], []
    first = len(points)
    for o in outlines:
        edges += [(first + i, first + (i + 1) % len(o)) for i in range(len(o))]; first += len(o)
    v, _, f, *_ = delaunay_2d_cdt(verts, edges, [], 0, 1e-6, False)
    return np.array([tuple(p) for p in v]), np.array(f)


def place(s, t, lift, h=6e-3):
    """Position and normal of points on the lifted surface; then the same on the smooth surface, where edges are folded in along the normal."""
    base, straight = shell.point(s, t), shell.normal(s, t)
    if not callable(lift):
        return base + straight * lift, shell.shine(s, t), base, straight
    at = lambda a, b: shell.point(a, b, lift(np.abs(a), b))
    tc = np.clip(t, shell.T_BOTTOM + h, shell.T_TOP - .01)
    n = np.cross(at(s + h, tc) - at(s - h, tc), at(s, tc + h) - at(s, tc - h))
    n = n / np.linalg.norm(n, axis=1, keepdims=True) + shell.shine(s, t) - straight
    return at(s, t), n / np.linalg.norm(n, axis=1, keepdims=True), base, straight


def to_object(name, p, n, base, straight, f, material, flange=FLANGE, rounded=None, walls=None):
    """Joins points at the same place, folds the open edges into the body and gives the object its exact normals.
    rounded: (edges, radius) for open edges that end in a quarter circle before the fold.
    walls: list that takes the folds behind rounded edges as rows of four corners; they are the dark sides of a gap."""
    key = np.round(p / 2e-5).astype(np.int64)
    _, first, same = np.unique(key, axis=0, return_index=True, return_inverse=True)
    p, n, base, straight, same = p[first], n[first], base[first], straight[first], same.ravel(); f = same[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    faces, points, normals = [tuple(x) for x in f.tolist()], [p], [n]
    if flange:
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        _, i, count = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True)
        e = e[i[count == 1]]; m = len(p); radius = np.zeros(len(e))
        if rounded is not None and len(rounded[0]):
            code = lambda q: np.sort(q, 1) @ np.array([m, 1])
            known = code(same[rounded[0]]); order = np.argsort(known); at = np.clip(np.searchsorted(known[order], code(e)), 0, len(known) - 1)
            radius = np.where(known[order][at] == code(e), rounded[1][order][at], 0)
        out = np.cross(p[e[:, 1]] - p[e[:, 0]], n[e[:, 0]]); out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

        def rings(e, layers):
            """Strips along the edges; a layer is (points, normals) for both ends of every edge."""
            k, start = len(e), sum(map(len, points))
            for q, w in layers:
                points.append(q.reshape(-1, 3)); normals.append(w.reshape(-1, 3))
            for l in range(len(layers) - 1):
                a, b = start + 2 * k * l, start + 2 * k * (l + 1); j = np.arange(k)
                faces.extend(map(tuple, np.stack([a + 2 * j + 1, a + 2 * j, b + 2 * j, b + 2 * j + 1], 1).tolist()))

        flat = radius == 0; e0 = e[flat]; o = np.zeros_like(p)                     # smooth along curves, sharp at corners
        for c in (0, 1):
            np.add.at(o, e0[:, c], out[flat])
        o = (o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9))[e0]; own = np.repeat(out[flat][:, None], 2, 1)
        o = np.where((o * own).sum(2, keepdims=True) > .85, o, own)
        rings(e0, [(p[e0], o), (p[e0] - straight[e0] * flange, o)])
        if not flat.all():
            e1, r = e[~flat], radius[~flat][:, None, None]; total = np.zeros_like(p); count = np.zeros(m)
            for c in (0, 1):
                np.add.at(total, e1[:, c], out[~flat]); np.add.at(count, e1[:, c], 1)
            size = np.maximum(np.linalg.norm(total, axis=1), 1e-9); u = (total / size[:, None])[e1]; far = np.minimum(np.maximum(count, 1) / size, 1.5)[e1][..., None]
            layers = [(p[e1] + u * far * r * np.sin(a) - n[e1] * r * (1 - np.cos(a)), n[e1] * np.cos(a) + u * np.sin(a)) for a in np.linspace(0, np.pi / 2, 4)]
            rings(e1, layers); top = layers[-1][0]; height = ((top - base[e1]) * straight[e1]).sum(2, keepdims=True)
            proud = (height > 0).any((1, 2)); side = top - straight[e1] * np.maximum(height + .006, 0) * proud[:, None, None]      # painted as far as it stands out
            rings(e1[proud], [(top[proud], u[proud]), (side[proud], u[proud])])
            top = side; height = np.minimum(height, -.006); deep = top - straight[e1] * (height + FLOOR)
            walls.append(np.stack([top[:, 1], top[:, 0], deep[:, 0], deep[:, 1]], 1))
    obj = kit.mesh(name, np.concatenate(points).tolist(), faces, material, smooth=True)
    obj.data.normals_split_custom_set_from_vertices(np.concatenate(normals).tolist())
    return obj


def background(lines, rows):
    """Even points over one side of the body, finer at the front and rear corners, not too close to the lines or between the rows."""
    s = np.concatenate([np.arange(0, .96, .04), np.arange(.96, 1.5, .02), np.arange(1.52, shell.S_FRONT, .04), np.arange(shell.S_FRONT, shell.REAR_S - shell.S_REAR, .20), np.linspace(shell.REAR_S - shell.S_REAR, shell.REAR_S, 56)])
    t = np.concatenate([[.355, .362, .372, .385, .40], np.arange(.44, 3.0, .05), np.arange(3.0, 3.8, .03), np.linspace(3.8, shell.T_TOP, 11)])
    g = np.stack([a.ravel() for a in np.meshgrid(s, t)], 1)
    for s0, s1, t0, t1, step in TIGHT:
        across = np.arange(s0, s1, step)
        if s1 > shell.REAR_S - .03:                                    # up to the middle of the rear, with points exactly there
            across, s1 = np.append(across[across < shell.REAR_S - step / 2], shell.REAR_S), shell.REAR_S
        fine = np.stack([a.ravel() for a in np.meshgrid(across, np.arange(t0, t1, step))], 1)
        g = np.concatenate([g[~((g[:, 0] > s0 - .01) & (g[:, 0] < s1 + .01) & (g[:, 1] > t0 - .01) & (g[:, 1] < t1 + .01))], fine])
    border = (g[:, 0] == 0) | (g[:, 0] == s[-1]) | (g[:, 1] == t[0]) | (g[:, 1] == t[-1])
    g = g[border | ~close_to_any(lines, g, .014)]
    for line, offsets in rows:
        near = close_to_any([line], g, max(offsets) + .012); line = np.asarray(line, float)
        if not np.allclose(line[0], line[-1]):                       # the points go on right behind the ends of the rows, or large triangles open there
            for a, b in ((line[0], line[1]), (line[-1], line[-2])):
                near &= ((g - a) @ (a - b) <= .010 * np.linalg.norm(a - b)) | (np.linalg.norm(g - a, axis=1) > distance(line, *g.T) + 1e-6)
        g = g[~near]
    return g


def close_to_any(lines, g, limit):
    """Which points are at most limit away from one of the lines. Only points near the box around a line are measured."""
    hit = np.zeros(len(g), bool)
    for line in lines:
        i = np.flatnonzero(~hit & (g >= np.min(line, 0) - limit).all(1) & (g <= np.max(line, 0) + limit).all(1))
        hit[i] = distance(line, *g[i].T) <= limit
    return hit


def cut(regions, rows):
    """The map of one side: points, triangles, the number of the region of each triangle and the radius each edge is rounded with."""
    regions = [r._replace(outline=dense(r.outline)) for r in regions]
    lines = [np.concatenate([r.outline, r.outline[:1]]) for r in regions]
    points, made = background(lines, rows), []
    for line, offsets in rows:
        p = beside(line, offsets); p = p[~close_to_any(lines, p, .0025)]
        for q in made:                                                # rows of two lines may cross, but not with points side by side
            i = np.flatnonzero((p >= q.min(0) - .0045).all(1) & (p <= q.max(0) + .0045).all(1)); p = np.delete(p, i[np.linalg.norm(p[i][:, None] - q[None], axis=2).min(1) <= .0045], 0)
        if min(offsets) < 0 and len(p):                               # rows on one side: the even points stay on the other, and make room here
            i = np.flatnonzero((points > p.min(0) - .006).all(1) & (points < p.max(0) + .006).all(1)); i = i[np.linalg.norm(points[i][:, None] - p[None], axis=2).min(1) < .006]; points = np.delete(points, i, 0)
        made.append(p)
    points = np.concatenate([points, *made])
    border = np.array([(0, shell.T_BOTTOM), (shell.REAR_S, shell.T_BOTTOM), (shell.REAR_S, shell.T_TOP), (0, shell.T_TOP)], float)
    v, f = triangles(points, [border] + [np.asarray(r.outline, float) for r in regions])
    c = v[f].mean(1); keep = (c[:, 0] > 0) & (c[:, 0] < shell.REAR_S) & (c[:, 1] > shell.T_BOTTOM) & (c[:, 1] < shell.T_TOP); f, c = f[keep], c[keep]
    a, b, d = (v[f[:, i]] for i in range(3)); turn = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0])
    f = np.where((turn > 0)[:, None], f, f[:, ::-1])
    owner = np.full(len(f), -1)
    for i, r in enumerate(regions):
        hit = inside(r.outline, *c.T)
        if r.only:
            hit &= np.isin(owner, [j for j, q in enumerate(regions) if q.name in np.atleast_1d(r.only)])
        owner[hit] = i
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); who = np.tile(owner, 3)
    order = np.lexsort((e[:, 1], e[:, 0])); e, who = e[order], who[order]
    pair = np.flatnonzero((e[:-1] == e[1:]).all(1)); e, one, two = e[pair], who[pair], who[pair + 1]
    return v, f, owner, (e, one, two)


def map_out(regions, rows=()):
    """regions: later ones cover earlier ones. rows: lines with a fine mesh next to them, as (line, offsets)."""
    pieces = {}
    for sign in (1, -1):
        here = [r for r in regions if r.side in (0, sign)]
        v, f, owner, (e, one, two) = cut(here, rows); radius = np.array([r.round for r in here] + [0.0])
        for i, r in enumerate(here):
            g = f[owner == i]
            if r.material is None or not len(g):
                continue
            used, g = np.unique(g, return_inverse=True); g = g.reshape(-1, 3); p, n, base, straight = place(sign * v[used, 0], v[used, 1], r.lift)
            edges = np.concatenate([e[one == i], e[two == i]]); far = radius[np.concatenate([two[one == i], one[two == i]])]
            edges, far = edges[far > 0], far[far > 0]
            pieces.setdefault((r.name, r.material, r.round > 0), []).append((p, n, base, straight, g if sign > 0 else g[:, ::-1], np.searchsorted(used, edges).reshape(-1, 2), far))
    made, walls = {}, []
    for (name, material, is_gap), group in pieces.items():
        start = np.cumsum([0] + [len(q[0]) for q in group])
        made[name] = to_object(name, *(np.concatenate([q[i] for q in group]) for i in range(4)), np.concatenate([q[4] + k for q, k in zip(group, start)]), material,
                               0 if is_gap or material.startswith('glass') else FLANGE, (np.concatenate([q[5] + k for q, k in zip(group, start)]), np.concatenate([q[6] for q in group])), walls)
    walls = np.concatenate(walls); k = np.arange(len(walls)) * 4
    made['gap_walls'] = kit.mesh('gap_walls', walls.reshape(-1, 3).tolist(), np.stack([k, k + 1, k + 2, k + 3], 1).tolist(), 'shadow_black')
    return made


def fill(outline, holes=(), step=.06, rows=(), extra=()):
    """Flat triangles between an outline and its holes. Gives points and triangles that turn to the left.
    rows: distances from the edges with a row of points each, for lifts that bend along the edges. extra: more points, for places where the colour changes."""
    closed = []
    for o in (outline, *holes):
        o = np.asarray(o, float); dense = []
        for a, b in zip(o, np.roll(o, -1, 0)):
            k = max(1, int(np.ceil(np.linalg.norm(b - a) / step))); dense.append(a + (b - a) * np.arange(k)[:, None] / k)
        closed.append(np.concatenate(dense))
    o = closed[0]
    within = lambda p: inside(o, *p.T) & ~np.any([inside(h, *p.T) for h in closed[1:]] + [np.zeros(len(p), bool)], axis=0)
    g = np.stack([a.ravel() for a in np.meshgrid(np.arange(o[:, 0].min(), o[:, 0].max(), step), np.arange(o[:, 1].min(), o[:, 1].max(), step))], 1)
    g = g[within(g)]; lines = [np.concatenate([c, c[:1]]) for c in closed]
    if len(g):
        g = g[~close_to_any(lines, g, max(rows, default=0) + step * (.5 if rows else .25))]
    for i, c in enumerate(closed if rows else ()):
        n = np.roll(c, -1, 0) - np.roll(c, 1, 0); n = np.stack([-n[:, 1], n[:, 0]], 1) / np.linalg.norm(n, axis=1, keepdims=True)
        p = np.concatenate([c + n * d * k for d in rows for k in (1, -1)]); far = np.repeat(rows, 2 * len(c)) * .97
        keep = within(p); p, far = p[keep], far[keep]; away = np.stack([distance(l, *p.T) for l in lines])
        g = np.concatenate([g, p[(away[i] >= far) & (away >= far.min()).all(0)]])
    if len(extra):
        extra = np.asarray(extra); extra = extra[within(extra)]; extra = extra[~close_to_any(lines, extra, 3e-4)]; g = np.concatenate([g[~close_to_any([extra], g, step / 3)], extra])
    v, f = triangles(g, closed); f = f[within(v[f].mean(1))]
    a, b, d = (v[f[:, i]] for i in range(3)); turn = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0])
    return v, np.where((turn > 0)[:, None], f, f[:, ::-1])


def banded(o, rows, holes=(), whole=True, step=.06):
    """Like fill, but with a band of even strips along the edges, at the distances rows, which starts with 0: without it, reflections and shading look torn where a surface bends along its edge.
    o: a closed outline that turns to the left; not whole: an open line, the side between its ends gets no band. holes: outlines that turn to the left, each with the distances of its own band."""
    v, f, start = [], [], 0

    def band(line, distances, around):
        nonlocal start
        c = np.concatenate([line, line[:1]]) if around else line; rings = [(offset(c, d)[:-1] if around else offset(c, d)) if d else line for d in distances]; n = len(line); k = n if around else n - 1; turn = 1 if distances[-1] > 0 else -1
        v.append(np.concatenate(rings)); f.extend((start + i * n + j, start + i * n + (j + 1) % n, start + (i + 1) * n + (j + 1) % n, start + (i + 1) * n + j)[::turn] for i in range(len(rings) - 1) for j in range(k)); start += len(v[-1]); return rings[-1]
    inner = band(np.asarray(o, float), rows, whole); gaps = [band(np.asarray(q, float), [-d for d in distances], True) for q, distances in holes]; w, g = fill(inner, gaps, step); v.append(w)
    return np.concatenate(v), np.array([t for q in f for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))] + (g + start).tolist())


def patch(name, outline, material, lift=.002, sign=1, step=.06, flange=FLANGE, holes=(), h=6e-3, rows=(), extra=()):
    """One piece on the surface. The outline is for the left side; sign=-1 puts it on the right. h: size of the smallest bends of the lift;
    rows, extra: see fill."""
    v, f = fill(outline, holes, step, rows, extra); s, t = v.T
    return to_object(name, *place(s * sign, t, lift, h), f if sign > 0 else f[:, ::-1], material, flange)


def strip(name, line, half, height, material, low, sign=1, teeth=0.0, every=.008, step=.004, coarse=False):
    """A raised strip along a line on the surface, from the lift low (a number or a function) up to low + height, with rounded edges and ends.
    teeth: depth of notches across it, one every so many metres. It has a regular mesh, so that notches stay clean.
    coarse: a third of the triangles, for small pieces of which there are many."""
    p = np.asarray(line, float); run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))]); r = min(half, height) * .45
    n = int(np.ceil(run[-1] / (every / (4 if coarse else 8) if teeth else step))) + 1; at = np.linspace(0, run[-1], n)
    ends, up = (r * np.array([0, 0, 1]), np.array([0, .6, 1])) if coarse else (r * np.array([0, 0, .13, .5, 1]), np.array([0, .55, .80, .96, 1])); k = len(ends)      # how the height grows from an end inwards
    at = np.concatenate([ends, at[(at > 1.2 * r) & (at < run[-1] - 1.2 * r)], run[-1] - ends[::-1]]); tall = np.ones(len(at)); tall[:k], tall[-k:] = up, up[::-1]
    c = np.stack([np.interp(at, run, v) for v in p.T], 1)
    d = np.stack([np.interp(at + 1e-3, run, v) - np.interp(at - 1e-3, run, v) for v in p.T], 1); d /= np.linalg.norm(d, axis=1, keepdims=True)
    side = np.concatenate([[1, 1], 1 - r / half * np.array([.13, .5, 1]), [0]]); side = np.concatenate([side, -side[-2::-1]]); level = np.concatenate([[0, .55, .80, .96, 1, 1.03], [1, .96, .80, .55, 0]])
    if coarse:
        side, level = np.array([1, 1, 1 - r / half, r / half - 1, -1, -1]), np.array([0, .6, 1, 1, .6, 0])
    cut = teeth * np.abs(np.sin(np.pi * at / every)) if teeth else 0 * at
    s, t = (c[:, None, i] + (d[:, None, 1] * -1 if i == 0 else d[:, None, 0]) * half * side for i in (0, 1))
    if callable(low):
        low = low(s.ravel(), t.ravel()).reshape(s.shape)
    q = shell.point(sign * s.ravel(), t.ravel(), (low + np.minimum(tall[:, None], 1) * level * height - cut[:, None] * (level > .9)).ravel()); m = len(side)
    f = [(i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j)[::sign] for i in range(len(at) - 1) for j in range(m - 1)]
    return kit.sharp(kit.mesh(name, q.tolist(), f, material, smooth=True), 50)


def well(name, outline, material, high, low, sign=1):
    """The wall of an opening, from the lift high down to low."""
    s, t = dense(outline).T; n = len(s); i = np.arange(n); j = (i + 1) % n
    p = np.concatenate([shell.point(sign * s, t, h) for h in (high, low)])
    return kit.sharp(kit.mesh(name, p.tolist(), np.stack([i, j, j + n, i + n], 1)[:, ::sign].tolist(), material, smooth=True), 40)
