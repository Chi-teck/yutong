"""The two mirrors: a curved arm from the roof corner, whose end lies on the front of the housing like a tongue, the housing with an orange indicator, a large and a
bulging glass at its back, and a small mirror under the arm that looks down.

Everything is made for the left side in bus axes, and the right side is its mirror image with the housing turned by TURN. meshes() needs no Blender. Sizes and
shapes from photos, 1-2 cm uncertain.
"""
import numpy as np

# Housing by height: Y of the inner and outer edge at the back, X of these edges, Y of the inner and outer edge of the front face, X of the front face
HOUSING = np.array([(2.020, 1.298, 1.484, 6.448, 6.420, 1.330, 1.454, 6.545), (2.090, 1.292, 1.493, 6.446, 6.414, 1.330, 1.457, 6.560), (2.180, 1.284, 1.502, 6.440, 6.405, 1.329, 1.465, 6.574), (2.300, 1.272, 1.511, 6.432, 6.394, 1.327, 1.473, 6.588),
                    (2.400, 1.262, 1.514, 6.427, 6.387, 1.323, 1.477, 6.592), (2.500, 1.255, 1.514, 6.424, 6.382, 1.316, 1.477, 6.588), (2.592, 1.252, 1.512, 6.424, 6.382, 1.306, 1.474, 6.578)])
SMOOTH = np.polyfit(HOUSING[:, 0] - 2.3, HOUSING[:, 1:], 3)      # the same as smooth curves
LOW, HIGH = HOUSING[0, 0], HOUSING[-1, 0]
SEAM = .046                                         # the line between the front shell and the frame of the glasses: this far in front of the plane of the back edges
DIVIDER = 2.188                                     # height of the painted bar between the two glasses
PIVOT, TURN = (6.585, 1.418), {1: 0, -1: 12}        # the right mirror is turned (degrees) towards the driver, who sits far from it
# Arm: X, Y, Z of its middle line, half its width across the bus and half its height, at right angles to the line
ARM = np.array([(5.352, 1.288, 2.708, .012, .018), (5.362, 1.290, 2.708, .034, .040), (5.390, 1.294, 2.709, .050, .058), (5.440, 1.298, 2.710, .057, .068), (5.540, 1.300, 2.711, .059, .073), (5.740, 1.305, 2.711, .058, .074), (5.940, 1.322, 2.706, .055, .071),
                (6.120, 1.345, 2.695, .052, .066), (6.280, 1.368, 2.676, .049, .058), (6.400, 1.386, 2.648, .046, .049), (6.490, 1.400, 2.608, .043, .039), (6.552, 1.410, 2.552, .040, .028), (6.583, 1.416, 2.486, .036, .019),
                (6.592, 1.419, 2.428, .031, .014), (6.593, 1.420, 2.398, .026, .012), (6.592, 1.420, 2.384, .016, .009)])
SECTION = [(1.00, .10), (.62, .97), (-.55, 1.00), (-1.0, .55), (-1.0, -.60), (-.55, -1.0), (.55, -1.0), (.93, -.62)]      # outer side, up; the ridge on the outer side divides light and dark


def chaikin(points, times, closed=True):
    p = np.asarray(points, float)
    for _ in range(times):
        n = np.roll(p, -1, 0); p = np.stack([.75 * p + .25 * n, .25 * p + .75 * n], 1).reshape(-1, 2)
    return p


def spline(table, at):
    """Smooth curve through the rows of a table, at row numbers with fractions."""
    p = np.concatenate([2 * table[:1] - table[1:2], table, 2 * table[-1:] - table[-2:-1]]); i = np.clip(np.floor(at).astype(int), 0, len(table) - 2); f = (at - i)[:, None]
    a, b, c, d = (p[i + k] for k in range(4)); return .5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - 3 * c + d - a) * f ** 3)


def grid_faces(rows, columns, around=False):
    i, j = (v.ravel() for v in np.meshgrid(np.arange(rows - 1), np.arange(columns if around else columns - 1), indexing='ij')); k = (j + 1) % columns
    return np.stack([i * columns + j, i * columns + k, (i + 1) * columns + k, (i + 1) * columns + j], 1).tolist()


def across(z):
    """The six numbers of the housing at the height z."""
    return np.stack([np.polyval(c, np.asarray(z, float) - 2.3) for c in SMOOTH.T], -1)


def corner(d, radius):
    """How far a rounded corner is drawn in, at the distance d from the end."""
    k = np.clip(1 - d / radius, 0, 1); return radius * (1 - np.sqrt(1 - k ** 2))


def housing_section(z, u):
    """Points of the shell at the height z: u runs from 0 at the inner back edge over the front to 1 at the outer back edge."""
    yi, yo, xi, xo, fi, fo, xf = across(z)
    top, low = HIGH - z, z - LOW; pull = corner(top, .062) + corner(low, .034)
    yi, yo, fi, fo = yi + pull, yo - pull, fi + .6 * pull, fo - .9 * pull
    deep = min((1 - np.clip(1 - top / .150, 0, 1) ** 1.6) ** (1 / 1.6), np.sqrt(1 - np.clip(1 - low / .050, 0, 1) ** 2))       # the front bends back at the top and the bottom
    line = np.array([(xi, yi), (xi + (xf - xi) * .62 * deep, yi + .30 * (fi - yi)), (xi + (xf - xi) * deep, fi), (xi + (xf + .005 - xi) * deep, (fi + fo) / 2), (xo + (xf - .010 - xo) * deep, fo), (xo + (xf - .010 - xo) * .60 * deep, fo + .72 * (yo - fo)), (xo, yo)])
    # corners rounded, ends kept
    q = [line[0]]
    for a, b, c, r in zip(line, line[1:], line[2:], (.05, .013, .06, .016, .05)):
        da, dc = a - b, c - b; la, lc = max(np.hypot(*da), 1e-9), max(np.hypot(*dc), 1e-9); r1 = (r ** -6. + (.48 * la) ** -6. + (.48 * lc) ** -6.) ** (-1 / 6); k = np.linspace(0, 1, 30)[:, None]
        q.extend(b + da / la * r1 * (1 - k) ** 2 + dc / lc * r1 * k ** 2)
    q.append(line[-1]); q = np.array(q); run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))]) / max(np.hypot(*np.diff(q, axis=0).T).sum(), 1e-9)
    return np.stack([np.interp(u, run, q[:, 0]), np.interp(u, run, q[:, 1]), np.full(np.shape(u), z)], -1)


def heights():
    a = np.sin(np.linspace(0, np.pi / 2, 22)); return np.concatenate([LOW + .05 * (1 - np.cos(np.linspace(0, np.pi / 2, 10))), np.linspace(LOW + .05, HIGH - .150, 13)[1:-1], HIGH - .150 + .150 * a])


def around():
    """Places along the section, closer together at the two front edges."""
    even = np.linspace(0, 1, 400); p = housing_section(2.3, even); d = np.gradient(p[:, :2], axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); turn = np.linalg.norm(np.gradient(d, axis=0), axis=1)
    weight = np.cumsum(.4 / 400 + turn / turn.sum()); return np.interp(np.linspace(weight[0], weight[-1], 46), weight, even)


def shell_mesh():
    z, u = heights(), around(); at = lambda dz, du: np.concatenate([housing_section(h, np.clip(u + du, 0, 1)) for h in np.clip(z + dz, LOW + 1e-4, HIGH - 1e-4)]); v = np.concatenate([housing_section(h, u) for h in z])
    n = np.cross(at(0, .004) - at(0, -.004), at(.0008, 0) - at(-.0008, 0)); n /= np.linalg.norm(n, axis=1, keepdims=True); return v, grid_faces(len(z), len(u)), 'paint_blue', n


def back_place(y, z, out=0.0):
    """A place on the plane of the glasses, out metres in front of it (to the rear of the bus)."""
    yi, yo, xi, xo, *_ = across(z).T; k = (y - yi) / (yo - yi); slope = (xo - xi) / (yo - yi); n = np.stack([-np.ones_like(slope), slope, 0 * slope], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return np.stack([xi + (xo - xi) * k, y, z], -1) + n * np.reshape(out, (-1, 1))


def frame():
    """The painted edge around the glasses and the black plate behind them: pairs of points at the inner and the outer edge."""
    z = heights(); pull = corner(HIGH - z, .062) + corner(z - LOW, .034); yi, yo = across(z)[:, 0] + pull, across(z)[:, 1] - pull; mid, half = (yi + yo) / 2, (yo - yi) / 2; m = (HIGH + LOW) / 2; r = (HIGH - LOW) / 2
    loop = lambda w: (np.concatenate([mid - half * (1 - w / .118), (mid + half * (1 - w / .118))[::-1]]), np.concatenate([m + (z - m) * (1 - w / r), (m + (z - m) * (1 - w / r))[::-1]]))
    rings = [back_place(*loop(w), out) for w, out in ((0, 0), (.0012, .0022), (.0035, .0032), (.0100, .0032), (.0122, .0022), (.0130, 0), (.0130, -.010))]; n = len(rings[0])
    paint = (np.concatenate(rings), grid_faces(len(rings), n, True), 'paint_blue')
    y, h = loop(.0128); k = n // 2; plate = back_place(y, h, -.006); return paint, (plate, [(i, i + 1, n - 2 - i, n - 1 - i)[::-1] for i in range(k - 1)], 'plastic_gloss')


def rounded_box(y0, y1, z0, z1, r, n=9):
    a = np.linspace(0, np.pi / 2, n); out = []
    for cy, cz, start in ((y1 - r, z1 - r, 0), (y0 + r, z1 - r, 1), (y0 + r, z0 + r, 2), (y1 - r, z0 + r, 3)):
        out.append(np.stack([cy + r * np.cos(a + start * np.pi / 2), cz + r * np.sin(a + start * np.pi / 2)], 1))
    return np.concatenate(out)


def pane(half, high, r):
    """An even net over a rectangle with round corners: rows of points from below to above."""
    a = np.linspace(0, np.pi / 2, 6); z = np.concatenate([-high + r * (1 - np.cos(a)), np.linspace(r - high, high - r, 9)[1:-1], high - r + r * np.sin(a)]); pull = r - np.sqrt(np.maximum(r ** 2 - np.maximum(np.abs(z) - high + r, 0) ** 2, 0))
    return np.concatenate([np.stack([np.linspace(-1, 1, 11) * (half - p), np.full(11, h)], 1) for h, p in zip(z, pull)]), [q[::-1] for q in grid_faces(len(z), 11)]


def glass(z0, z1, r, bulge, edge):
    """A glass with rounded corners, bent evenly like a part of a ball, and the black edge around it. Its sides follow the housing."""
    unit = rounded_box(-.105, .105, z0, z1, r) / (.105, 1); middle, high = (z0 + z1) / 2, (z1 - z0) / 2; n = len(unit)

    def ring_at(a, z, out=0.0):
        c = across(z); y = (c[:, 0] + c[:, 1]) / 2 + a * ((c[:, 1] - c[:, 0]) / 2 - .0195)
        return back_place(y, z, edge + bulge * (1 - .5 * (a ** 2 + ((z - middle) / high) ** 2)) + out)
    ring = lambda k, out: ring_at(unit[:, 0] * k, middle + (unit[:, 1] - middle) * k, out)
    (v, f), box = pane(.105, high, r), lambda a, z: ring_at(a / .105, z + middle)
    v = box(v[:, 0], v[:, 1])
    b = np.concatenate([ring(1.050, -.012 - bulge), ring(1.050, 0), ring(1.040, .0016), ring(1.010, .0018), ring(1.0, .0010), ring(1.0, -.002)])
    return (v, f, 'lamp_mirror'), (b, [q[::-1] for q in grid_faces(6, n, True)], 'plastic_gloss')


def arm_frame(at=None):
    at = np.concatenate([np.linspace(0, 3, 10)[:-1], np.linspace(3, 9, 16)[:-1], np.linspace(9, len(ARM) - 1, 22)]) if at is None else at; t = spline(ARM, at)
    d = spline(ARM[:, :3], at + .01) - spline(ARM[:, :3], at - .01); d /= np.linalg.norm(d, axis=1, keepdims=True); side = np.array([0, 1., 0]) - d * d[:, 1:2]; side /= np.linalg.norm(side, axis=1, keepdims=True)
    return at, t[:, :3], side, np.cross(d, side), t[:, 3], t[:, 4]


RING = chaikin(SECTION, 5)


def arm():
    """The normals come from the exact surface, or the many lights of the hangar would show every edge of the mesh."""
    def ring(at):
        _, p, side, up, w, h = arm_frame(at); return p[:, None] + side[:, None] * (RING[None, :, 0] * w[:, None])[..., None] + up[:, None] * (RING[None, :, 1] * h[:, None])[..., None]
    at = arm_frame()[0]; v = ring(at); n = np.cross(ring(at + .02) - ring(at - .02), np.roll(v, -2, 1) - np.roll(v, 2, 1)); n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)
    n *= np.sign(((v - v.mean(1, keepdims=True)) * n).sum((1, 2)))[:, None, None]; keep = np.arange(0, len(RING), 8); v, n = v[:, keep], n[:, keep]; m, k = v.shape[:2]
    return v.reshape(-1, 3), grid_faces(m, k, True) + [tuple(range(k))[::-1], tuple(range((m - 1) * k, m * k))], 'paint_blue', n.reshape(-1, 3)


def arm_place(x, height, lift=.0012):
    """A place on the outer side of the arm: at x along it and the height from -1 to 1."""
    _, p, side, up, w, h = arm_frame(); keep = slice(0, 30); outer = RING[RING[:, 0] > .3]; outer = outer[np.argsort(outer[:, 1])]
    i = lambda v: np.interp(x, p[keep, 0], v[keep]); at = lambda m: np.stack([i(m[:, k]) for k in range(3)], -1); o = np.interp(height, outer[:, 1], outer[:, 0])
    return at(p) + at(side) * (o * i(w) + lift)[:, None] + at(up) * (height * i(h))[:, None]


def ribbon(points, across, half):
    a, b = points - across * half, points + across * half; n = len(points); return np.concatenate([a, b]), [(i, i + 1, i + 1 + n, i + n) for i in range(n - 1)]


def seam():
    """The line around the housing, between the shell and the frame of the glasses."""
    def before(z, u):
        """How far the shell is in front of the plane of the back edges."""
        q = np.array([housing_section(h, np.array([k]))[0] for h, k in zip(z, u)]); yi, yo, xi, xo, *_ = across(z).T; return q[:, 0] - xi - (xo - xi) * (q[:, 1] - yi) / (yo - yi), q
    # from the middle of the front outwards in all directions, until the shell has come that near
    a = np.linspace(0, 2 * np.pi, 220, endpoint=False); d = np.stack([np.cos(a), np.sin(a)], 1); far = 1 / np.abs(d).max(1); place = lambda k: ((LOW + HIGH) / 2 + (HIGH - LOW) / 2 * d[:, 1] * k * far, .5 + .5 * d[:, 0] * k * far); low, high = np.zeros(len(a)), np.ones(len(a))
    for _ in range(22):
        k = (low + high) / 2; ahead = before(*place(k))[0] > SEAM; low, high = np.where(ahead, k, low), np.where(ahead, high, k)
    p = before(*place(low))[1]; p = np.concatenate([p, p[:1]]); run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]); at = np.linspace(0, run[-1], 180, endpoint=False); p = np.stack([np.interp(at, run, v) for v in p.T], 1)
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0); out = p - np.array([0, 1, 0]) * across(p[:, 2])[:, :2].mean(1)[:, None] - np.array([1, 0, 0]) * p[:, :1]; out[:, 2] -= (LOW + HIGH) / 2; out[:, 2] = np.sign(out[:, 2]) * np.maximum(np.abs(out[:, 2]) - .235, 0)
    out -= t * ((out * t).sum(1) / (t * t).sum(1))[:, None]; out /= np.linalg.norm(out, axis=1, keepdims=True); w = np.array([1., 0, 0]) * .0014; n = len(p)
    return np.concatenate([p - w, p + w]) + np.tile(out * .0011, (2, 1)), [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)], 'shadow_black'


def arm_seam():
    """Around the cover at the root of the arm."""
    a = np.linspace(-np.pi / 2, np.pi / 2, 9); x = np.concatenate([np.linspace(5.372, 5.660, 24), 5.660 + .016 * np.cos(a[::-1])[1:-1], np.linspace(5.660, 5.372, 24)]); h = np.concatenate([np.full(24, .30), .30 * np.sin(a[::-1])[1:-1] , np.full(24, -.30)]) - .12
    c = arm_place(x, h); d = np.gradient(c, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); w = np.cross(d, (0, 1., 0)); return *ribbon(c, w / np.linalg.norm(w, axis=1, keepdims=True), .0013), 'shadow_black'


def indicator():
    """The orange strip on the front face, almost flush with it: it bends under the housing at the bottom and has a round top end."""
    wide = .0185; a = np.linspace(0, np.pi / 2, 10); z = np.concatenate([2.306 - wide * (1 - np.cos(a)), np.linspace(2.306 - wide, 2.075, 14)[1:], [2.066, 2.055, 2.045, 2.037, 2.031]]); half = np.maximum(np.concatenate([wide * np.sin(a), np.full(len(z) - 10, wide)]), .0008)
    across_ = np.array([-1, -1, -.93, -.5, 0, .5, .93, 1, 1]); lift = np.array([-.003, .0006, .0012, .0015, .0016, .0015, .0012, .0006, -.003]); rows = []
    for h, w in zip(z, half):
        q = housing_section(h, np.linspace(0, 1, 500)); front = q[100:420]; middle = 1.402 - .008 * (2.3 - h); y = middle + across_ * w; x = np.interp(y, front[:, 1], front[:, 0]); low = housing_section(h - .002, np.linspace(0, 1, 500))[100:420]; high = housing_section(h + .002, np.linspace(0, 1, 500))[100:420]
        lean = (np.interp(y, high[:, 1], high[:, 0]) - np.interp(y, low[:, 1], low[:, 0])) / .004; n = np.stack([np.ones(len(y)), 0 * y, -lean], 1); n /= np.linalg.norm(n, axis=1, keepdims=True); rows.append(np.stack([x, y, np.full(len(y), h)], 1) + n * lift[:, None])
    return np.concatenate(rows), [q[::-1] for q in grid_faces(len(rows), len(across_))], 'lamp_orange'


def look_down():
    """The small mirror on the inner side of the arm: a painted housing that grows out of it, a black edge and a bulging glass that looks at the bus and down."""
    n = np.array([-.14, -.80, -.58]); _, p, side, _, _, _ = arm_frame(np.array([7.45])); u = (spline(ARM[:, :3], np.array([7.5])) - spline(ARM[:, :3], np.array([7.4])))[0]; u /= np.linalg.norm(u)
    n -= u * (n @ u) * .75; n /= np.linalg.norm(n); u -= n * (u @ n); u /= np.linalg.norm(u); w = np.cross(n, u); c = p[0] + .088 * n
    def rings(levels):
        out = []
        for half, high, r, deep in levels:
            b = rounded_box(-half, half, -high, high, r, 9); out.append(c + b[:, :1] * u + b[:, 1:] * w + deep * n)
        return np.concatenate(out), len(b)
    a = np.linspace(0, np.pi / 2, 6); edge = [(.0990 + .010 * np.cos(k), .0610 + .010 * np.cos(k), .027 + .010 * np.cos(k), -.010 + .010 * np.sin(k)) for k in a]
    v, m = rings([(.078, .030, .026, -.092), (.096, .054, .034, -.060), (.106, .068, .037, -.034), *edge, (.0945, .0565, .0235, -.0006), (.0935, .0555, .0225, -.0030), (.0935, .0555, .0225, -.0100)])
    paint = (v, grid_faces(len(v) // m, m, True), 'paint_blue'); v, m = rings([(.0936, .0556, .0225, -.0070), (.0925, .0545, .0215, -.0045), (.0850, .0470, .0150, -.0045), (.0840, .0460, .0140, -.0060)]); black = (v, grid_faces(4, m, True), 'plastic_gloss')
    v, f = pane(.0842, .0462, .0142); a, b = v.T; glass_ = c + a[:, None] * u + b[:, None] * w + (-.0062 + .0075 * (1 - .5 * ((a / .084) ** 2 + (b / .046) ** 2)))[:, None] * n
    return paint, black, (glass_, [q[::-1] for q in f], 'lamp_mirror')


def meshes(sign=1):
    """All parts of one mirror, still in the place of the left one: name: (points, faces, material[, normals])."""
    paint, plate = frame(); large, large_edge = glass(DIVIDER + .0215, 2.566, .022, .0025, .0015); small, small_edge = glass(2.042, DIVIDER - .0215, .040, .021, .001)
    lp, le, lg = look_down(); housing = {'housing': shell_mesh(), 'frame': paint, 'plate': plate, 'bar': bar(), 'glass_large': large, 'edge_large': large_edge, 'glass_small': small, 'edge_small': small_edge, 'seam': seam(), 'indicator': indicator()}
    a = np.radians(TURN[sign]); turn = np.array([(np.cos(a), np.sin(a), 0), (-np.sin(a), np.cos(a), 0), (0, 0, 1)]); at = np.array([*PIVOT, 0])
    housing = {k: ((np.asarray(v) - at) @ turn + at, f, m, *(q @ turn for q in rest)) for k, (v, f, m, *rest) in housing.items()}
    return {**housing, 'arm': arm(), 'arm_seam': arm_seam(), 'look_down': lp, 'look_down_edge': le, 'look_down_glass': lg}


def bar():
    """The painted bar between the two glasses."""
    a = np.linspace(0, np.pi / 2, 5); z = np.concatenate([[-.0105], -.0075 - .003 * np.cos(a), .0075 + .003 * np.cos(a[::-1]), [.0105]]) + DIVIDER; out = np.concatenate([[-.006], .003 * np.sin(a), .003 * np.sin(a[::-1]), [-.006]]); rows = []
    for w in np.linspace(-1, 1, 9):
        c = across(z); rows.append(back_place((c[:, 0] + c[:, 1]) / 2 + w * ((c[:, 1] - c[:, 0]) / 2 - .010), z, out))
    return np.concatenate(rows), grid_faces(9, len(z)), 'paint_blue'


def build():
    from kit import join, mesh, sharp
    groups = {'mirror_paint': ('housing', 'frame', 'bar', 'arm', 'look_down'), 'mirror_black': ('plate', 'edge_large', 'edge_small', 'look_down_edge'), 'mirror_glass': ('glass_large', 'glass_small', 'look_down_glass'), 'mirror_seams': ('seam', 'arm_seam'), 'mirror_indicator': ('indicator',)}
    made = {sign: meshes(sign) for sign in (1, -1)}
    for name, parts in groups.items():
        objects = []
        for sign in (1, -1):
            for part in parts:
                v, f, material, *normals = made[sign][part]; o = mesh(f'{part}_{sign}', (np.asarray(v) * (1, sign, 1)).tolist(), [tuple(q)[::sign] for q in f], material, smooth=True); objects.append(o)
                if normals:
                    o.data.normals_split_custom_set_from_vertices((normals[0] * (1, sign, 1)).tolist())
                else:
                    sharp(o, 40)
        join(name, objects)
