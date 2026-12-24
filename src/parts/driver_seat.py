"""The driver's seat: cushion, back with its narrow head rest, armrests, belt, side boxes with switches, foot. Shapes from photos.

Cushion and back are grids of points: rows along the seat, in every row a section across it, from the middle to the edge; the other half is its mirror image. y counts from the
middle of the seat, plus is the driver's left. The seams lie on lines of the grid."""
import numpy as np

import kit
import sizes as s
from fabric import TILE
from lines import rounded
from skin import fill, ramp

LEAN = np.radians(7)
UP, AHEAD = np.array([-np.sin(LEAN), 0, np.cos(LEAN)]), np.array([np.cos(LEAN), 0, np.sin(LEAN)])
FOOT = np.array([4.785, s.DRIVER_Y, s.SEAT_TOP - .035])      # where the back meets the cushion: h = 0, d = 0
HIGH = (s.SEAT_HEAD - FOOT[2]) / UP[2]                       # length of the back
BOTTOM = s.SEAT_TOP - .135                                   # lower edge of the cushion


def curve(at, knots):
    """A smooth line through (place, value) pairs that does not swing beyond them."""
    x, y = np.array(knots, float).T; h = np.diff(x); g = np.diff(y) / h; m = np.zeros(len(x)); same = g[:-1] * g[1:] > 0
    m[1:-1][same] = (2 * g[:-1] * g[1:] / np.where(same, g[:-1] + g[1:], 1))[same]
    at = np.clip(at, x[0], x[-1]); k = np.clip(np.searchsorted(x, at) - 1, 0, len(h) - 1); u = (at - x[k]) / h[k]
    return y[k] * (1 + 2 * u) * (1 - u) ** 2 + m[k] * h[k] * u * (1 - u) ** 2 + y[k + 1] * u * u * (3 - 2 * u) + m[k + 1] * h[k] * u * u * (u - 1)


def grid_normals(p):
    a, b = np.gradient(p, axis=0), np.gradient(p, axis=1); n = np.cross(b, a); size = np.linalg.norm(n, axis=2, keepdims=True); return n / np.maximum(size, 1e-12)


def cover(name, p, n, regions, uv):
    """The grid p (rows, columns, 3) as one object for each material; regions gives the material of every cell."""
    r, c, _ = p.shape; i, j = np.meshgrid(np.arange(r - 1), np.arange(c - 1), indexing='ij'); q = lambda a, b: (i + a) * c + j + b; faces = np.stack([q(0, 0), q(0, 1), q(1, 1), q(1, 0)], 2)
    if np.sum(np.cross(p[:-1, 1:] - p[:-1, :-1], p[1:, :-1] - p[:-1, :-1]) * n[:-1, :-1]) < 0:
        faces = faces[..., ::-1]
    for material in sorted(set(regions.ravel())):
        f = faces[regions == material]; used, f = np.unique(f, return_inverse=True); o = kit.mesh(f'{name}_{material[3:]}', p.reshape(-1, 3)[used].tolist(), f.reshape(-1, 4).tolist(), material, smooth=True)
        o.data.normals_split_custom_set_from_vertices(n.reshape(-1, 3)[used].tolist())
        if material == 'in_fabric':
            kit.uvs(o, uv.reshape(-1, 2)[used])


def stitches(name, lines, every=.0092, long=.0056, half=.0008):
    """Pale thread: small pieces along lines of (points, normals) on the leather."""
    v, f = [], []
    for p, n in lines:
        run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]); at = np.arange(.004, run[-1] - long, every); on = lambda q, w: np.stack([np.interp(w, run, x) for x in q.T], 1)
        a, b, m = on(p, at), on(p, at + long), on(n, at + long / 2); d = b - a; side = np.cross(m, d); side *= half / np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9); up = m * .0009; k = np.arange(len(at)) * 4 + 4 * sum(len(x) // 4 for x in v)
        v.append(np.stack([a - side, b - side, b + side, a + side], 1).reshape(-1, 3) + np.repeat(up, 4, 0)); f += np.stack([k, k + 1, k + 2, k + 3], 1).tolist()
    return kit.mesh(name, np.concatenate(v).tolist(), f, 'in_light')


def mirrored(half):
    """Rows of a half section (rows, columns, 3 with y >= 0) from the right edge to the left one."""
    return np.concatenate([half[:, :0:-1] * (1, -1, 1), half], 1)


# ---- cushion: x along the bus, z up
SEAM = .006                                                  # half the width of a seam: it is pressed in between two rows of points


def cushion():
    front = s.SEAT_FRONT; flat = np.concatenate([np.linspace(4.700, 4.94, 8), [4.957, 4.965, 4.973], np.linspace(4.995, front - .068, 7)]); a = np.radians([15, 32, 50, 68, 82])
    x = np.concatenate([flat, front - .068 + .058 * np.sin(a), [front - .006, front - .004, front, front - .002, front - .014]])
    top = np.concatenate([curve(flat, [(4.69, s.SEAT_TOP - .012), (4.80, s.SEAT_TOP - .010), (5.02, s.SEAT_TOP), (front - .068, s.SEAT_TOP - .004)]), s.SEAT_TOP - .004 - .040 * (1 - np.cos(a)), s.SEAT_TOP - np.array([.045, .055, .080, .110, .135])]); top[10] -= .0035
    wide = curve(x, [(4.655, .238), (4.80, .254), (5.02, .257), (5.12, .244), (front, .226)]); seam = curve(x, [(4.655, .160), (4.85, .172), (5.0, .180), (5.10, .192), (front, .196)]); crest = curve(x, [(4.655, .020), (4.80, .040), (4.90, .042), (5.03, .026), (5.13, .004), (front, 0)])
    k = np.array([0, .34, .67]); rows = []
    for x0, z0, w, e, b in zip(x, top, wide, seam, crest):
        bend = np.array([.3, .62, .85, 1, 1, 1]); y = np.concatenate([k * (e - SEAM), [e - SEAM, e, e + SEAM], e + SEAM + (w - e - SEAM) * np.array([.22, .45, .68, .85, .95, 1]), [w + .004, w + .002, w - .012]])
        rise = np.concatenate([.004 * (y[:3] / e) ** 2, [.004, .0005, .007], .007 + b * np.array([.45, .85, 1, .90, .70, .40]) - .030 * np.array([0, 0, .02, .16, .42, .85]), [-.055, -.095, BOTTOM - s.SEAT_TOP]])
        z = BOTTOM + (np.maximum(s.SEAT_TOP + rise, BOTTOM) - BOTTOM) * (z0 - BOTTOM) / .135
        rows.append(np.stack([x0 - .075 * ramp(4.90, front, x0) * (y / .226) ** 5, y, z], 1))
    p = mirrored(np.array(rows)); p[..., 1] += s.DRIVER_Y; n = grid_normals(p); n *= np.sign(n[8, p.shape[1] // 2, 2]); c = p.shape[1] // 2
    j = np.arange(p.shape[1] - 1) + .5; middle = np.abs(j - c) < 4; regions = np.where(middle[None] & (np.arange(len(x) - 1) < len(flat) + 4)[:, None], 'in_fabric', 'in_leather')
    run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p[:, c], axis=0), axis=1))]); cover('seat_cushion', p, n, regions, np.stack([(p[..., 1] - s.DRIVER_Y) / TILE, np.repeat(run[:, None], p.shape[1], 1) / TILE], 2))
    last = len(flat) + 4; threads = [(p[2:last + 1, c + i], n[2:last + 1, c + i]) for i in (5, -5, 6, -6)]                       # along the bolsters, across the front, across the middle
    return threads + [(p[i, c - 4:c + 5], n[i, c - 4:c + 5]) for i in (9, 11, last + 1)]


# ---- back: h upwards along it, d out of it to the front
WIDE = [(-.05, .215), (.08, .240), (.22, .258), (.33, .250), (.43, .226), (.52, .236), (.60, .238), (.645, .220), (.675, .180), (.700, .140), (.725, .117), (.76, .110), (.90, .090), (HIGH, .080)]
SEAM_AT = [(-.05, .142), (.30, .147), (.40, .160), (.50, .196), (.58, .204), (.625, .186), (.655, .150), (.675, .125), (.70, .108), (.76, .098), (HIGH, .074)]
LOW, ROUND = .462, .055                                      # lower end of the leather tongue below the head rest, height of its round part
TONGUE = [(-.05, .045), (LOW - .012, .030), (LOW, .026), *((LOW + ROUND * (1 - np.sqrt(1 - k * k)), .088 * k) for k in (.45, .62, .76, .87, .95, 1)), (.60, .091), (.655, .093), (.70, .088), (HIGH, .062)]
PANEL = .662                                                 # lower edge of the leather of the head rest, which stands out over the tongue


def back_face(h, y):
    """d of the front of the back."""
    y = np.abs(y); w, e = curve(h, WIDE), curve(h, SEAM_AT); a = np.clip((y - e) / np.maximum(w - e, 1e-3), 0, 1); crest = curve(h, [(-.05, .030), (.08, .052), (.25, .056), (.38, .034), (.46, .012), (.60, .010), (.68, 0), (HIGH, 0)])
    out = curve(h, [(-.05, .004), (.18, .020), (.40, .006), (.62, .002), (.70, .006), (HIGH, .014)]) + .006 * ramp(.40, .54, h) * (1 - ramp(.60, .70, h)) * np.cos(np.clip(y / .24, 0, 1) * np.pi / 2)
    head = ramp(PANEL - .004, PANEL + .010, h) * (.018 + .030 * ramp(PANEL, .74, h)) * (1 - .55 * ramp(.060, .112, y) - .45 * ramp(.10, .125, y))
    return out + head + crest * np.sin(np.pi / 2 * np.minimum(a / .55, 1)) - .036 * np.clip((a - .55) / .45, 0, 1) ** 2.2


def back_point(h, y, d):
    h, y, d = np.broadcast_arrays(*(np.asarray(v, float) for v in (h, y, d))); return FOOT + h[..., None] * UP + d[..., None] * AHEAD + np.stack([0 * y, y, 0 * y], -1)


def back():
    h = np.concatenate([np.linspace(-.05, .33, 11), [.352, .358, .364], np.linspace(.39, .45, 3), [.455, LOW, *(LOW + ROUND * (1 - np.sqrt(1 - k * k)) for k in (.45, .62, .76, .87, .95, 1)), .535, .56, .59, .62, .640, .654, PANEL - .003, PANEL + .003, PANEL + .010, .684, .697, .711, .726, .75, .79, .83, .87, HIGH - .035]]); a = np.radians([25, 48, 68, 82, 90])
    h = np.concatenate([h, HIGH - .035 + .035 * np.sin(a)]); shrink = np.concatenate([np.ones(len(h) - 5), np.maximum(np.cos(a), 0) ** .7]); rows = []
    for i, (h0, k) in enumerate(zip(h, shrink)):
        w, e, t = (curve(h0, c) for c in (WIDE, SEAM_AT, TONGUE)); y = np.concatenate([[0, .38 * t, .76 * t, t - .004, t, t + .004], t + .004 + (e - SEAM - t - .004) * np.array([.33, .67, 1]), [e, e + SEAM], e + SEAM + (w - e - SEAM) * np.array([.2, .42, .62, .80, .92, 1])])
        d = back_face(h0, y); thick = curve(h0, [(-.05, .125), (.50, .135), (.62, .110), (.70, .078), (.76, .072), (HIGH, .060)]); d[9] -= .0035 * (h0 < .69); d[4] -= .0020 * (LOW + .004 < h0 < PANEL)
        if h0 in (.358, PANEL - .003): d[:9] -= .0030                                          # the seams across: in the pattern and below the head rest
        edge = d[-1]; y = np.concatenate([y, [w + .003, w + .001, w - .010, w - .034, w * .62, w * .30, 0]]); low = -thick; d = np.concatenate([d, edge + (low - edge) * np.array([.32, .62, .86, .97]), low - np.array([.008, .013, .015]) * min(1, -low / .13)])
        middle = (d[0] + low) / 2; rows.append(back_point(h0, y * k, middle + (d - middle) * k) - (0, s.DRIVER_Y, 0))
    p = mirrored(np.array(rows)); p[..., 1] += s.DRIVER_Y; n = grid_normals(p); c = p.shape[1] // 2; n *= np.sign(n[8, c, 0]); n[-1] = UP; m, j, i = np.meshgrid((h[1:] + h[:-1]) / 2, [0], np.arange(p.shape[1] - 1) + .5, indexing='ij'); m, i = m[:, 0], np.abs(i[:, 0] - c)
    regions = np.full(m.shape, 'in_leather', dtype='<U12'); regions[(i < 9) & (m < .697) & ~((i < 4) & (m > LOW))] = 'in_fabric'; regions[(i > 18) & (m < .64)] = 'in_black'
    cover('seat_back', p, n, regions, np.stack([(p[..., 1] - s.DRIVER_Y) / TILE, np.repeat(h[:, None], p.shape[1], 1) / TILE], 2))
    top = int(np.searchsorted(h, .69)); threads = [(p[1:top, c + k], n[1:top, c + k]) for k in (10, -10, 11, -11)]
    y = lambda t: .074 - .012 * ramp(.70, HIGH, t); up = np.linspace(HIGH - .045, PANEL + .022, 26); low = np.linspace(0, np.pi / 2, 7); side = np.concatenate([np.stack([up, y(up)], 1), np.stack([PANEL + .022 - .014 * np.sin(low), y(PANEL) - .014 * (1 - np.cos(low))], 1)])
    for shift in (0, .005):                                                                  # around the leather panel of the head rest
        q = np.concatenate([side * (1, 1) + (0, shift), (side[::-1] + (0, shift)) * (1, -1)]); f = back_face(q[:, 0], q[:, 1]); e = 2e-3; dh, dy = ((back_face(q[:, 0] + u, q[:, 1] + v) - back_face(q[:, 0] - u, q[:, 1] - v)) / (2 * e) for u, v in ((e, 0), (0, e)))
        nrm = AHEAD - dh[:, None] * UP - dy[:, None] * np.array([0, 1, 0]); threads.append((back_point(q[:, 0], q[:, 1], f), nrm / np.linalg.norm(nrm, axis=1, keepdims=True)))
    return threads


# ---- hard parts
def slab(name, outline, y0, y1, material, radius=.008, turn=None, steps=4, spread=0):
    """A side outline (x, z) between two y with rounded edges. turn: places its points in space instead.
    spread: distance of points on the two large faces, which then get their light point by point."""
    o = np.asarray(outline, float); area = np.sum(o[:, 0] * np.roll(o[:, 1], -1) - np.roll(o[:, 0], -1) * o[:, 1]); o = o if area > 0 else o[::-1]; t = np.roll(o, -1, 0) - np.roll(o, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True); out = np.stack([t[:, 1], -t[:, 0]], 1); a = np.linspace(0, np.pi / 2, steps)
    rings = [(o - out * radius * (1 - np.sin(b)), y0 + radius * (1 - np.cos(b))) for b in a] + [(o - out * radius * (1 - np.sin(b)), y1 - radius * (1 - np.cos(b))) for b in a[::-1]]; m = len(o)
    n = np.concatenate([np.stack([out[:, 0] * np.sin(b), np.full(m, e * np.cos(b)), out[:, 1] * np.sin(b)], 1) for e, turns in ((-1, a), (1, a[::-1])) for b in turns])
    v = np.concatenate([np.stack([q[:, 0], np.full(m, y), q[:, 1]], 1) for q, y in rings]); v, n = (v, n) if turn is None else (turn(v), turn(n) - turn(0 * n)); f = [(i * m + j, (i + 1) * m + j, (i + 1) * m + (j + 1) % m, i * m + (j + 1) % m) for i in range(len(rings) - 1) for j in range(m)]
    if spread:
        for e, (q, h) in ((-1, rings[0]), (1, rings[-1])):
            w, g = fill(q, step=spread); f += (g[:, ::-e] + len(v)).tolist(); v = np.concatenate([v, np.stack([w[:, 0], np.full(len(w), h), w[:, 1]], 1)]); n = np.concatenate([n, np.tile([0., e, 0], (len(w), 1))])
    else:
        f = [tuple(range(m)), *f, tuple(range(len(v) - 1, len(v) - m - 1, -1))]
    made = kit.mesh(name, v.tolist(), f, material, smooth=True)
    c = np.cross(v[f[1][1]] - v[f[1][0]], v[f[1][2]] - v[f[1][1]])
    if c @ (n[f[1][0]] + n[f[1][2]]) < 0:
        made.data.flip_normals()
    made.data.normals_split_custom_set_from_vertices(n.tolist()); return made


def tube(name, path, radius, material, sides=8):
    p = np.asarray(path, float); d = np.gradient(p, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); u = np.cross(d, (.13, .31, .94)); u /= np.linalg.norm(u, axis=1, keepdims=True); w = np.cross(d, u); a = np.arange(sides) * 2 * np.pi / sides; n = len(p)
    v = (p[:, None] + radius * (u[:, None] * np.cos(a)[None, :, None] + w[:, None] * np.sin(a)[None, :, None])).reshape(-1, 3); return kit.mesh(name, v.tolist(), [(i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j) for i in range(n - 1) for j in range(sides)], material, smooth=True)


def side_boxes():
    y = s.DRIVER_Y; z = BOTTOM; outline = [(5.150, z - .004), (4.880, z - .002), (4.848, z + .030), (4.790, z + .125), (4.690, z + .165), (4.605, z + .110), (4.640, z - .040), (4.700, z - .130), (5.130, z - .135), (5.180, z - .110), (5.182, z - .030)]; o = rounded(outline, [.02, .015, .025, .03, .05, .05, .055, .035, .03, .025, .015], 5)
    made = [slab('box_right', o, y - .272, y - .205, 'in_black', .012, steps=3, spread=.045), slab('box_left', o, y + .205, y + .272, 'in_black', .012, steps=3, spread=.045), slab('box_middle', rounded([(5.170, z + .004), (4.66, z + .004), (4.70, z - .125), (5.170, z - .125)], .02, 4), y - .21, y + .21, 'in_black', .010, steps=2)]
    outer = y - .272
    for i, (x0, x1, z0, z1) in enumerate(((4.905, 4.926, -.060, -.018), (4.927, 4.948, -.060, -.018))):                    # two rockers, the lever plate, the slider
        made.append(slab(f'rocker{i}', rounded([(x0, z + z0), (x1, z + z0), (x1, z + z1), (x0, z + z1)], .004, 3), outer - .006, outer + .01, 'in_gloss', .003, steps=2))
    made.append(slab('lever', rounded([(4.968, z - .118), (5.030, z - .118), (5.030, z - .044), (4.968, z - .044)], .008, 4), outer - .016, outer + .01, 'in_gloss', .007))
    made.append(slab('slider', rounded([(5.072, z - .066), (5.126, z - .066), (5.126, z - .040), (5.072, z - .040)], .006, 4), outer - .010, outer + .01, 'in_gloss', .005, steps=3))
    for x in (4.873, 4.930):                                                                                                    # knobs with a white ring
        knob = [(.0140, -.002), (.0140, .003), (.0118, .003)]; kit.turned(f'seat_ring_{x}', (x, outer, z - .088), knob, 'in_light', 1, 20, axis=(0, -1, 0)); made.append(kit.turned(f'knob_{x}', (x, outer, z - .088), [(.0118, -.002), (.0118, .010), (.0100, .0125), (0, .0125)], 'in_gloss', 1, 20, axis=(0, -1, 0)))
    marks = [[(4.9115 + d, z - .034), (4.9195 + d, z - .034), (4.9195 + d, z - .028), (4.9115 + d, z - .028)] for d in (0, .022)] + [[(5.084 + .008 * i, z - .092), (5.090 + .008 * i, z - .092), (5.090 + .008 * i, z - .092 + .0022 * (5 - i)), (5.084 + .008 * i, z - .092 + .0022 * (5 - i))] for i in range(5)] + [[(4.984, z - .108), (5.012, z - .108), (5.012, z - .104), (4.984, z - .104)]]
    lift = [outer - .0066] * 2 + [outer - .0006] * 5 + [outer - .0166]; kit.mesh('seat_marks', [(x, l, h) for q, l in zip(marks, lift) for x, h in q], [(4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3) for i in range(len(marks))], 'in_light')
    # buckle on the right side of the cushion
    tilt = np.radians(14); at = np.array([4.838, y - .256, z + .02]); lean = lambda v: np.stack([at[0] + v[:, 0] * np.cos(tilt) - v[:, 2] * np.sin(tilt), at[1] + v[:, 1], at[2] + v[:, 0] * np.sin(tilt) + v[:, 2] * np.cos(tilt)], 1)
    made += [slab('stalk', rounded([(-.026, -.05), (.026, -.05), (.022, .075), (-.022, .075)], .008, 3), -.017, .017, 'in_black', .006, lean, 3), slab('buckle', rounded([(-.021, .06), (.021, .06), (.021, .128), (-.021, .128)], .006, 3), -.014, .014, 'in_black', .004, lean, 3)]
    slab('seat_button', rounded([(-.016, .118), (.016, .118), (.016, .1335), (-.016, .1335)], .003, 3), -.0105, .0105, 'in_red', .002, lean, 2)
    a = np.linspace(-np.pi / 2, np.pi / 2, 9); loop = np.stack([5.165 + .055 * np.cos(a) ** .6, y + .13 * np.sin(a), np.full(9, z - .035)], 1); made.append(tube('handle', np.concatenate([[loop[0] - (.05, 0, 0)], loop, [loop[-1] - (.05, 0, 0)]]), .007, 'in_black', 7))
    return made


def foot():
    y = s.DRIVER_Y; made = []; z = BOTTOM - .130; across = lambda v: np.stack([v[:, 0], v[:, 2], v[:, 1]], 1); plan = lambda x0, x1, w: rounded([(x0, y - w), (x1, y - w), (x1, y + w), (x0, y + w)], .035, 4)
    for i, (low, high, grow) in enumerate(((z - .018, z, .004), (z - .036, z - .014, -.004), (z - .052, z - .032, .002))):
        made.append(slab(f'bellow{i}', plan(4.695 - grow, 5.158 + grow, .235 + grow)[::-1], low, high, 'in_rubber', .008, across, 3))
    x0, x1 = s.SEAT_BASE; low, high, w = s.CAB_FLOOR, z - .045, .170; ring = lambda a, b, c, h: [(a, y - c, h), (b, y - c, h), (b, y + c, h), (a, y + c, h)]
    v = ring(x0 + .012, x1 - .012, w - .035, high) + ring(x0 + .006, x1 - .006, w - .020, low + .012) + ring(x0 - .004, x1 + .004, w, low + .008) + ring(x0 - .004, x1 + .004, w, low); f = [(0, 1, 2, 3)] + [(4 * i + j, 4 * i + 4 + j, 4 * i + 4 + (j + 1) % 4, 4 * i + (j + 1) % 4) for i in range(3) for j in range(4)]
    made.append(kit.bevel(kit.mesh('foot', v, f, 'in_black'), .003, 2))
    made += [kit.turned(f'bolt{i}{j}', (x, y + e * (w - .012), low + .008), [(.012, 0), (.012, .008), (.008, .013), (0, .014)], 'in_black', 1, 12, axis=(0, 0, 1)) for i, x in enumerate((x0 + .012, x1 - .012)) for j, e in enumerate((-1, 1))]
    return made


def armrests():
    """The left one is down, the right one is folded up along the back, as in most photos. a: along the arm, b: its thickness."""
    outline = rounded([(-.050, -.030), (.20, -.036), (.345, -.020), (.350, .012), (.330, .024), (-.040, .028)], [.024, .05, .014, .010, .012, .024], 5); y = s.DRIVER_Y; made = []
    for name, pivot, angle, y0, y1 in (('left', (.255, -.060), 2, .272, .328), ('right', (.115, -.045), 90 + 12 + 3, -.330, -.274)):
        at = back_point(pivot[0], 0, pivot[1]); c, q = np.cos(np.radians(angle)), np.sin(np.radians(angle)); place = lambda v: np.stack([at[0] + v[:, 0] * c - v[:, 2] * q, v[:, 1], at[2] + v[:, 0] * q + v[:, 2] * c], 1)
        made.append(slab(f'arm_{name}', outline, y + y0, y + y1, 'in_black', .011, place)); made.append(kit.turned(f'pivot_{name}', (at[0], y + (y0 + y1) / 2, at[2]), [(.021, -.075), (.021, 0)], 'in_black', 1, 16, axis=(0, 1 if name == 'left' else -1, 0)))
        if name == 'right':
            slab('seat_tag', rounded([(.262, -.018), (.318, -.013), (.318, .012), (.262, .012)], .003, 2), y + y0 - .0022, y + y0 + .004, 'in_yellow', .0015, place, 2)
    return made


def belt():
    """From the guide on the left shoulder down to the left hip, with the tongue hanging on it."""
    h = np.linspace(.615, -.02, 26); y = curve(h, [(-.02, .205), (.20, .200), (.40, .170), (.615, .160)]); d = np.max([back_face(h, y + e) for e in (-.023, 0, .023)], 0); far = d.copy()
    for _ in range(40):                                                                      # stretched over the bulges
        far = np.maximum(d, (np.roll(far, 1) + np.roll(far, -1)) / 2); far[0], far[-1] = d[0], d[-1]
    turn = curve(h, [(-.02, .35), (.40, .10), (.615, 0)]); half = .0235; edge = lambda e: back_point(h, y + e * half * np.cos(turn), far + .007 - e * half * np.sin(turn)); a, b = edge(-1), edge(1); k = np.arange(len(h) - 1); n = len(h)
    kit.mesh('seat_belt', np.concatenate([a, b, a - .0018 * AHEAD, b - .0018 * AHEAD]).tolist(), np.concatenate([np.stack([k, k + 1, k + n + 1, k + n], 1), np.stack([k + 2 * n, k + 3 * n, k + 3 * n + 1, k + 2 * n + 1], 1), np.stack([k, k + 2 * n, k + 2 * n + 1, k + 1], 1), np.stack([k + n, k + n + 1, k + 3 * n + 1, k + 3 * n], 1)]).tolist(), 'in_rubber', smooth=False)
    level = lambda h0, up: (lambda c: lambda v: c + v[:, :1] * np.array([[0, 1, 0]]) + v[:, 2:] * UP + v[:, 1:2] * AHEAD)(back_point(h0, np.interp(h0, h[::-1], y[::-1]), np.interp(h0, h[::-1], far[::-1]) + up)); o = lambda a, b, r: rounded([(-a, -b), (a, -b), (a, b), (-a, b)], r, 5)
    made = [slab('guide', o(.040, .021, .0195), -.004, .020, 'in_black', .009, level(.628, .004)), slab('grip', o(.030, .011, .006), .000, .013, 'in_black', .004, level(.500, .006), 3)]
    slab('seat_guide_slot', o(.025, .003, .0028), .010, .0208, 'in_deep', .001, level(.622, .004), 2); slab('seat_latch', o(.011, .022, .003), .004, .0070, 'in_chrome', .001, level(.470, .006), 2)
    return made


def build():
    stitches('seat_thread', cushion() + back())
    kit.join('seat_hard', side_boxes() + foot() + armrests() + belt())
