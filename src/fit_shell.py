"""Fits the table of shell.py to the outlines of the bus in the photos of measure.py.

Run: python3 fit_shell.py          (writes shell.json, and the improved cameras and points to photos.json and measured.json)
     python3 fit_shell.py free     (only prints what comes out if the length is not held at 12.30 m)
     python3 fit_shell.py calm     (only takes the waves out of the windscreen of the stored table; a new fit does it by itself)
     python3 fit_shell.py crown    (the same for the middle of the roof)
Run it after measure.py, and trace.py after it.

outlines.json holds pixels on the edge between the body and the background, about 12 apart and in order along the edge: only the body,
without the mirrors, the lamps on the roof and the air conditioner. The tops of the rear pillars are left out: they stand out of the
smooth surface (horn in parts/body.py).
"""
import json

import numpy as np

import measure
import shell
from shell import COLUMNS, HERE, LEVELS

OUTLINES = json.loads((HERE / 'outlines.json').read_text())


def outward(line):
    """The points of an outline and their unit normals pointing out of the bus."""
    p = np.array(line)
    d = np.gradient(p, axis=0); n = np.stack([d[:, 1], -d[:, 0]], 1); n /= np.linalg.norm(n, axis=1, keepdims=True)
    return p, n * np.sign(((p - (600, 420)) * n).sum(1))[:, None]       # the bus covers the middle of every photo


# First guess, one row for each of shell.LEVELS
z = [.355, .50, .70, .90, 1.15, 1.45, 1.80, 2.20, 2.60, 2.95, 3.20, 3.385, 3.505, 3.580, 3.622, 3.648, 3.683, 3.704, 3.71]
w = [1.268, 1.275, 1.275, 1.275, 1.275, 1.273, 1.270, 1.264, 1.254, 1.238, 1.217, 1.182, 1.14, 1.08, 1.00, .84, .55, .26, .0]
xf = [6.13, 6.15, 6.15, 6.14, 6.13, 6.11, 6.07, 6.01, 5.92, 5.80, 5.66, 5.50, 5.32, 5.12, 4.95, 4.80, 4.70, 4.65, 4.60]
xr = [-6.140, -6.145, -6.15, -6.15, -6.15, -6.15, -6.15, -6.148, -6.140, -6.131, -6.118, -6.098, -6.065, -5.98, -5.86, -5.74, -5.60, -5.50, -5.45]
n = len(LEVELS)
GUESS = np.stack([z, w, xf, np.full(n, .18), np.full(n, .25), np.full(n, .25), xr, np.full(n, .13), np.full(n, .23), np.full(n, .22)], 1)
# How far a value may be from the guess, and how much it may bend from level to level (m per m²)
LOOSE = np.array([0, .004, .30, .06, .06, .05, .30, .06, .06, .05])
BEND = np.array([.10, .10, .60, .15, .15, .10, .60, .15, .15, .10]) * np.interp(LEVELS[1:-1], [2.4, 3.1], [.2, 1])[:, None]   # walls stay calm: paint shows every wave
SIGMA = np.repeat(LOOSE[None], n, 0)
SIGMA[11:13, 0] = .015              # the roof edge; above it the height is only guessed: a plain crown up to 3.71 m
SIGMA[12:, 1] = 1e-6
# The rear is steep and plain and turns into the roof within 30 cm. Its columns bend evenly; only small, calm changes are fitted.
GUESS[:, 7] = np.interp(LEVELS, [.5, 1.15, 1.8, 2.6, 3.3, 3.5, 3.7], [.168, .152, .128, .112, .112, .125, .14])
GUESS[:, 8] = np.interp(LEVELS, [1.0, 2.6, 3.2, 3.5, 3.7], [.255, .215, .195, .15, .14])
GUESS[:, 9] = np.interp(LEVELS, [.9, 2.2, 3.7], [.230, .210, .200])
SIGMA[:11, 6] = .003; SIGMA[11:, 6] = .04; SIGMA[:11, 7:] = .003; SIGMA[11:, 7:] = .010; BEND[:, 6:] = np.where(LEVELS[1:-1] < 3.2, .03, .20)[:, None]
BASE = GUESS * np.repeat([0, 1], [6, 4])          # at the rear the bend is counted from the guess
SIGMA[1:7, 1] = .003                # the specified width
END = 6.15                          # the specified length, half of it
SKIP = ('mirror', 'ac_', 'ground', 'hub', 'plate', 'handle', 'roof_lamp', 'window_corner', 'rear_emblem')   # not on the surface
POINT_SIGMA = .012
# Both side photos show the whole picture, with a focal length of about 900 pixels; the others are cropped
FOCAL_SIGMA = np.array([20 if k in ('LS', 'RS') else 300 for k in measure.PHOTOS])


def surface(table, fine=3):
    """Points on the left half, (rows, columns, 3)."""
    t = np.unique(np.concatenate([np.linspace(a, b, fine + 1) for a, b in zip(LEVELS[:-1], LEVELS[1:])]))
    z, w, xf, sf, cxf, cyf, xr, sr, cxr, cyr = (shell.spline_matrix(LEVELS, t) @ table).T
    w = np.maximum(w, 0)
    df, yf = shell.half_end(xf, sf, cxf, cyf, w, shell.ROUND_F, 14, 22)
    dr, yr = shell.half_end(xr, sr, cxr, cyr, w, shell.ROUND_R, 14, 22)
    side = np.linspace(shell.X_FRONT, shell.X_REAR, 40)
    x = np.concatenate([xf[:, None] - df, np.repeat(side[None], len(t), 0), (xr[:, None] + dr)[:, ::-1]], 1)
    y = np.concatenate([yf, np.repeat(w[:, None], 40, 1), yr[:, ::-1]], 1)
    return np.stack([x, y, np.repeat(z[:, None], x.shape[1], 1)], 2)


def fit(steps=40, held=True, verbose=True):
    """Shape, cameras and measured points together. With held=False the length of the bus is left free."""
    limit = np.array([END, END])
    photos = json.loads((HERE / 'photos.json').read_text()); keys = list(measure.PHOTOS)
    cams = np.array([[photos[k]['focal_px'], *photos[k]['position'], *photos[k]['yaw_pitch_roll']] for k in keys])
    names, prior, spread, obs = measure.observations()
    if not held:
        spread[names.index('front_plate_low'), 0] = spread[names.index('front_emblem'), 0] = .3
        limit[0] = 9
    found = json.loads((HERE / 'measured.json').read_text()); pts = np.array([found[name] for name in names])
    ci = np.array([keys.index(o[0]) for o in obs]); pi = np.array([o[1] for o in obs])
    flip = np.array([[1, o[2], 1] for o in obs]); uv = np.array([o[3:5] for o in obs]); su = np.array([o[5] for o in obs])
    on = np.array([i for i, name in enumerate(names) if not any(s in name for s in SKIP)]); half = np.where(pts[on, 1] < -.01, -1, 1)[:, None] ** np.array([0, 1, 0])
    marks = [tuple(np.concatenate(a) for a in zip(*(outward(l) for l in OUTLINES[k]))) for k in keys]
    mark_p, mark_n = (np.concatenate([m[i] for m in marks]) for i in (0, 1))
    mark_cam = np.concatenate([np.full(len(m[0]), i) for i, m in enumerate(marks)])
    second = np.zeros((n - 2, n))
    for i in range(1, n - 1):
        a, b = LEVELS[i] - LEVELS[i - 1], LEVELS[i + 1] - LEVELS[i]
        second[i - 1, i - 1:i + 2] = np.array([1 / a, -1 / a - 1 / b, 1 / b]) * 2 / (a + b) * np.sqrt((a + b) / 2)
    free = np.flatnonzero(SIGMA.ravel() > 1e-5)

    def to_table(v):
        table = GUESS.copy().ravel(); table[free] = v
        return table.reshape(GUESS.shape)

    def project(cams, index, p):
        out = np.empty((len(p), 2))
        for i in range(len(keys)):
            m = index == i
            out[m] = measure.project(cams[i], p[m])
        return out

    def pick(cams, pts, g):
        """For each mark the place on the surface that makes the outline there; for each measured point the nearest place."""
        both = np.concatenate([g.reshape(-1, 3), g.reshape(-1, 3) * (1, -1, 1)]); chosen = np.empty(len(mark_p), int)
        for i in range(len(keys)):
            m = np.flatnonzero(mark_cam == i); q = measure.project(cams[i], both)
            dx, dy = q[None, :, 0] - mark_p[m, None, 0], q[None, :, 1] - mark_p[m, None, 1]; nx, ny = mark_n[m, None, 0], mark_n[m, None, 1]
            chosen[m] = (dx * nx + dy * ny - ((dx * ny - dy * nx) / 22) ** 4).argmax(1)     # only the surface next to the mark counts
        near = np.linalg.norm((pts[on] * half)[:, None] - g.reshape(1, -1, 3), axis=2).argmin(1)
        r, c = np.unravel_index(near, g.shape[:2]); r = np.clip(r, 1, g.shape[0] - 2); c0, c1 = np.maximum(c - 1, 0), np.minimum(c + 1, g.shape[1] - 1)
        nrm = np.cross(g[r, c1] - g[r, c0], g[r + 1, c] - g[r - 1, c])
        side = np.where(chosen < g[..., 0].size, 1, -1)[:, None] ** np.array([0, 1, 0])
        return chosen % g[..., 0].size, side, r * g.shape[1] + c, nrm / np.linalg.norm(nrm, axis=1, keepdims=True)

    read = lambda cams, pts: ((project(cams, ci, pts[pi] * flip) - uv) / su[:, None]).ravel()
    line = lambda cams, g, k: ((project(cams, mark_cam, g[k[0]] * k[1]) - mark_p) * mark_n).sum(1)
    touch = lambda pts, g, k: ((pts[on] * half - g[k[2]]) * k[3]).sum(1) / POINT_SIGMA
    over = lambda table: (np.maximum(0, np.abs(table[:, [2, 6]]) - limit) / .001).ravel()       # beyond the end of the bus
    soft = lambda e: np.sqrt(1 / (1 + (e / 2.5) ** 2))        # far-off readings lose weight
    v = GUESS.ravel()[free].copy(); nc, np3 = cams.size, pts.size
    for it in range(steps):
        g3 = surface(to_table(v)); k = pick(cams, pts, g3); g = g3.reshape(-1, 3); table = to_table(v)
        a, b, c = read(cams, pts), line(cams, g, k), touch(pts, g, k)
        wa, wb, wc = np.repeat(soft(np.linalg.norm(a.reshape(-1, 2), axis=1)), 2), soft(b), soft(c)
        r = np.concatenate([a * wa, b * wb, c * wc, ((pts - prior) / spread).ravel(), (cams[:, 0] - 900) / FOCAL_SIGMA, over(table), (second @ (table - BASE) / BEND / 4).ravel(), (v - GUESS.ravel()[free]) / SIGMA.ravel()[free] * .5])
        na, nb, nd = len(a), len(a) + len(b), len(a) + len(b) + len(c)
        J = np.zeros((len(r), nc + np3 + len(v))); h = 1e-5
        for j in range(7):
            moved = cams.copy(); moved[:, j] += h
            da, db = (read(moved, pts) - a) / h * wa, (line(moved, g, k) - b) / h * wb
            J[np.arange(na), np.repeat(ci, 2) * 7 + j] = da; J[na + np.arange(len(b)), mark_cam * 7 + j] = db
        for j in range(3):
            moved = pts.copy(); moved[:, j] += h
            J[np.arange(na), nc + np.repeat(pi, 2) * 3 + j] = (read(cams, moved) - a) / h * wa
            J[nb + np.arange(len(on)), nc + on * 3 + j] = (touch(moved, g, k) - c) / h * wc
        J[nd + np.arange(np3), nc + np.arange(np3)] = 1 / spread.ravel()
        J[nd + np3 + np.arange(len(keys)), np.arange(len(keys)) * 7] = 1 / FOCAL_SIGMA
        no = nd + np3 + len(keys); ne = no + 2 * n; h = 1e-4
        for j in range(len(v)):
            t2 = to_table(v + h * (np.arange(len(v)) == j)); g2 = surface(t2).reshape(-1, 3); col = nc + np3 + j
            J[na:nb, col] = (line(cams, g2, k) - b) / h * wb; J[nb:nd, col] = (touch(pts, g2, k) - c) / h * wc
            J[no:ne, col] = (over(t2) - over(table)) / h
            J[ne:ne + second.shape[0] * len(COLUMNS), col] = (second @ (t2 - table) / BEND / 4).ravel() / h
        J[len(r) - len(v) + np.arange(len(v)), nc + np3 + np.arange(len(v))] = .5 / SIGMA.ravel()[free]
        A = J.T @ J
        d = -np.linalg.solve(A + 1e-3 * .5 ** it * np.diag(np.diag(A)) + 1e-9 * np.eye(len(A)), J.T @ r)
        dv = d[nc + np3:]; d *= min(1, .1 / np.abs(dv).max())
        cams = cams + d[:nc].reshape(cams.shape); pts = pts + d[nc:nc + np3].reshape(pts.shape); v = v + d[nc + np3:]
        if np.abs(d[nc:]).max() < 5e-4:
            break
    else:
        print(f'Not finished: the fit was still moving after {steps} steps')
    table = to_table(v); g3 = surface(table); k = pick(cams, pts, g3); g = g3.reshape(-1, 3)
    px = line(cams, g, k); pt = touch(pts, g, k) * POINT_SIGMA; rd = np.linalg.norm(read(cams, pts).reshape(-1, 2), axis=1)
    if verbose:
        print(f'{it + 1} steps; front end at X {table[:, 2].max():.3f}, rear end at X {table[:, 6].min():.3f}')
        for i, key in enumerate(keys):
            e = px[mark_cam == i]
            print(f'{key:3} outline: median {np.median(np.abs(e)):.1f} px, 90% within {np.quantile(np.abs(e), .9):.1f}, mean {e.mean():+.1f};  points: median {np.median(rd[ci == i]):.1f} px;  f={cams[i][0]:.0f} at {cams[i][1:4].round(2)}')
        print(f'measured points to the surface: median {np.median(np.abs(pt)) * 1000:.0f} mm, 90% within {np.quantile(np.abs(pt), .9) * 1000:.0f} mm')
    return table, dict(zip(keys, cams)), dict(zip(names, pts))


def calm(table):
    """Takes waves of a few millimetres out of the windscreen: the lamps reflected in it show each of them. Moves the levels as little as it can."""
    rows = np.flatnonzero((LEVELS > 1.1) & (LEVELS < 3.3)); t = np.arange(1.15, 3.20, .025); M = shell.spline_matrix(LEVELS, t); table = table.copy()
    for name in ('xf', 'sagf', 'cxf', 'cyf'):
        c = COLUMNS.index(name); change = np.diff(np.eye(len(t)), 3, axis=0) @ M / .025 ** 3                    # how fast the bend changes
        A = np.concatenate([change[:, rows] * .0015, np.eye(len(rows))]); b = np.concatenate([-change @ table[:, c] * .0015, np.zeros(len(rows))])
        move = np.linalg.lstsq(A, b, rcond=None)[0]; table[rows, c] += move
        print(f'calm {name}: moved by', (move * 1000).round(1).tolist(), 'mm')
    return table


def crown(table):
    """The roof rises evenly to its middle. No photo shows it, and the fit leaves a bump at its front and rear edge."""
    table = table.copy(); edge, top = 14, len(LEVELS) - 1; z = table[:, 0]; rise = 1 - np.sqrt((z[top] - z[edge:]) / (z[top] - z[edge]))
    for end, length in (('f', -.56), ('r', .60)):
        x, *corner = (COLUMNS.index(name + end) for name in ('x', 'sag', 'cx')); table[edge:, x] = table[edge, x] + length * rise
        table[edge:, corner] = table[edge, corner] * (1 - .8 * rise[:, None])      # the round corners must end before the straight sides begin, or the surface folds
    return table


def write(table):
    rows = ',\n  '.join(json.dumps([round(float(x), 4) for x in row]) for row in table)
    (HERE / 'shell.json').write_text(f'{{"columns": {json.dumps(COLUMNS)}, "table": [\n  {rows}\n]}}\n')


if __name__ == '__main__':
    import sys
    if 'calm' in sys.argv:                                   # only this last step, on the table that is there
        write(calm(shell.load())); sys.exit()
    if 'crown' in sys.argv:                                  # the same for the roof
        write(crown(shell.load())); sys.exit()
    held = 'free' not in sys.argv
    table, cams, pts = fit(held=held)
    print('t     ' + ''.join(f'{c:>8}' for c in COLUMNS))
    for t, row in zip(LEVELS, table):
        print(f'{t:5.2f} ' + ''.join(f'{x:8.3f}' for x in row))
    if held:
        photos = json.loads((HERE / 'photos.json').read_text())
        for k, c in cams.items():
            photos[k].update(focal_px=round(c[0], 1), position=[round(x, 3) for x in c[1:4]], yaw_pitch_roll=[round(x, 5) for x in c[4:7]])
        (HERE / 'photos.json').write_text(json.dumps(photos, indent=1))
        (HERE / 'measured.json').write_text(json.dumps({k: [round(x, 3) for x in p] for k, p in pts.items()}, indent=1))
        write(crown(calm(table)))
