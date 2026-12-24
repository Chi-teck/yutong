"""The 53 passenger seats. One seat is a grid of points, made once and put in every place. Shapes from photos, taken from the front and from behind.

Seat axes: x to the front from the foot of the back, y across from the middle of the seat, plus is the side of the aisle, z up from SEAT_Z. Seen through the windows: the upper half of the backs."""
import numpy as np

import kit
from driver_seat import curve, grid_normals
from fabric import SEAT_TILE
from lines import rounded

PODIUM, SEAT_Z = 1.62, 2.03                          # floor below the seats, top of the cushion
LEAN = .16
UP, AHEAD = np.array([-np.sin(LEAN), 0, np.cos(LEAN)]), np.array([np.cos(LEAN), 0, np.sin(LEAN)])
HIGH = .79                                           # length of the back
INNER, OUTER = .455, .905                            # middle of the seats at the aisle and at the window
LAST = -5.50                                         # foot of the back of the last row, five seats wide
LEFT = LAST + .7046 * np.arange(1, 14)               # 13 rows on the left, 6 + 5 on the right with the middle door between them
RIGHT = np.concatenate([LAST + .77 * np.arange(1, 6), .02 + .70 * np.arange(6)])

# all along the back: h from its foot upwards
WIDE = [(-.03, .205), (.10, .215), (.32, .219), (.46, .213), (.55, .219), (.66, .226), (.73, .222), (HIGH, .196)]
SEAM = [(-.03, .125), (.32, .135), (.49, .148), (.53, .136), (.575, .108), (HIGH, .120)]            # edge of the fabric, higher up of the blue panel
FACE = [(-.03, 0), (.15, .034), (.35, .014), (.50, .010), (.60, .026), (.70, .020), (HIGH, -.012)]
CREST = [(-.03, .030), (.10, .042), (.30, .036), (.46, .018), (.56, .030), (.68, .062), (.75, .052), (HIGH, .022)]      # the sides stand out, at the head like wings
THICK = [(-.03, .110), (.30, .100), (.55, .088), (.70, .078), (HIGH, .058)]
BAND, BLUE = .495, .575                              # the leather band between the fabric and the blue panel


def side_of_back(h, k=1.0):
    """Half a section of the back at the height h, from the middle of its front around the edge to the middle of its rear: y and d (out to the front)."""
    w, c, f, crest, t = (float(curve(h, line)) for line in (WIDE, SEAM, FACE, CREST, THICK)); a = np.array([.10, .30, .55, .80, 1])
    y = np.concatenate([[0, .5 * c, c], c + (w - c) * a, w * np.array([1.0, .95, .62, 0])]); d = np.concatenate([[f, f, f - .003], f + crest * np.array([.30, .78, 1, .72, .12]) - np.array([0, 0, 0, .006, .020]), -t * np.array([.50, .90, 1.04, 1.10])])
    middle = (f - t) / 2; return y * (.9 + .1 * k), middle + (d - middle) * k


def back(aisle=False):
    """aisle: with a dent and an opening for the grip."""
    h = np.array([-.03, .08, .20, .32, .42, BAND - .004, BAND + .004, .535, BLUE - .004, BLUE + .004, .62, .665, .705, .735, .755, .771, .783, .789, HIGH]); k = np.concatenate([np.ones(len(h) - 5), [.97, .87, .66, .38, 0]]); rows = []
    for i, (h0, k0) in enumerate(zip(h, k)):
        y, d = side_of_back(h0, k0); m = len(y); c = float(curve(h0, SEAM)); up = np.full(m, h0)
        up -= .016 * np.clip(1 - (y / c) ** 2, 0, 1) * (np.arange(m) < 3) * np.exp(-((h0 - .54) / .07) ** 2)             # seams hang down in the middle
        up += .016 * np.clip((h0 - .60) / .15, 0, 1) * np.array([0, 0, .1, .4, .8, 1, .9, .7, .6, .5, .2, 0])                # the wings end a little higher
        if i in (5, 6, 8, 9):
            d[:3] -= .002
        rows.append(up[:, None] * UP + d[:, None] * AHEAD + np.stack([0 * y, y, 0 * y], 1))
    half = np.array(rows); p = np.concatenate([half[:, :0:-1] * (1, -1, 1), half], 1); m = half.shape[1] - 1; at, i = (h[1:] + h[:-1]) / 2, np.abs(np.arange(2 * m) + .5 - m)
    middle = (i < 2)[None] & np.ones((len(at), 1), bool); what = np.where(middle & (at < BAND)[:, None], 'in_seat', np.where(middle & (at > BLUE)[:, None], 'in_seat_blue', 'in_hide'))
    if aisle:                                        # dented and open behind the grip, so that its hollows can be deep; only on the side of the aisle
        p[8:12, m + 8] -= (0, .016, 0); p[8:12, m + 9] += .024 * AHEAD - (0, .022, 0); p[12, m + 8] -= (0, .012, 0); what[9:11, m + 8:m + 10] = ''
    return grid(p, what, np.stack([p[..., 1], np.repeat(h[:, None], p.shape[1], 1)], 2), lambda n: n[8, m, 0])


def cushion():
    x = np.array([-.02, .12, .26, .37, .425, .455, .468, .462, .41]); z = np.array([-.012, 0, .002, .002, -.006, -.026, -.060, -.105, -.130]); rows = []
    for x0, z0 in zip(x, z):
        w = .221 - .010 * max(x0, 0) / .46; c = .130 + .010 * x0; y = np.concatenate([[0, .5 * c, c], c + (w - c) * np.array([.12, .45, .80, 1]), [w, w - .006]]); q = np.array([0, 0, -.003, .004, .014, .008, -.016, -.060, -.118])
        rows.append(np.stack([np.full(len(y), x0), y, np.maximum(z0 + q * (1 if z0 > -.05 else .4), -.132)], 1))
    half = np.array(rows); p = np.concatenate([half[:, :0:-1] * (1, -1, 1), half], 1); m = half.shape[1] - 1; i = np.abs(np.arange(2 * m) + .5 - m); what = np.where((i < 2)[None] & (np.arange(len(x) - 1) < 4)[:, None], 'in_seat', 'in_hide')
    return grid(p, what, p[..., [1, 0]], lambda n: n[2, m, 2])


def grid(p, what, uv, front):
    """Pieces of a grid of points (rows, columns, 3), open where what is empty: material, points, triangles, normals, places in the fabric. front(normals) must be positive."""
    r, c, _ = p.shape; n = grid_normals(p); flip = front(n) < 0; n = -n if flip else n; n[~np.isfinite(n).all(2) | (np.linalg.norm(n, axis=2) < .5)] = UP; out = []
    i, j = np.meshgrid(np.arange(r - 1), np.arange(c - 1), indexing='ij'); q = lambda a, b: (i + a) * c + j + b; a, b = np.stack([q(0, 0), q(0, 1), q(1, 1)], 2), np.stack([q(0, 0), q(1, 1), q(1, 0)], 2)
    at = (r // 2, c // 2); t = a[at]; turn = np.cross(p.reshape(-1, 3)[t[1]] - p.reshape(-1, 3)[t[0]], p.reshape(-1, 3)[t[2]] - p.reshape(-1, 3)[t[0]]) @ n[at]
    for material in sorted(set(what.ravel()) - {''}):
        f = np.concatenate([a[what == material], b[what == material]]); f = f if turn > 0 else f[:, ::-1]; used, f = np.unique(f, return_inverse=True)
        out.append((material, p.reshape(-1, 3)[used], f.reshape(-1, 3), n.reshape(-1, 3)[used], uv.reshape(-1, 2)[used] / SEAT_TILE))
    return out


def block(material, outline, y):
    """A side outline [(x, z), ...], turning to the left when seen from the right side of the bus, stretched from y[0] to y[1], with sharp edges."""
    o = np.array(outline, float); o = o if np.sum(o[:, 0] * np.roll(o[:, 1], -1) - np.roll(o[:, 0], -1) * o[:, 1]) > 0 else o[::-1]; m = len(o); at = lambda q, y0: np.stack([q[:, 0], np.full(len(q), y0), q[:, 1]], 1); v, f, n = [], [], []
    for y0, sign in ((y[0], -1), (y[1], 1)):
        k = sum(map(len, v)); v.append(at(o, y0)); n.append(np.tile([0, sign, 0], (m, 1))); f += [(k, k + i, k + i + 1)[::-sign] for i in range(1, m - 1)]
    for a, b in zip(o, np.roll(o, -1, 0)):
        k = sum(map(len, v)); q = np.array([a, b]); v.append(np.concatenate([at(q, y[0]), at(q, y[1])])); d = b - a; n.append(np.tile([d[1], 0, -d[0]] / np.hypot(*d), (4, 1))); f += [(k, k + 3, k + 1), (k, k + 2, k + 3)]
    v = np.concatenate(v); return material, v, np.array(f), np.concatenate(n), np.zeros((len(v), 2))


def around(h, a, out):
    """A place on the outside of the back: at the height h, a metres along the section from its rear edge (plus towards the middle of the rear, minus around the side to the front), out metres above it."""
    y, d = side_of_back(h); q = np.stack([y, d], 1)[6:]; run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))]); at = run[3] + a; on = lambda v: np.array([np.interp(v, run, c) for c in q.T])
    t = on(at + .012) - on(at - .012); n = np.array([-t[1], t[0]]) / np.hypot(*t); y, d = on(at) + n * out; return h * UP + d * AHEAD + (0, y, 0)


def handle():
    """The light grip at the upper corner of the back, next to the aisle: a frame around two hollows, a deep one behind and a flat one at the side, and between them the round bar to hold on to."""
    made = []
    #      across: 0 at the front edge, 1 at the bar, 2 at the inner edge; the height out of the back for the frame above and below, and in between
    across = [(0, -.004, -.004), (.02, .007, .007), (.10, .009, .009), (.17, .008, -.002), (.50, .008, -.007), (.80, .009, -.001), (.90, .012, .011), (1.0, .013, .015), (1.10, .012, .011), (1.17, .010, -.017), (1.40, .008, -.014), (1.68, .007, -.004), (1.84, .007, .003), (1.90, .008, .008), (1.97, .006, .006), (2, -.005, -.005)]
    along = [(0, None), (.03, 0), (.10, 0), (.21, 1), (.48, 1), (.84, .75), (.90, 0), (.965, 0), (1, None)]
    for v, deep in along:
        row = []
        for u, frame, hollow in across:
            inner = .056 + .058 * min(v / .85, 1); a = -.079 * (1 - u) if u < 1 else inner * (u - 1); low = .528 + .34 * max(a - .020, 0) + .20 * max(-a - .040, 0); high = .712 - .42 * max(a - .004, 0) + .42 * max(-a - .006, 0)
            row.append(around(low + (high - low) * v, a, -.005 if deep is None else frame + (hollow - frame) * deep))
        made.append(row)
    p = np.array(made); what = np.full((len(along) - 1, len(across) - 1), 'in_grip', '<U12'); what[3:5, 3:5] = what[3:5, 9:12] = 'in_grey'; return grid(p, what, p[..., :2], lambda n: n[4, 7, 1])


def plate(material, outline, y, round):
    """A flat piece with a soft edge towards the aisle: the outline [(x, z), ...] in the plane across the bus, from y[0] to y[1]."""
    o = np.array(outline, float); o = o if np.sum(o[:, 0] * np.roll(o[:, 1], -1) - np.roll(o[:, 0], -1) * o[:, 1]) > 0 else o[::-1]; m = len(o); t = np.roll(o, -1, 0) - np.roll(o, 1, 0); out = np.stack([t[:, 1], -t[:, 0]], 1) / np.hypot(*t.T)[:, None]; v, n, f = [], [], []
    for turn, at in ((0, y[0]), (0, y[1] - round), (45, y[1] - .3 * round), (90, y[1])):
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn)); q = o - out * round * (1 - c); v.append(np.stack([q[:, 0], np.full(m, at), q[:, 1]], 1)); n.append(np.stack([out[:, 0] * c, np.full(m, s), out[:, 1] * c], 1))
    i = np.arange(m); j = (i + 1) % m
    for k in range(0, 3 * m, m):
        f += [np.stack([i + k, i + k + m, j + k + m], 1), np.stack([i + k, j + k + m, j + k], 1)]
    i = np.arange(1, m - 1); f.append(np.stack([0 * i, i + 1, i], 1) + 3 * m); v = np.concatenate(v); return material, v, np.concatenate(f), np.concatenate(n), np.zeros((len(v), 2))


def armrest():
    """The padded arm, round at the front."""
    w = np.radians([-90, -52, -20, 0, 20, 45, 70, 90, 110, 135, 160, 180, 200, 232, 270]); f = lambda q: np.sign(q) * np.abs(q) ** .55; ring = np.stack([.0230 * f(np.cos(w)), .0300 * f(np.sin(w))], 1)
    p = np.array([[(x, .2250 + a * k, .2210 - .028 * (x + .06) + b * k) for a, b in ring] for x, k in ((-.060, .90), (.0, 1), (.15, 1), (.275, 1), (.305, .93), (.322, .74), (.330, .42), (.332, .02))])
    return grid(p, np.full((7, 14), 'in_hide', '<U12'), p[..., :2], lambda n: n[2, 7, 2])


def put(pieces, name, places):
    """pieces: as from grid(); places: (x, y, sign) for every copy, sign -1 mirrors it. One object for each material."""
    for material in sorted({p[0] for p in pieces}):
        v, f, n, uv = [], [], [], []; k = 0
        for _, p, t, m, q in (e for e in pieces if e[0] == material):
            for x, y, sign in places:
                turn = np.array([1, sign, 1]); v.append(p * turn + (x, y, SEAT_Z)); n.append(m * turn); f.append((t if sign > 0 else t[:, ::-1]) + k); uv.append(q); k += len(p)
        o = kit.mesh(f'{name}_{material[3:]}', np.concatenate(v).tolist(), np.concatenate(f).tolist(), material, smooth=True); o.data.normals_split_custom_set_from_vertices(np.concatenate(n).tolist())
        if material == 'in_seat':
            kit.uvs(o, np.concatenate(uv))


def build():
    last = [(LAST, y, 1) for y in (-2 * .452, -.452, 0, .452, 2 * .452)]; aisle = [(x, INNER, -1) for x in LEFT] + [(x, -INNER, 1) for x in RIGHT]; window = [(x, OUTER, -1) for x in LEFT] + [(x, -OUTER, 1) for x in RIGHT]
    put(back() + cushion(), 'seat', last + window); put(back(True) + cushion(), 'seat', aisle)
    low = PODIUM - SEAT_Z; arm = [plate('in_grip', rounded([(-.07, -.02), (.02, -.07), (.24, -.07), (.24, .015), (.06, .05), (.0, .20), (-.07, .20)], [.03, .04, .042, .042, .05, .02, .02], 4), (.222, .243), .005), plate('in_grey', rounded([(-.085, .150), (.285, .140), (.285, .238), (-.085, .250)], [.046, .046, .046, .046], 5), (.243, .262), .008),
                                  block('in_grip', [(.05, low), (.30, low), (.27, -.11), (.08, -.11)], (.195, .222)), block('in_red', [(.02, .0), (.055, .0), (.06, .045), (.03, .05)], (.190, .212))]
    put(handle() + armrest() + arm, 'seat_aisle', aisle); put([block('in_black', [(.0, -.19), (.42, -.19), (.42, -.12), (.0, -.12)], (-.20, .20))], 'seat_frame', last + aisle + window)
