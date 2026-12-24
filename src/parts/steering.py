"""The steering wheel with its column, the two stalks, the ignition lock and the three pedals. Shapes read from photos.

Places on the wheel are (a, b, h): metres to the right and up for the driver who looks at it, and towards the driver; 0 is the middle of the rim."""
import numpy as np

import cabart
import kit
import sizes as s
from skin import banded, distance, ramp

TILT = np.radians(s.STEERING_TILT)
AXES = np.array([(0, -1, 0), (np.cos(TILT), 0, np.sin(TILT)), (-np.sin(TILT), 0, np.cos(TILT))])      # the directions of a, b and h
OUT = -AXES[2]                                        # along the column, away from the driver
TUBE = .0160                                          # half the thickness of the rim
RING = s.STEERING_RADIUS - TUBE
wheel = lambda p: np.asarray(p, float) @ AXES + s.STEERING_WHEEL
turn = lambda degrees, r=RING: np.stack([r * np.cos(np.radians(degrees)), r * np.sin(np.radians(degrees))], -1)
mirrored = lambda p: [((-a, b), r) for (a, b), r in p][::-1]


def outline(corners, n=5):
    """A closed outline from ((a, b), radius of the corner); radius 0 keeps the point."""
    out = []; p = [np.array(c, float) for c, _ in corners]
    for i, (_, r) in enumerate(corners):
        if not r:
            out.append(p[i][None]); continue
        u, v = p[i - 1] - p[i], p[(i + 1) % len(p)] - p[i]; k = np.linspace(0, 1, n)[:, None]
        out.append(p[i] + u / np.linalg.norm(u) * r * (1 - k) ** 2 + v / np.linalg.norm(v) * r * k ** 2)
    return np.concatenate(out)


arc = lambda a, b, r=RING - .002, n=11: [(tuple(p), 0) for p in turn(np.linspace(a, b, n), r)]


def slab(name, edge, holes, front, back, material, round=.004, step=.025, closed=False):
    """A flat piece on the wheel with rounded edges. front: its height as a function of (a, b); its sides go down to back. closed: with a rear side."""
    rows = [0, .25 * round, round]; v, f = banded(edge, rows, [(h, rows) for h in holes], True, step); loops, start = [], 0
    for o in (edge, *holes):
        loops.append(np.arange(len(o)) + start); start += len(o) * len(rows)
    away = np.min([distance(np.concatenate([o, o[:1]]), *v.T) for o in (edge, *holes)], 0); k = np.clip(1 - away / round, 0, 1)
    p = np.column_stack([v, front(*v.T) - round * (1 - np.sqrt(1 - k * k))]); points, faces, count = [p], [tuple(t) for t in f.tolist()], len(p)
    if closed:
        points.append(np.column_stack([v, np.full(len(v), back)])); faces += [tuple(t + count)[::-1] for t in f]; low = [l + count for l in loops]; count *= 2
    else:
        low = []
        for l in loops:
            low.append(np.arange(len(l)) + count); points.append(np.column_stack([v[l], np.full(len(l), back)])); count += len(l)
    for i, (l, m) in enumerate(zip(loops, low)):
        for j in range(len(l)):
            faces.append((l[j], m[j], m[(j + 1) % len(l)], l[(j + 1) % len(l)]) if i == 0 else (l[(j + 1) % len(l)], m[(j + 1) % len(l)], m[j], l[j]))
    p = np.concatenate(points); _, first, same = np.unique(np.round(p / 1e-5).astype(int), axis=0, return_index=True, return_inverse=True); same = same.ravel()
    faces = [t for t in (tuple(dict.fromkeys(int(same[i]) for i in q)) for q in faces) if len(t) > 2]
    return kit.sharp(kit.mesh(name, wheel(p[first]).tolist(), faces, material, smooth=True), 42)


def tube(name, path, radii, material, sides=14, squash=None, side=None, angle=50):
    """A round bar along places in space; radii: one for each place. squash: how much thinner it is in the direction square to side."""
    p = np.asarray(path, float); d = np.gradient(p, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); u = np.cross(d, side if side is not None else ((0, 0, 1.) if abs(d[0][2]) < .9 else (0, 1., 0)))
    u /= np.linalg.norm(u, axis=1, keepdims=True); w = np.cross(d, u); a = np.arange(sides) * 2 * np.pi / sides; r = np.broadcast_to(radii, len(p))[:, None, None]
    v = p[:, None] + r * (u[:, None] * np.cos(a)[None, :, None] * (squash or 1) + w[:, None] * np.sin(a)[None, :, None]); n = len(p); q = lambda i, j: i * sides + j % sides
    f = [(q(i, j), q(i, j + 1), q(i + 1, j + 1), q(i + 1, j)) for i in range(n - 1) for j in range(sides)] + [tuple(range(sides))[::-1], tuple(range((n - 1) * sides, n * sides))]
    return kit.sharp(kit.mesh(name, v.reshape(-1, 3).tolist(), f, material, smooth=True), angle)


def loft(name, sections, material, sides=28, angle=38):
    """A casing through sections (middle, direction along it, half the width across the bus, half the depth, power): with power 2 a section is an ellipse, with more it gets squarer."""
    a = np.arange(sides) * 2 * np.pi / sides; f = lambda v, n: np.sign(v) * np.abs(v) ** (2 / n); rings = []
    for middle, along, wide, deep, power in sections:
        along = np.array(along, float) / np.linalg.norm(along); depth = np.cross((0, 1., 0), along)
        rings.append(np.array(middle, float) + np.outer(wide * f(np.cos(a), power), (0, 1, 0)) + np.outer(deep * f(np.sin(a), power), depth))
    n = len(rings); q = lambda i, j: i * sides + j % sides
    faces = [(q(i + 1, j), q(i + 1, j + 1), q(i, j + 1), q(i, j)) for i in range(n - 1) for j in range(sides)] + [tuple(range(sides)), tuple(range((n - 1) * sides, n * sides))[::-1]]
    return kit.sharp(kit.mesh(name, np.concatenate(rings).tolist(), faces, material, smooth=True), angle)


def rim():
    """Smooth at the top and the bottom, thicker grips at both sides; the pieces end in a small groove."""
    def piece(name, a, b, material, thick):
        k = np.linspace(0, 1, max(9, int((b - a) / 5))); k = np.concatenate([[0, .004], k[1:-1], [.996, 1]]); degrees = a + (b - a) * k; end = np.minimum(k, 1 - k) * np.radians(b - a) * RING
        r = TUBE + thick * ramp(0, .06, end) - .0016 * (1 - ramp(0, .0025, end)); path = np.column_stack([turn(degrees), np.zeros(len(k))]); w = np.arange(16) * 2 * np.pi / 16
        out = np.column_stack([turn(degrees, 1), np.zeros(len(k))]); v = path[:, None] + r[:, None, None] * (out[:, None] * np.cos(w)[None, :, None] * .97 + np.array((0, 0, 1.03)) * np.sin(w)[None, :, None]); m = len(k)
        f = [(i * 16 + j, (i + 1) * 16 + j, (i + 1) * 16 + (j + 1) % 16, i * 16 + (j + 1) % 16) for i in range(m - 1) for j in range(16)]
        return kit.sharp(kit.mesh(name, wheel(v.reshape(-1, 3)).tolist(), f, material, smooth=True), 60)
    kit.join('steering_rim', [piece('rim_top', 47, 133, 'in_leather', 0), piece('rim_low', 218, 322, 'in_leather', 0)])
    kit.join('steering_grips', [piece('grip_left', 133, 218, 'in_rubber', .0016), piece('grip_right', -38, 47, 'in_rubber', .0016)])


def spokes():
    side = [((.124, -.022), .012), ((.199, -.022), .012), *[(tuple(p), 0) for p in turn(np.linspace(-11, -36, 7), RING - .004)], ((.150, -.136), .016), ((.107, -.074), .014)]
    low = [((-.060, -.113), .014), ((-.104, -.168), .016), *arc(238, 302, RING - .004, 7), ((.104, -.168), .016), ((.060, -.113), .014)]
    top = [((.198, .043), .012), *arc(16, 164, RING - .004, 17), ((-.198, .043), .012), ((-.120, .055), .02), ((-.05, .062), 0), ((0, .064), 0), ((.05, .062), 0), ((.120, .055), .02)]
    right = outline(side); left = outline(mirrored(side)); turned = lambda o: o if sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(o, np.roll(o, -1, 0))) > 0 else o[::-1]
    height = lambda a, b: .003 - .017 * (1 - ramp(.115, .205, np.hypot(a, b)))
    edge = turn(np.arange(0, 360, 9), RING)
    parts = [slab('steering_spokes', edge, [turned(o) for o in (outline(top), left, right, outline(low))], height, -.022, 'in_black', .006, .045, True)]
    parts.append(kit.turned('steering_boss', wheel((0, 0, 0)), [(.056, .018), (.055, .030), (.050, .045), (0, .045)], 'in_black', axis=OUT, segments=28)); return parts, height


def middle(height):
    """The glossy plate, the silver frame, the soft pad with the badge, and the buttons on the upper spokes."""
    glossy = [((-.184, .035), .007), ((-.184, -.012), .007), ((-.125, -.014), .01), ((-.070, -.108), .012), ((.070, -.108), .012), ((.125, -.014), .01), ((.184, -.012), .007), ((.184, .035), .007), ((.114, .050), .01), ((-.114, .050), .01)]
    plate = slab('steering_plate', outline(glossy), [], lambda a, b: height(a, b) + .004, -.016, 'in_gloss', .003)
    crest = lambda a: .046 + .011 * (1 - (a / .106) ** 2)
    pad = [((-.050, -.0925), .016), ((.050, -.0925), .016), ((.1035, .046), .010), *[((a, crest(a)), 0) for a in np.linspace(.09, -.09, 9)], ((-.1035, .046), .010)]
    swell = lambda a, b: .001 + .011 * np.clip(1 - (a / .125) ** 2, 0, 1) * np.clip(1 - ((b + .02) / .115) ** 2, 0, 1)
    cushion = slab('steering_pad', outline(pad), [], swell, -.016, 'in_leather', .007, .03)
    # the frame: a band around the pad, open at the top
    way = np.concatenate([[(-.1085, .050)], outline([((-.053, -.0985), .020), ((.053, -.0985), .020), ((.1085, .050), 0), ((-.1085, .050), 0)], 9)[:-2], [(.1085, .050)]]); run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(way, axis=0).T))])
    at = np.unique(np.concatenate([np.linspace(0, run[-1], 15), run, [.004, run[-1] - .004]])); c = np.stack([np.interp(at, run, v) for v in way.T], 1); d = np.gradient(c, at, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True)
    side = np.column_stack([d[:, 1], -d[:, 0]]); half = .0052 + .0012 * (1 - ramp(-.09, -.03, c[:, 1])); half = half * (.45 + .55 * np.minimum(ramp(0, .010, at), ramp(0, .010, run[-1] - at)))
    shape = np.array([(1, -.016), (1, .0015), (.80, .0036), (.45, .0044), (-.45, .0044), (-.80, .0036), (-1, .0015), (-1, -.016)]); m = len(shape)
    v = np.concatenate([np.column_stack([c + side * (half * a)[:, None], swell(*(c * .97).T) * .3 + h]) for a, h in shape]); n = len(c); q = lambda i, j: j * n + i
    f = [(q(i, j), q(i + 1, j), q(i + 1, j + 1), q(i, j + 1)) for i in range(n - 1) for j in range(m - 1)] + [tuple(q(0, j) for j in range(m))[::-1], tuple(q(n - 1, j) for j in range(m))]
    kit.sharp(kit.mesh('steering_frame', wheel(v).tolist(), f, 'in_silver', smooth=True), 50)
    # the badge: a lens with the letters
    lens = np.concatenate([[(a, .0245 + k * .0125 * (1 - (a / .076) ** 2) ** .8) for a in x] for k, x in ((-1, np.linspace(-.076, .076, 17)), (1, np.linspace(.076, -.076, 17)[1:-1]))]); x0, y0, x1, y1 = cabart.PLACES['wheel_badge']
    v = [(0, .0245), *map(tuple, lens)]; high = np.array([swell(a, b) for a, b in v]) + .0014; scale = 352 / .150
    badge = kit.mesh('steering_badge', wheel(np.column_stack([v, high])).tolist(), [(0, i + 1, (i + 1) % len(lens) + 1) for i in range(len(lens))], 'in_picture', smooth=True)
    a, b = np.array(v).T; kit.uvs(badge, np.column_stack([(x0 + x1) / 2 + a * scale, cabart.SIZE - (y0 + y1) / 2 + (b - .0245) * scale]) / cabart.SIZE)
    buttons = [badge]
    for sign, what in ((-1, 'pad_l'), (1, 'pad_r')):
        c, u, w = np.array((sign * .151, .012)), np.array((np.cos(.10), -sign * np.sin(.10))) * .0205, np.array((sign * np.sin(.10), np.cos(.10))) * .0185
        buttons.append(kit.picture(what, wheel([(*(c + x * u + y * w), float(height(*(c + x * u + y * w))) + .0062) for x, y in ((-1, 1), (1, 1), (1, -1), (-1, -1))]), what))
    kit.join('steering_prints', buttons); return [cushion], [plate]


def column():
    """From the wheel down to the floor: the shroud, the block with the stalks, the long casing, the bellows and the foot."""
    at = lambda d, x=0: np.array(s.STEERING_WHEEL) + OUT * d + AXES[1] * x; y = s.DRIVER_Y; down = (.05, 0, -1); half = (.25, 0, -.97)
    shroud = loft('column_shroud', [(at(.040, -.008), OUT, .056, .048, 3.4), (at(.044, -.008), OUT, .062, .053, 3.6), (at(.085, -.006), OUT, .070, .061, 4), (at(.108, -.004), OUT, .066, .058, 4), (at(.112, -.004), OUT, .060, .054, 4)], 'in_black')
    casing = loft('column_casing', [(at(.100), OUT, .054, .050, 4.5), (at(.150), OUT, .057, .056, 4.5), (at(.235), OUT, .055, .056, 4.5), (at(.245), OUT, .051, .052, 4.5), (at(.310), OUT, .049, .049, 4), ((5.658, y, 1.405), half, .047, .046, 4), ((5.662, y, 1.330), down, .045, .044, 3.6), ((5.665, y, 1.200), down, .044, .043, 3.4), ((5.665, y, 1.196), down, .040, .039, 3.4)], 'in_black')
    folds = [((5.665, y, z), (0, 0, -1), .041 + .0065 * k + (1.2 - z) * .05, .041 + .0065 * k + (1.2 - z) * .05, 3.4) for i in range(6) for z, k in ((1.198 - i * .018, 0), (1.198 - i * .018 - .008, 1))]
    bellows = loft('column_bellows', folds, 'in_rubber', 20, 25)
    foot = loft('column_foot', [((5.665, y, z), (0, 0, -1), a, b, 6) for z, a, b in ((1.094, .050, .056), (1.090, .054, .060), (1.040, .057, .066), (1.034, .058, .068), (1.030, .066, .078), (s.CAB_FLOOR + .002, .066, .078))], 'in_black')
    stalks = []
    for sign in (1, -1):                              # +1: the left one
        root, tip = at(.128, .0) + (0, sign * .055, 0), at(.115, .052) + (0, sign * .208, 0); along = tip - root; long = np.linalg.norm(along)
        shape = [(.0165, -.01), (.0160, .008), (.0095, .020), (.0088, .3 * long), (.0112, .60 * long), (.0102, .615 * long), (.0116, .635 * long), (.0122, .95 * long), (.0095, long), (0, long)]
        stalks.append(kit.turned('stalk', root, shape, 'in_black', axis=along, segments=16, angle=30))
    # the ignition lock at the right, below the wheel
    lock = at(.185, -.012) + (0, -.0555, 0); way = np.array((-.10, -1, .05))
    black = kit.turned('lock_ring', lock, [(.022, -.004), (.022, .004), (.019, .007), (.0150, .007), (.0145, .003), (0, .003)], 'in_black', axis=way, segments=22)
    barrel = kit.turned('steering_lock', lock, [(.0125, .002), (.0125, .0068), (.0112, .0080), (0, .0080)], 'in_chrome', axis=way, segments=22)
    slot = kit.box('steering_slot', (-.0011, .0011), (-.0012, .0012), (-.0060, .0060), 'in_deep'); slot.location = lock + way / np.linalg.norm(way) * .0081
    return [shroud, casing, foot, *stalks, black], bellows


def pedal(name, foot, lean, wide, long, ribs, sag=.004):
    """A plate that leans forwards, with ribs across it. foot: the middle of its lower edge; lean: degrees over the floor. Returns the plate and the ribs."""
    a = np.radians(lean); up, out, across = np.array((np.cos(a), 0, np.sin(a))), np.array((-np.sin(a), 0, np.cos(a))), np.array((0, -1., 0)); at = lambda x, y, z: np.array(foot) + across * x + up * y + out * z
    k = np.linspace(0, 1, 7); bend = lambda y: sag * np.sin(np.pi * np.clip(y / long, 0, 1)); o = outline([((-wide / 2, 0), .010), ((wide / 2, 0), .010), ((wide / 2 * .94, long), .012), ((-wide / 2 * .94, long), .012)], 5)
    rows = [(1, -.012), (1, -.002), (.985, 0)]; v = np.concatenate([[at(x * m, (y - long / 2) * m + long / 2, bend(y) + z) for x, y in o] for m, z in rows]); n = len(o)
    f = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(len(rows) - 1) for j in range(n)] + [tuple(range((len(rows) - 1) * n, len(rows) * n)), tuple(range(n))[::-1]]
    plate = kit.sharp(kit.mesh(name, v.tolist(), f, 'in_black', smooth=True), 35); bars = []
    for i in range(ribs):
        y = long * (.10 + .80 * i / (ribs - 1)); w = wide * .42
        p = [at(x, y + d, bend(y) + z) for x in (-w, w) for d, z in ((-.0042, -.001), (-.0030, .0040), (.0030, .0040), (.0042, -.001))]; q = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (0, 3, 2, 1), (4, 5, 6, 7)]
        bars.append(kit.mesh('rib', np.array(p).tolist(), [t[::-1] for t in q], 'in_rubber'))
    return plate, bars


def pedals():
    floor = s.CAB_FLOOR; made, soft = [], []
    for name, foot, lean, wide, long, ribs in (('brake', (5.625, .525, floor + .035), 46, .088, .165, 9), ('accelerator', (5.615, .398, floor + .022), 42, .066, .230, 13), ('clutch', (5.690, .800, floor + .100), 58, .080, .085, 5)):
        plate, bars = pedal(name, foot, lean, wide, long, ribs); made.append(plate); soft += bars
    for y, w in ((.525, .062), (.398, .040)):         # the plates they stand on
        made.append(kit.box('pedal_foot', (5.585, 5.70), (y - w, y + w), (floor + .001, floor + .010), 'in_black', .003))
        made.append(kit.box('pedal_block', (5.625, 5.690), (y - w * .55, y + w * .55), (floor + .008, floor + .045), 'in_black', .008))
    made.append(tube('clutch_arm', [(5.715, .800, floor + .130), (5.745, .800, floor + .175), (5.765, .795, floor + .26), (5.770, .790, floor + .38)], .010, 'in_black', 10, side=(0, 1, 0)))
    bolts = [kit.turned('bolt', (5.598, y, floor + .010), [(.0065, 0), (.0065, .005), (.005, .0065), (0, .0065)], 'in_chrome', axis=(0, 0, 1), segments=12) for y in (.483, .567)]
    kit.join('pedal_bolts', bolts); return made, soft


def build():
    rim(); body, height = spokes(); soft, glossy = middle(height); casing, bellows = column(); plates, ribs = pedals()
    kit.join('steering_casing', [*body, *casing, *plates]); kit.join('steering_ribs', [bellows, *ribs])
