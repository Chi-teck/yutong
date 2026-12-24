"""On the roof: the long air conditioner in two units, two hatches, the white marker lamps at the front and a short aerial.

The outline of the air conditioner comes from two photos (1-2 cm uncertain). No photo shows the roof from above, so the fans, the middle of the covers and the hatches are a guess.
"""
import numpy as np

import kit
import shell
import sizes as s
from kit import turned
from lines import corner, join, rounded, spaced
from skin import banded, distance, ramp, to_object

JOINT = 2.225                                       # X of the joint between the two units
# from the edge inwards: height of the lower housing, a groove, and the shoulder of the cover
EDGE = np.array([(0, 3.570), (.006, 3.640), (.016, 3.668), (.030, 3.6810), (.034, 3.6785), (.038, 3.6785), (.043, 3.6900), (.060, 3.7180), (.085, 3.7420), (.120, 3.7600), (.170, 3.7700), (.30, 3.7740), (2, 3.7740)])
def smooth_edge():
    """The same as an even curve, or reflections would show every row of the table; the groove stays sharp."""
    d = np.arange(-.08, .6, .0005); z = np.interp(d, *EDGE.T); z = np.where(d < 0, 2 * EDGE[0, 1] - np.interp(-d, *EDGE.T), z); blur = lambda sigma: (lambda w: np.convolve(np.pad(z, len(w) // 2, 'edge'), w / w.sum(), 'valid'))(np.exp(-(np.arange(-120, 121) * .0005 / sigma) ** 2 / 2))
    fine, wide = blur(.0010), blur(.0110); k = ramp(.046, .070, d); return d, fine * (1 - k) + wide * k


CURVE = smooth_edge()
FANS, FAN = (2.72, 3.14, 3.56, 3.98), .185         # X of the fans in the front unit, their radius
PLATEAU = (.300, 1.915, .770)                        # the raised middle of the rear cover: X from, to, half its width
BOLTS = (4.169, 3.502, 2.954, 2.403, 2.108, 1.521, .933, .343)


def arch(y):
    return .052 * (1 - (np.clip(np.abs(y) / .80, 0, 1)) ** 2) ** 1.5


def roof_point(x, y):
    q = shell.on_roof(x, y); return shell.point(*q.T), shell.normal(*q.T)


ROOF = np.array([(y, roof_point(-1.5, y)[0][0, 2]) for y in np.linspace(0, 1, 41)])      # its height across the bus


def outline(front):
    """One unit from above, with round corners at its free end."""
    w, r = s.AC_HALF_WIDTH, .36; end, inner = (s.AC_FRONT + .068, JOINT + .010) if front else (s.AC_REAR - .010, JOINT - .010); d = 1 if front else -1
    free = join((inner, -w), corner((inner, -w), (end, -w), (end, w), r, 14), corner((end, -w), (end, w), (inner, w), r, 14), (inner, w)); return free if d > 0 else free[::-1]


def dense(o, closed=True):
    """More points where the edge runs across the bus and the roof is arched; along the bus few are enough."""
    q = np.concatenate([o, o[:1]]) if closed else o; new = join(*(a + (b - a) * np.linspace(0, 1, max(1, int(np.ceil(np.hypot(*(b - a)) / (.30 if abs(b[1] - a[1]) < 1e-6 else .08)))), endpoint=False)[:, None] for a, b in zip(q, q[1:]) if np.hypot(*(b - a)) > 1e-6))
    return new if closed else join(new, o[-1])


def height(front):
    """Height of the unit over (x, y): by the distance from its free edges, plus the arch across the bus. Its edge ends 3 cm below the roof, or it would come through the ceiling of the cab."""
    free = outline(front)

    def z(x, y):
        d = distance(free if front else free[::-1], x, y); out = np.interp(d, *CURVE) + arch(y) * ramp(.02, .26, d); out = np.maximum(out, np.interp(np.abs(y), *ROOF.T) - .030)
        return out - (.020 * np.maximum.reduce([1 - ramp(FAN + .002, FAN + .024, np.hypot(x - f, y)) for f in FANS]) if front else 0)
    return z


def sheet(name, o, rows, z, material, holes=(), whole=True, step=.07, h=1e-3):
    """A sheet over the roof; z is a function of (x, y). The outlines are like in skin.banded."""
    v, f = banded(o, rows, holes, whole, step); x, y = v.T
    n = np.stack([(z(x - h, y) - z(x + h, y)) / (2 * h), (z(x, y - h) - z(x, y + h)) / (2 * h), np.ones(len(x))], 1); n /= np.linalg.norm(n, axis=1, keepdims=True); p = np.stack([x, y, z(x, y)], 1); return to_object(name, p, n, p, n, f, material, 0)


def circle(x, y, r, n=48):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); return np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1)


def flat_ring(x, y, inner, outer, z, n=48):
    p = np.concatenate([np.column_stack([circle(x, y, r, n), np.full(n, h)]) for r, h in ((inner, z - .002), ((inner + outer) / 2, z), (outer, z - .002))]); return p, [(k * n + i, (k + 1) * n + i, (k + 1) * n + (i + 1) % n, k * n + (i + 1) % n) for k in (0, 1) for i in range(n)]


def fan(x, z):
    """A guard of wire rings over dark blades."""
    top = float(z(np.array([x]), np.array([0.]))[0]) + .012; made = []; parts = []
    for r in (.176, .150, .124, .098, .072):
        parts.append(flat_ring(x, 0, r - .0035, r + .0035, top + .010 * (1 - (r / FAN) ** 2)))
    for a in np.arange(6) * np.pi / 3:
        d, w = np.array((np.cos(a), np.sin(a))), np.array((-np.sin(a), np.cos(a))) * .004; r = np.linspace(.050, .184, 6); c = np.array((x, 0)) + r[:, None] * d; h = top - .003 + .010 * (1 - (r / FAN) ** 2)
        parts.append((np.concatenate([np.column_stack([c - w, h]), np.column_stack([c + w, h])]), [(i, i + 1, i + 7, i + 6) for i in range(5)]))
    v, f, start = [], [], 0
    for p, q in parts:
        v.append(p); f += [tuple(i + start for i in k) for k in q]; start += len(p)
    made.append(kit.mesh('fan_guard', np.concatenate(v).tolist(), f, 'plastic_black', smooth=True))
    made.append(turned('fan_cap', (x, 0, top - .004), [(.056, 0), (.055, .010), (.045, .0145), (0, .0160)], 'plastic_black', 1, 32, axis=(0, 0, 1)))
    blades = []
    for a in np.arange(7) * 2 * np.pi / 7:
        k = np.linspace(-.36, .36, 5); lean = np.linspace(-.016, .006, 5); inner, outer = (np.column_stack([x + r * np.cos(a + k), r * np.sin(a + k), top - .030 + lean]) for r in (.05, .172)); blades.append((np.concatenate([inner, outer]), [(i, i + 5, i + 6, i + 1) for i in range(4)]))
    v = np.concatenate([p for p, _ in blades]); f = [tuple(i + 10 * k for i in q) for k, (_, faces) in enumerate(blades) for q in faces]; made.append(kit.mesh('fan_blades', v.tolist(), f, 'lining', smooth=True))
    dark = turned('fan_well', (x, 0, top - .055), [(FAN - .002, .045), (FAN - .004, .0), (0, 0)], 'shadow_black', 1, 48, axis=(0, 0, 1))
    return made, dark


def air_conditioner():
    paint, black, dark = [], [], []
    for front in (True, False):
        o, z = dense(outline(front), False), height(front); holes = [(circle(f, 0, FAN), (0, .003, .007, .012, .017, .022, .027)) for f in FANS] if front else ()
        paint.append(sheet(f'ac_{front}', o, (0, .003, .008, .013, .018, .024, .0285, .0305, .034, .0375, .040, .044, .052, .062, .075, .090, .108, .130, .155, .185), z, 'paint_blue', holes, False))
        if not front:
            a, b, w = PLATEAU; q = dense(rounded([(a, -w), (b, -w), (b, w), (a, w)], [.16, .10, .10, .16])); edge = np.concatenate([q, q[:1]])
            paint.append(sheet('ac_plateau', q, (0, .002, .005, .010, .016, .024, .034, .046, .060), lambda x, y: z(x, y) - .006 + .030 * ramp(0, .046, distance(edge, x, y)) ** .8, 'paint_blue'))
        if front:
            for x in FANS:
                a, b = fan(x, z); black += a; dark.append(b)
            # louvres along both shoulders: dark slots under small lips, three rows
            v, f, w, g = [], [], [], []
            for side in (1, -1):
                for row, (d0, d1) in enumerate(((.072, .091), (.105, .124), (.138, .157))):
                    for x in np.arange(2.29 + .100 * (row % 2), 4.02, .205):
                        xs, ys = np.linspace(x, x + .165, 5), side * (s.AC_HALF_WIDTH - np.array([d0, d1])); low, high = (np.column_stack([xs, np.full(5, q), z(xs, np.full(5, q)) + .0008]) for q in ys); k = len(v) * 10
                        v.append(np.concatenate([low, high])); f += [(k + i, k + i + 1, k + i + 6, k + i + 5)[::-side] for i in range(4)]
                        lip = np.concatenate([np.column_stack([xs, np.full(5, side * (s.AC_HALF_WIDTH - q)), z(xs, np.full(5, side * (s.AC_HALF_WIDTH - q))) + up]) for q, up in ((d1 + .012, .0005), (d1 + .002, .0062), (d1 - .005, .0070), (d1 - .005, .0040))]); k = len(w) * 20
                        w.append(lip); g += [(k + 5 * j + i, k + 5 * j + i + 1, k + 5 * j + i + 6, k + 5 * j + i + 5)[::side] for j in range(3) for i in range(4)]
            dark.append(kit.mesh('ac_slots', np.concatenate(v).tolist(), f, 'shadow_black')); paint.append(kit.sharp(kit.mesh('ac_lips', np.concatenate(w).tolist(), g, 'paint_blue', smooth=True), 50))
    # the joint: a dark band a little below the covers
    y = np.linspace(-s.AC_HALF_WIDTH + .008, s.AC_HALF_WIDTH - .008, 60); z = height(True); h = np.interp(s.AC_HALF_WIDTH - np.abs(y), *CURVE) + arch(y) * ramp(.02, .26, s.AC_HALF_WIDTH - np.abs(y)) - .012; n = len(y)
    dark.append(kit.mesh('ac_joint', np.concatenate([np.column_stack([np.full(n, x), y, h]) for x in (JOINT - .012, JOINT + .012)]).tolist(), [(i, i + n, i + n + 1, i + 1) for i in range(n - 1)], 'shadow_black'))
    bolts = [turned(f'ac_bolt_{x}_{side}', (x, side * (s.AC_HALF_WIDTH - .0115), 3.6600), [(.0110, -.004), (.0110, .0022), (.0075, .0060), (0, .0072)], 'chrome_soft', 1, 16, 50, axis=(0, side * .80, .60)) for x in BOLTS for side in (1, -1)]
    kit.join('ac', paint); kit.join('ac_black', black); kit.join('ac_dark', dark); kit.join('ac_bolts', bolts)


def hatch(x):
    """A roof hatch: a dark frame and a flat blue lid."""
    o = lambda a, r: spaced(rounded([(x - a, -a), (x + a, -a), (x + a, a), (x - a, a)], r, 13), .09); roof = lambda y: np.interp(np.abs(y), *ROOF.T); frame, lid = o(.335, .17), o(.305, .13); round_ = lambda q, d: np.sqrt(np.clip(1 - (1 - np.clip(d / q, 0, 1)) ** 2, 0, 1))
    far = lambda p, a, b: distance(np.concatenate([p, p[:1]]), a, b)
    return (sheet(f'hatch_frame_{x}', frame, (0, .001, .003, .006, .012, .04), lambda a, b: roof(b) - .004 + .020 * round_(.012, far(frame, a, b)), 'plastic_black', step=.2),
            sheet(f'hatch_lid_{x}', lid, (0, .001, .003, .007, .013, .022, .036, .050, .066, .085), lambda a, b: roof(b) + .012 + .026 * round_(.022, far(lid, a, b)) + .006 * ramp(.03, .085, far(lid, a, b)), 'paint_blue', step=.12))


def lamps_and_aerial():
    white, black = [], []
    for side in (1, -1):
        p, n = roof_point(5.10, side * .945); at, n = p[0], n[0] + (0, 0, .6)
        white.append(turned(f'front_marker_{side}', at, [(.0245, -.014), (.0245, .006)] + [(.0245 * np.cos(b), .006 + .036 * np.sin(b)) for b in np.linspace(.12, np.pi / 2, 12)[:-1]] + [(0, .042)], 'lamp_white', 1, 32, axis=n / np.linalg.norm(n)))
        for v in white[-1].data.vertices:                                      # a drop: longer than wide, flatter towards the front
            d = v.co.x - at[0]; v.co.x = at[0] + d * (1.9 if d > 0 else 1.15)
    p = roof_point(4.62, 1.0)[0][0]; d = np.array([-.86, 0, .51]); black.append(turned('aerial_foot', p, [(.024, -.01), (.023, .008), (.014, .020), (0, .022)], 'plastic_black', 1, 28, axis=(0, .15, 1)))
    black.append(turned('aerial', p + (0, 0, .012), [(.0062, 0), (.0050, .030), (.0034, .150), (.0024, .155), (0, .156)], 'plastic_black', 1, 12, axis=d))
    kit.join('front_markers', white); kit.join('roof_black', black)


def build():
    air_conditioner(); lamps_and_aerial()
    made = [hatch(x) for x in (-1.55, -4.15)]; kit.join('hatch_frames', [a for a, _ in made]); kit.join('hatch_lids', [b for _, b in made])
