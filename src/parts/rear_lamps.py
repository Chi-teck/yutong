"""Tail lamps, round lamps in the bumper corners and marker lamps on the roof. The openings are cut in body.py, where the cup of the round lamps is too.

Outlines are (s, t), read from a photo. Each tail lamp has two parts, one above the other: a dark border with a red line, a silver frame
that goes down to the red reflector, and on the outer side a silver strip (above) or a strip of clear plastic (below). Red reflectors stand in two channels.
"""
import numpy as np

import shell
from body import tail_lamp
from kit import bright, join as unite, tone, turned
from lines import LINE, dotted, join, rounded
from panels import LAMP_SPLIT, ROUND_AT, ROUND_AXIS
from skin import distance, inside, offset, patch, ramp, strip
from trace import smooth as even_curve

RIM_UP = [(13.1016, 1.6985), (13.0849, 1.6866), (13.0645, 1.6701), (13.0436, 1.651), (13.0292, 1.6318), (13.0193, 1.6076), (13.0148, 1.5775), (13.0159, 1.5465), (13.0205, 1.5093), (13.0263, 1.4778),
          (13.0331, 1.4376), (13.0572, 1.4362), (13.1142, 1.4331), (13.1741, 1.4300), (13.1628, 1.4752), (13.1507, 1.5241), (13.1383, 1.5725), (13.1271, 1.6174), (13.1159, 1.6591), (13.1053, 1.6946)]
RIM_LOW = [(13.0332, 1.4212), (13.039, 1.3863), (13.0441, 1.3493), (13.0503, 1.3121), (13.0575, 1.2713), (13.0649, 1.2303), (13.0709, 1.1891), (13.0775, 1.1476), (13.0858, 1.1059), (13.0958, 1.0639),
           (13.1094, 1.0217), (13.1276, .9859), (13.1506, .9548), (13.1813, .9303), (13.2215, .9138), (13.2717, .9033), (13.3345, .8939), (13.4011, .8876), (13.4621, .8842), (13.4894, .8836),
           (13.4833, .9132), (13.4709, .9421), (13.4461, .9713), (13.4083, .9976), (13.3668, 1.02), (13.3305, 1.0451), (13.303, 1.0698), (13.2805, 1.0998), (13.2626, 1.1353), (13.2489, 1.1763),
           (13.2332, 1.2306), (13.2183, 1.2837), (13.2049, 1.3324), (13.1917, 1.3738), (13.1817, 1.4132)]
SILVER_OUT = [(13.1001, 1.6902), (13.0766, 1.6713), (13.0555, 1.6516), (13.0395, 1.6311), (13.0288, 1.6088), (13.0234, 1.5773), (13.0251, 1.5399), (13.0297, 1.4897), (13.0365, 1.4400)]
SILVER_IN = [(13.0995, 1.678), (13.076, 1.6578), (13.0569, 1.6375), (13.0443, 1.6121), (13.0375, 1.5774), (13.0391, 1.54), (13.0451, 1.5023), (13.0512, 1.464), (13.0553, 1.4395)]
FLUTES = [[(13.0818, 1.6201), (13.0737, 1.6025), (13.0688, 1.5773), (13.0702, 1.5396), (13.0769, 1.4952), (13.0861, 1.4461)], [(13.0866, 1.6040), (13.0875, 1.5833), (13.0956, 1.5452), (13.1048, 1.5068), (13.1148, 1.4711), (13.1231, 1.444)]]
CLEAR_OUT = [(13.0418, 1.4138), (13.0482, 1.3749), (13.0536, 1.3377), (13.06, 1.2968), (13.0674, 1.2523), (13.0749, 1.2075), (13.0829, 1.1589), (13.09, 1.1101), (13.0989, 1.0645), (13.1128, 1.0186),
             (13.1314, .9827), (13.1569, .9526), (13.1865, .9315), (13.2315, .9181), (13.2836, .9097), (13.3647, .9001), (13.4503, .8912)]
CLEAR_IN = [(13.0584, 1.4136), (13.0664, 1.3646), (13.0751, 1.317), (13.0842, 1.2623), (13.0935, 1.2071), (13.1048, 1.1583), (13.1131, 1.1092), (13.1218, 1.0563), (13.139, 1.0097), (13.1612, .9762),
            (13.1873, .95), (13.2216, .9345), (13.2767, .9239), (13.3489, .9151), (13.4467, .9045)]
ROWS = [[(13.07, 1.3809), (13.0877, 1.2889), (13.0945, 1.2442), (13.1103, 1.1746), (13.1176, 1.1325), (13.126, 1.0866), (13.1389, 1.0402), (13.1603, .9962), (13.1885, .9627), (13.2229, .9444), (13.2785, .9338), (13.3429, .926)],
        [(13.0907, 1.4121), (13.0953, 1.39), (13.1086, 1.3423), (13.1178, 1.2944), (13.1272, 1.2461), (13.1368, 1.2042), (13.1475, 1.1548), (13.1567, 1.1051), (13.168, 1.0688), (13.1841, 1.0317), (13.2075, 1.0002),
         (13.2389, .9769), (13.2722, .9627), (13.3276, .9474), (13.363, .942)],
        [(13.1315, 1.4097), (13.1362, 1.3875), (13.1501, 1.3396), (13.1616, 1.2913), (13.1747, 1.2423), (13.1845, 1.2), (13.1976, 1.1497), (13.2072, 1.1061), (13.2207, 1.0758), (13.2414, 1.0402), (13.2706, 1.013),
         (13.3055, .9949), (13.3544, .9809), (13.405, .9729)]]
STEP = [(13.1685, 1.4068), (13.1866, 1.3432), (13.2035, 1.2873), (13.2184, 1.2238), (13.2326, 1.1661), (13.2475, 1.1106), (13.2652, 1.0716), (13.2912, 1.0359), (13.3229, 1.0139), (13.3554, .9991), (13.3974, .9876), (13.4357, .9718)]
WHITE = [(13.3629, .9683), (13.4345, .9576), (13.4471, .9355), (13.4529, .9161), (13.3694, .923)]      # reversing lamp
PIN = [(13.4508, .8998), (13.4823, .8958)]
CELL = .0285                                          # from one light to the next

curve = lambda line: even_curve(line, .006, .0012, 25)
CLEAR_OUT, CLEAR_IN, STEP, SILVER_OUT, SILVER_IN = map(curve, (CLEAR_OUT, CLEAR_IN, STEP, SILVER_OUT, SILVER_IN)); ROWS, FLUTES = [curve(r) for r in ROWS], [curve(r) for r in FLUTES]


def thin(line, off=6e-5, longest=.016):
    """Leaves out the points of an open line that lie less than off beside the straight piece in their place."""
    ends = line[[0, -1]]; d = distance(ends, *line.T); i = d.argmax()
    if len(line) < 3 or d[i] < off and np.hypot(*(ends[1] - ends[0])) < longest:
        return ends
    i = i if d[i] >= off else len(line) // 2; return np.concatenate([thin(line[:i + 1], off, longest)[:-1], thin(line[i:], off, longest)])


def beside(line, distances, step=.008):
    """Points in rows around a line, for a surface that bends along it."""
    p = dotted(line, step); w = np.arange(0, 2 * np.pi, np.pi / 6); out = []
    for d in distances:
        q = np.concatenate([offset(p, d), offset(p, -d), *(e + d * np.stack([np.cos(w), np.sin(w)], 1) for e in p[[0, -1]])]) if d else p; out.append(q[distance(p, *q.T) > .97 * d - 1e-9])
    return np.concatenate(out)


closed = lambda o: np.concatenate([o, np.asarray(o)[:1]])
lift = lambda d: lambda x, t: tail_lamp(x, t) + d


def light(name, at, axis, r, value=1.0):
    """One small light of a lamp: a little dome."""
    o = turned(name, at, [(r, -.001), (r * .78, r * .78), (0, r * 1.1)], 'lamp_red_bright', 1, 8, 70, axis=axis)
    return tone(o, [at], [value])


def halves():
    """Outlines of the upper and the lower part, a little inside the edge of the cover, and their inner outlines."""
    split = lambda x: np.interp(x, *np.array(LAMP_SPLIT).T); inner, outer = LINE['tail_inner'], LINE['tail_outer']
    out = []
    for up, rim in ((1, RIM_UP), (-1, RIM_LOW)):
        a, b = (line[(line[:, 1] - split(line[:, 0])) * up > .004] for line in (inner, outer)); a, b = (a, b[::-1]) if up > 0 else (a[::-1], b)
        ends = [(p[0], split(p[0]) + up * .0035) for p in ((a[-1], b[0]) if up > 0 else (a[-1], b[0]))]
        edge = join(a, *ends, b) if up > 0 else join(a, *ends, b[:-1])
        rim = np.array(rim); corners = {tuple(p) for p in ((13.0331, 1.4376), (13.1741, 1.43), (13.0332, 1.4212), (13.4894, .8836), (13.1817, 1.4132))}
        at = [i for i, p in enumerate(rim) if tuple(p) in corners]; rim = np.roll(rim, -at[0], 0); at = [i - at[0] for i in at] + [len(rim)]
        rim = join(*(thin(curve(join(closed(rim)[i:j + 1])))[:-1] for i, j in zip(at, at[1:])))
        out.append((edge[np.concatenate([[True], np.linalg.norm(np.diff(edge, axis=0), axis=1) > 5e-4])], rim))
    return out


def inwards(o, d):
    """A closed outline made smaller by d."""
    p = closed(o); area = ((p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1]).sum()) / 2
    return offset(p, d if area > 0 else -d)[:-1]


def along(line, first, length, every):
    """Pieces of a line: as long as length, one every so many metres."""
    run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    for a in np.arange(first, run[-1] - length, every):
        yield np.stack([np.interp(np.linspace(a, a + length, 5), run, v) for v in line.T], 1)


def glow(x, t):
    """How bright the red face of the lower part is: almost black at the top, in the channels and at the border, light between the lights further down, as in the photos."""
    rim = np.array(RIM_LOW); out = np.interp(t, [.90, 1.02, 1.20, 1.33, 1.42], [1.0, .85, .55, .20, .10]) * (.35 + .65 * ramp(.002, .022, distance(closed(rim), x, t)))
    for row in ROWS[1:]:
        d = distance(row, x, t); out = out * (.05 + .95 * ramp(.0020, .0120, d)) * (1 + .25 * inside(join(CLEAR_IN, row[::-1]), x, t) * (1 - ramp(.010, .028, d)))
    return np.clip(out * (1 + .20 * np.sin(2 * np.pi * (t - .3 * x) / CELL) * np.sin(2 * np.pi * (x + .3 * t) / .037) + .16 * np.sin(17 * t + 40 * x) * np.sin(61 * t)), 0, 1.3)


def glow_up(x, t):
    d = np.minimum(*(distance(f, x, t) for f in FLUTES))
    return np.interp(t, [1.44, 1.47, 1.55, 1.68], [1.0, .62, .55, .40]) * (.40 + .60 * ramp(.002, .018, distance(closed(np.array(RIM_UP)), x, t))) * (.62 + .38 * (1 - ramp(.004, .022, d)))


def tiles(x, t):
    """The reversing lamp is a board of small mirrors that look in different directions."""
    a, b = np.floor((x - .22 * t) / .0135), np.floor((t + .16 * x) / .0115); return .05 + .75 * (np.sin(a * 12.9898 + b * 78.233) * 43758.5453 % 1) ** .8


def toned(obj, light, face, sign, t0, t1, step=.0025):
    x, t = (v.ravel() for v in np.meshgrid(np.arange(13.0, 13.51, step), np.arange(t0, t1, step)))
    return tone(obj, shell.point(sign * x, t, face(x, t)), light(x, t))


def tail(sign):
    made = dict(rim=[], red=[], lens=[], silver=[], bright=[], clear=[], mirror=[], white=[], dark=[]); (up, rim_up), (low, rim_low) = halves()
    base = lift(-.0125)
    for i, (edge, rim) in enumerate(((up, rim_up), (low, rim_low))):
        made['rim'].append(patch(f'tail_rim{i}_{sign}', inwards(edge, .0015), 'lamp_rim', lift(-.004), sign, step=.02, flange=.02, holes=(rim,)))
        made['red'].append(tone(patch(f'tail_line{i}_{sign}', rim, 'lamp_red', lift(-.0036), sign, step=.02, flange=.003, holes=(inwards(rim, .0022),)), [(0, 0, 0)], [.5]))
        frame = lambda x, t, rim=closed(rim): lift(-.0034)(x, t) - .0100 * ramp(.0020, .0048, distance(rim, x, t))
        made['silver'].append(patch(f'tail_frame{i}_{sign}', inwards(rim, .0022), 'lamp_silver', frame, sign, step=.02, flange=0, holes=(inwards(rim, .0048),), h=8e-4, rows=(.0009,)))
    # upper part: a smooth red face with an arrow of two fluted strips
    made['lens'].append(toned(patch(f'tail_red_up_{sign}', inwards(rim_up, .0040), 'lamp_red_lens', base, sign, step=.0065, flange=0), glow_up, base, sign, 1.42, 1.71))
    made['dark'].append(patch(f'tail_back_{sign}', offset(closed(join(LINE['tail_inner'], LINE['tail_outer'][::-1][1:-1])), 0)[:-1], 'shadow_black', lift(-.032), sign, step=.05, flange=0))
    band = join(thin(SILVER_OUT), thin(SILVER_IN)[::-1])
    made['silver'].append(patch(f'tail_band_{sign}', band, 'lamp_silver', lift(-.0085), sign, step=.02, flange=.006))
    made['bright'] += [tone(strip(f'tail_flute{i}_{sign}', f, .0040, .0030, 'lamp_red_bright', lift(-.0123), sign, .0013, .0042, coarse=True), [(0, 0, 0)], [.25]) for i, f in enumerate(FLUTES)]
    # lower part: bands that rise towards the next channel, with reflectors standing in the channels
    outer = [join(CLEAR_IN, r[::-1]) for r in ROWS[1:]]; shelf = join(STEP, np.array(rim_low)[np.array(rim_low)[:, 0].argsort()][-1:], (13.6, 1.0), (13.4, 1.5))

    def bands(x, t):
        out = base(x, t) - .0022 * inside(shelf, x, t)
        for row, side in zip(ROWS[1:], outer):
            d = distance(row, x, t); out = out - .0085 * (1 - ramp(.0050, .0068, d)) + .0030 * inside(side, x, t) * (1 - ramp(.006, .026, d)) * ramp(.0050, .0068, d)
        return out
    edges = np.concatenate([beside(row, (0, .0046, .0072, .0125)) for row in ROWS[1:]] + [beside(STEP, (.0010,))]); edges = edges[~inside(inwards(WHITE, -.0020), *edges.T)]            # of the channels and the shelf
    made['lens'].append(toned(patch(f'tail_red_low_{sign}', inwards(rim_low, .0040), 'lamp_red_lens', bands, sign, step=.008, flange=0, h=8e-4, holes=(inwards(WHITE, -.0004),), extra=edges), glow, bands, sign, .87, 1.43))
    for row, low_by, size in ((ROWS[0], .0125, .0016), (ROWS[1], .0205, .0030), (ROWS[2], .0205, .0030)):             # small lights along the channels
        for piece in along(row, .004, .002, CELL / 2):
            x, t = piece[:1].T; made['bright'].append(light(f'tail_light{len(made["bright"])}_{sign}', shell.point(sign * x, t, tail_lamp(x, t) - low_by)[0], shell.normal(sign * x, t)[0], size, np.interp(t[0], [1.0, 1.2, 1.4], [1.0, .75, .40])))
    band = join(thin(CLEAR_OUT), thin(CLEAR_IN)[::-1]); middle = (CLEAR_OUT + np.stack([np.interp(np.linspace(0, 1, len(CLEAR_OUT)), np.linspace(0, 1, len(CLEAR_IN)), v) for v in CLEAR_IN.T], 1)) / 2
    made['clear'].append(patch(f'tail_tray_{sign}', band, 'lamp_clear', lift(-.0090), sign, step=.02, flange=.004))
    top = middle[:, 1] > 1.386
    made['clear'] += [strip(f'tail_guide_{sign}', middle[~top], .0066, .0045, 'lamp_clear', lift(-.0088), sign, .0018, .0048, coarse=True), strip(f'tail_guide_top_{sign}', middle[top], .0060, .0035, 'lamp_clear', lift(-.0088), sign)]
    for j, piece in enumerate(along(middle[~top], .006, .0016, .0190)):
        d = np.diff(piece[[0, -1]], axis=0)[0]; d = np.array([-d[1], d[0]]) / np.hypot(*d) * .0068
        made['mirror'].append(tone(strip(f'tail_bar{j}_{sign}', np.stack([piece[0] - d, piece[0] + d]), .0011, .0055, 'lamp_mirror', lift(-.0088), sign, step=.02, coarse=True), [(0, 0, 0)], [(.10, .55, .25, .80, .15)[j % 5]]))
    made['mirror'].append(tone(strip(f'tail_pin_{sign}', PIN, .0036, .0070, 'lamp_mirror', lift(-.0125), sign), [(0, 0, 0)], [1.0]))
    ribs = lambda x, t: lift(-.0085)(x, t) + .0030 * np.abs(np.sin(np.pi * (t + .16 * x) / .0082)) * (.45 + .55 * np.abs(np.sin(np.pi * (x - .2 * t) / .0135)))
    u, v = (q.ravel() for q in np.meshgrid(.0135 * (np.arange(975, 984)[:, None] + (.06, .35, .65, .94)), .0082 * (np.arange(373, 380)[:, None] + (.06, .28, .5, .72, .94)))); x = (u + .2 * v) / 1.032            # points right beside the edges of the ribs
    made['white'].append(toned(patch(f'tail_white_{sign}', rounded(WHITE, .003), 'lamp_mirror', ribs, sign, step=.006, flange=.006, h=5e-4, extra=np.stack([x, v - .16 * x], 1)), tiles, ribs, sign, .90, .985, .0011))
    return made


def round_lamp(sign):
    """A dark red lamp with a black rim, in the cup of body.py; its lights only just show in the middle."""
    flip = np.array((1, sign, 1)); at, axis = ROUND_AT * flip, ROUND_AXIS * flip
    put = lambda name, profile, material, **more: turned(f'{name}_{sign}', at, profile, material, 1, axis=axis, **more)
    ring = put('round_ring', [(.0545, -.03), (.0545, -.0010), (.0538, .0006), (.0522, .0010), (.0510, .0002), (.0506, -.012)], 'plastic_black', segments=54)
    red = put('round_red', [(.0508, -.0100), *((r, -.0100) for r in (.044, .037, .030, .020, .010)), (0, -.0100)], 'lamp_red_lens', segments=48)
    a = axis; side = np.cross((0, 0, 1), a); value = lambda r: np.interp(r, [.010, .030, .044, .050], [.50, .34, .10, .03]); lights = []
    rings = np.arange(0, .052, .002); tone(red, [at - a * .0100 + side * r for r in rings] + [at - a * .0100 + (np.cos(k) * side + np.sin(k) * np.array((0, 0, 1))) * r for r in rings[1:] for k in np.arange(1, 72) * np.pi / 36], [value(r) for r in rings] + [value(r) for r in rings[1:] for _ in range(71)])
    for i, (r, n) in enumerate(((.0350, 18), (.0265, 14), (.0180, 9), (.0095, 5), (0, 1))):
        for k in 2 * np.pi * (np.arange(n) + .5 * (i % 2)) / n:
            lights.append(light(f'round_light{i}_{k:.2f}_{sign}', at - a * .0100 + side * r * np.cos(k) + np.array((0, 0, 1)) * r * np.sin(k), a, .0018, value(r) * .9))
    dome = [(.0512 * np.sin(b), -.0010 + .0075 * np.cos(b)) for b in np.linspace(np.pi / 2, 0, 7)[:-1]] + [(0, .0065)]
    return dict(ring=[ring], red=[red], bright=lights, cover=[put('round_cover', dome, 'clear_cover', segments=54)])


def marker(sign):
    """A red drop on the edge of the roof, longer than wide."""
    x, y, z = shell.point(sign * 13.236, 3.545)[0]; at = (x + .035, y, z - .004)
    drop = turned(f'marker_{sign}', at, [(.0225 * np.cos(b), .010 + .036 * np.sin(b)) for b in np.linspace(0, np.pi / 2, 10)[:-1]] + [(0, .046)], 'lamp_red', 1, 32, axis=(0, 0, 1))
    foot = turned(f'marker_foot_{sign}', at, [(.030, -.02), (.028, .006), (.0245, .0105), (0, .0105)], 'plastic_black', 1, 32, axis=(0, 0, 1))
    for o in (drop, foot):
        for v in o.data.vertices:
            d = v.co.x - at[0]; v.co.x = at[0] + d * (2.3 if d > 0 else 1.25)
    return dict(red=[drop], ring=[foot])


def build():
    groups = {}
    for make in (tail, round_lamp, marker):
        for sign in (1, -1):
            for kind, objects in make(sign).items():
                groups.setdefault((make.__name__, kind), []).extend(objects)
    for (name, kind), objects in groups.items():
        made = unite(f'rear_{name}_{kind}', objects)
        if name != 'marker' and kind not in ('cover', 'ring', 'rim', 'dark'):
            bright([made], {'lens': 0, 'mirror': .10, 'white': .06, 'red': .02, 'silver': .25, 'bright': .30 if name == 'tail' else .06}.get(kind, .45))
