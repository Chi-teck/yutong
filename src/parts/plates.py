"""Number plates "豫A·F0787" (Henan, Zhengzhou) at the front and the rear: yellow plates of large Chinese vehicles with raised black signs, screwed on without a holder. At the front the plate lies on a flat raised pad of the bumper.
Sizes and signs from the standard GA 36-2018 (figures 1, 6, B.1, B.3 and B.21), the screws from photos of coaches in Zhengzhou, the pad from photos of buses without a plate. 7 and 8 of the rear plate are the ones
of the front, made wider: the standard shows no others."""
import numpy as np

import kit
import sizes as s
from dashboard import Plane
from letters import arc, solid
from lines import corner, join, spaced
from panels import box
from side_details import edge
from skin import banded, fill, to_object

lean = lambda degrees, way: (way * np.cos(np.radians(degrees)), 0, -way * np.sin(np.radians(degrees)))
FRONT = Plane(s.FRONT_PLATE, lean(6, 1), (0, 1, 0))         # the bumper leans forwards, the pad follows it half way
REAR = Plane(s.REAR_PLATE, lean(2.6, -1), (0, -1, 0))       # as the bottom of the hollow
PAD = box(.250, .087, .016)                                 # half sizes, from the middle of the plate
SHEET, TOP, SLOPE = .0050, .0063, .0012                     # heights of the yellow metal and of the raised signs over the pad, width and height of the slope around the signs


def shape(*pieces):
    """An outline from corners (x, y, radius) and ready curves (arrays)."""
    p = [np.atleast_2d(np.asarray(q, float)) for q in pieces]; at = lambda i, k: p[i % len(p)][k, :2]
    return join(*(corner(at(i - 1, -1), q[0, :2], at(i + 1, 0), q[0, 2], 4) if q.shape == (1, 3) else q for i, q in enumerate(p)))


def pill(cx, cy, a, b, r):
    """A box with round corners made of real circles; a and b are half its sizes."""
    return join(*(arc(cx + x * (a - r), cy + y * (b - r), r, r, k, k + 90, 12) for x, y, k in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270))))


def drawn(points, n=4):
    """An outline from corners (x, y, radius) and points (x, y) that a smooth curve goes through."""
    p = np.array([q[:2] for q in points], float); m = len(p); pieces = []
    slope = [None if len(q) == 3 else (p[(i + 1) % m] - p[i - 1]) / 2 for i, q in enumerate(points)]
    for i, q in enumerate(points):
        a, b, u, v = p[i], p[(i + 1) % m], slope[i], slope[(i + 1) % m]; pieces.append(q if len(q) == 3 else [a])
        if u is not None or v is not None:                  # from or to a corner the curve goes on as it bends
            u, v = (1.5 * (b - a) - v / 2 if u is None else u), (1.5 * (b - a) - u / 2 if v is None else v); k = np.linspace(0, 1, n + 1)[1:-1, None]
            pieces.append(a + u * k + (3 * (b - a) - 2 * u - v) * k ** 2 + (2 * (a - b) + u + v) * k ** 3)
    return shape(*pieces)


def zero(w, h, d, ry, inner):
    """d is the thickness of the lines, ry and inner are the heights of the round ends."""
    ring = lambda a, low, r: join(arc(w / 2, h - low - r, a, r, 0, 180, 32), arc(w / 2, low + r, a, r, 180, 360, 32))
    return [ring(w / 2, 0, ry), ring(w / 2 - d, d, inner)]


def seven(w, h, d, top, low, foot):
    """top is the width of the leg below the bar, low where it begins at the bottom, foot its width there."""
    k = np.linspace(0, 1, 14)[:, None]; leg = lambda a, b, bend: (1 - k) ** 2 * (a, h - d) + 2 * k * (1 - k) * (b, bend * (h - d)) + k ** 2 * (b, 0)
    return [shape((0, h, .8), (0, h - d, .8), leg(w - top, low, .565), leg(w, low + foot, .51)[::-1], (w, h, .8))]


def eight(w, h, upper, lower, holes):
    """Two ellipses (half width, half height) one above the other, and their two holes with the height of the middle."""
    y = h / 2 * (1 - np.cos(np.linspace(0, np.pi, 80))); half = lambda middle, a, b: a * np.sqrt(np.clip(1 - ((y - middle) / b) ** 2, 0, 1)); x = np.maximum(half(h - upper[1], *upper), half(lower[1], *lower))
    return [np.concatenate([np.stack([w / 2 + x, y], 1), np.stack([w / 2 - x, y], 1)[-2:0:-1]]), *(arc(w / 2, middle, a, b, 0, 360, 48)[:-1] for a, b, middle in holes)]


def letter_f(w, h, d, bar, y, t):
    """d is the thickness of the stem, t of the bars; the lower bar ends at bar and begins at the height y."""
    return [shape((0, 0, .8), (d, 0, .8), (d, y, .4), (bar, y, .8), (bar, y + t, .8), (d, y + t, .4), (d, h - t, .4), (w, h - t, .8), (w, h, .8), (0, h, .8))]


# The sign for Henan on a field of 60 x 60 mm: its left part, its right part, the three holes of that
YU = [[(1.3, 53.6, .5), (19.7, 53.6, .5), (19.6, 48.9), (18, 45.1), (15.4, 42.1), (12.3, 39, .5), (13.2, 37.4, .5), (20.7, 37.4, .5), (20.7, 26.4, .5), (14.8, 27.1, .5), (15, 32.1, .5), (12.3, 32.1, .5), (12.3, 10), (11.4, 6.2), (8.6, 4), (4.4, 3.2, .5), (2.6, 11.5, .5), (5.8, 12.2, .5), (5.8, 32.9, .5), (0, 32.9, .5), (0, 37.1, .5), (5.8, 37.1, .5), (5.1, 39.9), (3.6, 43.1, .5), (7.1, 46.7, .5), (9.2, 44.1, .5), (11.4, 46.4), (12.8, 49.4, .5), (1.6, 49.4, .5)],
      [(31.4, 60, .5), (37.1, 58.1, .5), (36.3, 55, .5), (53.4, 55, .5), (46.9, 46.6, .5), (58.9, 46.6, .5), (58.9, 33.3, .5), (42.2, 33.3, .5), (41.1, 31.3, .5), (45, 25.8, .5), (50.3, 31.1, .5), (55.6, 27.9, .5), (52.8, 23.9, .5), (53.9, 20.3), (56.1, 15.8), (60, 10.8, .5), (56.9, 3.2, .5), (53.4, 6.4), (51.1, 10.6), (48.1, 19.6, .5), (46.7, 19.3, .5), (47, 15), (46.4, 9.7), (44.2, 3.9), (38.3, 0, .5), (35, 5.8, .5), (38.9, 8.3), (41.4, 13.6, .5), (35.6, 9.7), (28.3, 5), (20.6, 1.6, .5), (17.8, 6.9, .5), (25.6, 9.4), (33.3, 14), (40, 19.2, .5), (40.3, 21.7, .5), (38.9, 22.1, .5), (34.4, 18.3), (29.4, 15), (23.9, 12.4, .5), (20.4, 18.6, .5), (26.7, 20.4), (32.2, 23.1), (37.5, 26, .5), (36.1, 27.5, .5), (31.1, 25.1), (25.3, 22.7, .5), (22.6, 27.2, .5), (29.4, 29.8), (35, 33.3, .5), (25.4, 33.3, .5), (25.4, 41.3, .5), (21.9, 39.3, .5), (19.8, 45.2, .5), (25, 49.1), (29.2, 54.7)],
      [(34.3, 51.1, .5), (42.2, 50.8, .5), (39.2, 46.6, .5), (31.3, 46.6, .5)],
      [(31.9, 42.4, .5), (39.6, 42.4, .5), (38.9, 37.4, .5), (31.9, 37.4, .5)],
      [(45.4, 42.4, .5), (52.4, 42.4, .5), (52.4, 37.4, .5), (44.7, 37.4, .5)]]
yu = lambda w, h: [[drawn(o) * (w / 60, h / 60) for o in part] for part in (YU[:1], YU[1:])]
# The signs in millimetres, y upwards from the line they stand on: outlines, the first is the sign, others are holes
SMALL = {
    'A': [shape((0, 0, .8), (11, 0, .8), (13.6, 13.8, .4), (31.4, 13.8, .4), (34, 0, .8), (45, 0, .8), (28.2, 90, .8), (16.8, 90, .8)), shape((15.6, 24, .5), (29.4, 24, .5), (22.5, 60, .5))],
    'F': letter_f(45, 90, 10.5, 39, 40.8, 10.3), '0': zero(45, 90, 10.5, 21, 11), '7': seven(45, 90, 11, 11.4, 18.1, 10.2),
    '8': eight(45, 90, (21.5, 25), (22.5, 26.5), [(12.2, 15.5, 26.1), (11.2, 13.6, 65.4)])}
LARGE = {
    'A': [shape((0, 0, .8), (13.5, 0, .8), (19, 9.6, .4), (61, 9.6, .4), (66.5, 0, .8), (80, 0, .8), (47.2, 60, .8), (32.8, 60, .8)), shape((25.6, 22.4, .5), (54.4, 22.4, .5), (40, 47.6, .5))],
    'F': letter_f(65, 110, 12.2, 57, 47.5, 12.5), '0': zero(65, 110, 12.4, 33, 21), '7': seven(65, 110, 12.6, 14.6, 27.3, 12.2),
    '8': eight(65, 110, (31, 30.6), (32.5, 32.4), [(20.1, 19.2, 31.6), (18.6, 17.1, 80.4)])}
DOT = [arc(0, 0, 5, 5, 0, 360, 25)[:-1]]
frame = lambda h: [pill(220, h / 2, 217.8, h / 2 - 2.2, 8), pill(220, h / 2, 215.7, h / 2 - 4.3, 5.9)]
# height of the plate; its signs with their places from the lower left corner; the screws
FRONT_SIGNS = 140, [(frame(140), 0, 0), *((o, 15, 25) for o in yu(45, 90)), (SMALL['A'], 72, 25), (DOT, 134, 70), *((SMALL[c], 151 + 57 * i, 25) for i, c in enumerate('F0787'))], [(x, y) for x in (107.5, 332.5) for y in (12.5, 127.5)]
REAR_SIGNS = 220, [(frame(220), 0, 0), *((o, 110, 145) for o in yu(80, 60)), (DOT, 220, 175.5), (LARGE['A'], 250, 145), *((LARGE[c], 27.5 + 80 * i, 20) for i, c in enumerate('F0787'))], [(107.5, 12.5), (332.5, 12.5), (92.5, 207.5), (347.5, 207.5)]


def raised(name, plane, outline, height, material, rows, holes=(), flange=.02, h=3e-4):
    """A flat piece on the plane with bends along its edges; height(u, v) is the distance from the plane. Its edges are folded back by flange."""
    v, f = banded(spaced(outline, .03), (0, *rows), holes, step=.03); u, w = v.T; at = lambda u, w: plane.at(np.stack([u, w], 1), height(u, w))
    n = np.cross(at(u + h, w) - at(u - h, w), at(u, w + h) - at(u, w - h)); n /= np.linalg.norm(n, axis=1, keepdims=True)
    return to_object(name, at(u, w), n, plane.at(v), np.tile(plane.n, (len(v), 1)), f, material, flange)


def plate(name, plane, height, signs, screws, shade=lambda v: 0 * v + 1):
    """The plate with its screws, sorted by material. shade(v) darkens the yellow by height. The screws are lower than 3 mm: that is where the light over the plate is measured (bus.py)."""
    on = lambda o, x, y: (np.asarray(o) + (x - 220, y - height / 2)) / 1000; flat = lambda h: lambda u, v: 0 * u + h
    # the black piece is what the plate is screwed to: it closes the gap to the body, which is round
    out = {'plate_yellow': [raised(f'{name}_sheet', plane, box(.2200, height / 2000, .010), flat(SHEET), 'plate_yellow', (), (), .0012)],
           'plastic_black': [raised(f'{name}_back', plane, box(.2080, height / 2000 - .012, .006), flat(SHEET - .0015), 'plastic_black', (), (), .02)]}
    pieces = {'plate_yellow': [], 'sign_black': []}
    for outlines, x, y in signs:                            # pressed out of the metal: only the flat top is black, the slope around it stays yellow
        o = [on(q, x, y) for q in outlines]; v, f, _ = solid(name, o, TOP - 2 * SLOPE - 1e-5, TOP, SLOPE, None, -SLOPE); pieces['plate_yellow'].append((v, [q for q in f if (v[list(q), 2] < TOP - 1e-5).any()]))
        v, f = fill(o[0], o[1:], .03); pieces['sign_black'].append((np.column_stack([v, np.full(len(v), TOP)]), f))      # the ready top of solid() has long thin triangles, which show as cracks
    for material, made in pieces.items():
        start = np.cumsum([0] + [len(v) for v, _ in made]); v = np.concatenate([v for v, _ in made]); f = [[i + k for i in q] for (_, faces), k in zip(made, start) for q in faces]; used = np.unique(np.concatenate(f)); v = v[used]
        out.setdefault(material, []).append(kit.sharp(kit.mesh(f'{name}_{material}', plane.at(v[:, :2], v[:, 2]).tolist(), [tuple(np.searchsorted(used, q).tolist()) for q in f], material, smooth=True), 32))
    u, v = (a.ravel() for a in np.meshgrid(np.linspace(-.22, .22, 23), np.linspace(-height / 2000, height / 2000, 45)))
    for o in out['plate_yellow']:
        kit.tone(o, plane.at(np.stack([u, v], 1), SHEET), shade(v))
    kit.bright(out['plate_yellow'], .3)
    cap = [(.0110, 0), (.0110, .0010), (.0104, .0019), (.0087, .0026), (.0056, .0029), (.0051, .0024), (0, .0024)]      # about 22 mm wide in the photos
    out['wheel_steel'] = [kit.turned(f'{name}_screw{i}', plane.at(on((0, 0), x, y), SHEET)[0], cap, 'wheel_steel', segments=28, axis=plane.n) for i, (x, y) in enumerate(screws)]
    return out


def build():
    # the rows around the hole, which the plate hides, hold its soft shadow; light comes from above, so it is wider below the plate
    pad = raised('plate_pad', FRONT, PAD, lambda u, v: .010 * (edge(PAD, u, v, .010) - 1), 'paint_blue', (.0010, .0025, .0045, .0070, .0100), [(spaced(box(.206, .056, .006), .03), (0, .0125, .0155, .0185))], .050); kit.bright([pad], .2)
    p = np.array([v.co for v in pad.data.vertices]); u, v = (p - FRONT.m) @ FRONT.u, (p - FRONT.m) @ FRONT.v; away = np.hypot(np.clip(np.abs(u) - .220, 0, None), np.clip(np.abs(v + .002) - .070, 0, None)); kit.tone(pad, p, 1 - .7 * np.exp(-away / .005))
    bar = lambda v: 1 - .8 * np.clip((v - .01) / .10, 0, 1) ** 1.5       # the chrome bar above keeps the light of the lamps from the upper part
    front, rear = plate('plate_front', FRONT, *FRONT_SIGNS), plate('plate_rear', REAR, *REAR_SIGNS, bar)
    for material in front:
        kit.join(f'plates_{material}', front[material] + rear[material])
