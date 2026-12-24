"""The space around the driver: lining of walls, pillars and ceiling, floor, steps at the front door, partition behind the driver, cabinet behind the door, and small things on the walls.
Floor and steps were read from interior photos; what lies behind the driver's area is in saloon.py."""
import numpy as np

import kit
import shell
import sizes as s
from dashboard import Plane, back, box, knob, picture, pipe, rim, sheet, slab, vent
from lines import LINE, join, rounded
from panels import windows
from skin import fill, offset, ramp

F = s.CAB_FLOOR
STAIR = -.43                                         # left edge of the steps
PODIUM = 1.62                                        # floor below the passengers' seats
BACK = 2.90                                          # s where the lining ends (X 4.2)
CABINET_DOOR = Plane((4.7502, -.785, 2.225), (1, 0, 0), (0, 1, 0))      # the upper one, 0.65 x 0.49 m


def depth(a, b):
    """How far the lining lies inside the body: over the side windows it stands out like a shelf, along the roof it leaves room for the ducts."""
    side = ramp(1.44, 1.66, a) * ramp(2.470, 2.590, b) * (1 - ramp(3.16, 3.40, b)); return -.080 - .081 * side * (1 - .45 * ramp(2.80, 3.00, b)) - .020 * ramp(3.20, 3.45, b)      # deeper than the gaps of the body (FLOOR in skin.py)


def lining():
    pillar = offset(LINE['pillar_front'], -.022); pillar = pillar[(pillar[:, 1] > 1.52) & (pillar[:, 1] < 3.02)][::-1]
    outline = join((0, 3.172), (.60, 3.176), (1.00, 3.170), (1.14, 3.150), (1.27, 3.10), pillar[::-1][::6], (1.262, 1.50), (1.262, F), (BACK, F), (BACK, shell.T_TOP), (0, shell.T_TOP)); made = []
    for side in (1, -1):
        if side > 0:
            holes = [rounded([(2.250, 2.450), (1.510, 2.450), (1.476, 1.640), (2.254, 1.640)], .035)]
        else:
            holes = [offset(np.concatenate([o := np.asarray(w.outline, float), o[:1]]), .006 * np.sign(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(o, np.roll(o, -1, 0)))))[:-1] for w in windows() if w.name == 'door_glass']
            holes = [h[(np.linalg.norm(h - np.roll(h, 1, 0), axis=1) > .004)] for h in holes]; outline = outline.copy(); k = int(np.flatnonzero((outline == (1.262, F)).all(1))[0]); outline = join(outline[:k], (1.262, .41), (2.36, .41), (2.36, F), outline[k + 1:])      # down beside the steps
        v, f = fill(outline, holes, .090); n = shell.normal(side * v[:, 0], v[:, 1]); n = np.where((v[:, 1] > 3.4) & (n[:, 2] < 0), -1, 1)[:, None] * n      # in the middle of the roof the surface is folded, and its normals point down there
        p = shell.point(side * v[:, 0], v[:, 1]) + n * depth(*v.T)[:, None]; made.append(kit.mesh('lining', p.tolist(), (f[:, ::-1] if side > 0 else f).tolist(), 'in_light', smooth=True))
        for h in holes:                              # the edge around a window
            n = len(h); i = np.arange(n); j = (i + 1) % n; q = np.concatenate([shell.point(side * h[:, 0], h[:, 1], d) for d in (depth(*h.T), np.full(n, -.016))]); made.append(kit.mesh('reveal', q.tolist(), np.stack([i, j, j + n, i + n], 1).tolist(), 'in_black', smooth=True))
    for o in made:
        kit.sharp(o, 42)
    for group in [[o for o in made if o.data.materials[0].name == m] for m in ('in_light', 'in_black')]:
        kit.join('cab_lining', group)


def on_lining(a, b, up=.0):
    """A plane on the lining at (s, t); s has the sign of the side."""
    q, e, g = (shell.point(x, y, depth(np.array([abs(x)]), np.array([y])))[0] for x, y in ((a, b), (a + .02, b), (a, b + .02))); n = np.cross(g - q, e - q); n *= -np.sign(n @ shell.normal(a, b)[0]); return Plane(q + n / np.linalg.norm(n) * up, n, (q - e))


def wood(name, corners, along, step=.12):
    """A flat piece of floor or step: four corners in space, turning to the left when seen from above or from the front. along: index of the axis the planks run along."""
    a, b, c, d = np.asarray(corners, float); n, m = (max(1, int(np.ceil(np.linalg.norm(e) / step))) for e in (b - a, d - a)); u, v = (g.ravel()[:, None] for g in np.meshgrid(np.arange(n + 1) / n, np.arange(m + 1) / m)); p = (a * (1 - u) + b * u) * (1 - v) + (d * (1 - u) + c * u) * v
    k = lambda i, j: j * (n + 1) + i; o = kit.mesh(name, shell.indoors(p).tolist(), [(k(i, j), k(i + 1, j), k(i + 1, j + 1), k(i, j + 1)) for j in range(m) for i in range(n)], 'in_wood')
    across = [i for i in range(3) if i != along]; flat = min(across, key=lambda i: np.ptp(p[:, i])); return kit.uvs(o, np.stack([p[:, next(i for i in across if i != flat)], p[:, along]], 1) / 1.2)


def edge(name, a, b, wide=.034, high=.010):
    """The strip on the edge of a step, from a to b: two metal lines with rubber between them; the step lies to the left of it."""
    a, b = np.array(a, float), np.array(b, float); d = (b - a) / np.linalg.norm(b - a); side = np.cross((0, 0, 1), d); P = Plane((a + b) / 2 + side * (wide / 2 - .004), (0, 0, 1), d); long = np.linalg.norm(b - a) / 2
    return [slab(name, P, box(long, wide / 2, .003, n=2), -.022, high * .4, 'in_rubber', .003, 1), *(slab(name, P.part(0, v), box(long, .0045, .001, n=2), -.002, high * .6, 'in_silver', .001, 1) for v in (.0125 - wide / 2 + .0045, wide / 2 - .0055))]


def floors():
    made = [wood('floor', [(4.30, 1.21, F), (4.30, STAIR, F), (5.58, STAIR, F), (5.58, 1.21, F)], 0), wood('floor', [(5.58, 1.21, F), (5.58, -.80, F), (5.95, -.80, F), (5.95, 1.21, F)], 0), wood('floor', [(5.675, -.80, F), (5.675, -1.20, F), (5.95, -1.20, F), (5.95, -.80, F)], 0)]
    treads = [(STAIR, F - .20), (-.68, F - .40), (-.93, F - .60)]                                                  # Y of the riser, height of the tread below it
    for i, (y, z) in enumerate(treads):
        end = treads[i + 1][0] if i < 2 else -1.215; made += [wood('tread', [(4.76, y, z), (4.76, end, z), (5.675, end, z), (5.675, y, z)], 0), wood('riser', [(4.76, y, z), (5.675, y, z), (5.675, y, z + .20), (4.76, y, z + .20)][::-1], 0)]
    made += [wood('well', [(5.575, STAIR, F), (5.575, -.80, F), (5.575, -.80, F - .62), (5.575, STAIR, F - .62)][::-1], 1), wood('well', [(5.675, -.79, F), (5.675, -1.215, F), (5.675, -1.215, F - .62), (5.675, -.79, F - .62)][::-1], 1)]
    # up to the saloon
    a, b = 4.89, 4.62; h = (1.50 - F) / 3
    for x, back, z in ((a, b, F + h), (b, 4.34, F + 2 * h), (4.34, 4.15, F + 3 * h)):
        made += [wood('tread', [(back, .40, z), (back, STAIR, z), (x, STAIR, z), (x, .40, z)], 0), wood('riser', [(x, STAIR, z - h), (x, .40, z - h), (x, .40, z), (x, STAIR, z)], 1)]
    made += [wood('podium', [(4.48, .40, F), (4.48, 1.20, F), (4.48, 1.20, PODIUM), (4.48, .40, PODIUM)], 1), wood('podium', [(4.15, .40, F + h), (4.48, .40, F + h), (4.48, .40, PODIUM), (4.15, .40, PODIUM)][::-1], 0), wood('podium', [(4.15, 1.20, PODIUM), (4.15, .40, PODIUM), (4.48, .40, PODIUM), (4.48, 1.20, PODIUM)], 0)]
    kit.join('cab_floor', made)
    strips = [edge('strip', (4.30, STAIR, F), (5.59, STAIR, F)), edge('strip', (5.59, STAIR, F), (5.59, -.80, F)), edge('strip', (5.59, -.80, F), (5.685, -.94, F)), edge('strip', (5.685, -.94, F), (5.685, -1.17, F)), edge('strip', (4.76, -.68, F - .20), (5.67, -.68, F - .20)), edge('strip', (4.76, -.93, F - .40), (5.67, -.93, F - .40)),
              *(edge('strip', (x, STAIR + .03, z), (x, .40, z)) for x, z in ((a, F + h), (b, F + 2 * h), (4.34, F + 3 * h))), edge('strip', (4.48, .40, PODIUM), (4.48, 1.19, PODIUM))]
    a, b = [o[0] for o in strips], sum((o[1:] for o in strips), []); kit.join('cab_strips', a); kit.join('cab_strips', b)


def partition():
    """Behind the driver: a frame of light tube with a dark panel. Behind the front door: a tall cabinet."""
    x = 4.445; pipe('partition_frame', [(x, .335, PODIUM), (x, .335, 2.515), (x, 1.135, 2.515), (x, 1.135, PODIUM)], .0165, 'in_light', .085, 14)
    P = Plane((x, .735, 2.075), (1, 0, 0), (0, 1, 0)); slab('partition_panel', P, box(.375, .385, .05), -.012, .012, 'in_black', .005, .10); slab('partition_panel_back', Plane((x, .735, 2.075), (-1, 0, 0), (0, -1, 0)), box(.375, .385, .05), .010, .012, 'in_black', .002, .10)
    B = kit.box('cabinet', (4.24, 4.75), (-1.19, -.44), (F - .62, 2.50), 'in_grey', .012); C = CABINET_DOOR; slab('cabinet_up', C, box(.325, .245, .008), 0, .004, 'in_grey', .002); picture('cabinet_sign', C.part(-.250, -.195, h=.0045), .060, .027, 'sign')
    slab('cabinet_lock', C.part(-.290, .02), box(.013, .030, .005), 0, .010, 'in_black', .002); q = Plane((4.7502, -.785, 1.76), (1, 0, 0), (0, 1, 0)); slab('cabinet_low', q, box(.325, .200, .008), 0, .004, 'in_grey', .002)
    kit.join('cabinet_slots', [slab('slot', q.part(-.17, v), box(.125, .006, .003, n=2), .003, .0046, 'in_deep', .0005) for v in np.linspace(-.120, .150, 9)])
    pipe('door_rail', [(4.90, -.395, F), (4.90, -.395, 1.89), (4.90, -.530, 1.89)], .0155, 'in_light', .055); box_low = kit.box('podium_right', (4.15, 4.74), (-1.19, STAIR), (F - .62, PODIUM - .30), 'in_grey', .01)


def guide_seat():
    """The guide's folding seat in front of the cabinet, folded up. A simple one: only its back shows above the dashboard."""
    P = Plane((4.765, -.612, 1.880), (1, 0, .07), (0, 1, 0)); slab('guide_seat', P, rounded([(-.175, -.29), (.175, -.29), (.150, .29), (-.150, .29)], [.03, .03, .085, .085], 6), -.010, .070, 'in_leather', .024)
    rim('guide_seam', P, rounded([(-.112, -.26), (.112, -.26), (.098, .245), (-.098, .245)], [.03, .03, .06, .06], 5), .0024, .068, .0712, 'in_deep'); slab('guide_seat', Plane((4.850, -.612, 1.600), (1, 0, -.05), (0, 1, 0)), rounded([(-.180, -.20), (.180, -.20), (.180, .19), (-.180, .19)], .05, 5), -.010, .085, 'in_leather', .024)


def on_the_walls():
    made = []
    for side in (1, -1):                             # air outlets below the shelf over the window, and round lamps above the windscreen
        for i in range(6):
            vent(on_lining(side * (1.70 + .098 * i), 2.665, .001), .0270, 'in_light', 24, 'in_light')
        knob('lamp_ring', on_lining(side * 1.02, 3.30, .001), (0, 0), [(.036, 0), (.035, .005), (.028, .006), (.026, .002)], 'in_silver', 28); knob('lamp_glass', on_lining(side * 1.02, 3.30, .001), (0, 0), [(.027, .002), (0, .004)], 'in_light', 20)
    P = on_lining(2.03, 2.965); sign = kit.picture('sign', P.at([(-.150, .068), (.150, .068), (.150, -.068), (-.150, -.068)]), 'sign', cells=(4, 8))
    for v in sign.data.vertices:                                        # the wall is hollow there: a flat sign would sink into it or cast a dark patch on it
        a, b = shell.on_side(v.co.x, v.co.z).T; v.co = shell.point(a, b, depth(a, b) - .0025)[0]
    picture('sticker', on_lining(2.50, 2.38, .002), .050, .040, 'sticker')
    V = on_lining(-1.86, 2.90, .001); knob('valve', V, (0, 0), [(.052, 0), (.052, .010), (.046, .014), (.036, .014), (.034, .008)], 'in_yellow', 36); knob('valve_middle', V, (0, 0), [(.034, .008), (.030, .012), (.016, .013), (.014, .022), (0, .023)], 'in_red', 28)
    H = on_lining(2.52, 2.06, .001); slab('phone', H, box(.030, .108, .012), 0, .024, 'in_light', .006); slab('phone_rest', H, box(.022, .070, .008), .020, .042, 'in_light', .008)
    kit.turned('camera', on_lining(1.55, 3.06, .004).at((0, 0))[0], [(.030, 0), (.028, .012), (.018, .026), (0, .031)], 'in_light', 1, 24, axis=on_lining(1.55, 3.06).n)
    for t, material in ((1.790, 'in_seat_blue'), (1.722, 'in_light')):      # round stickers in the corner of the windscreen
        kit.turned('sticker_round', shell.point(-1.085, t, -.014)[0], [(.026, 0), (0, .0005)], material, 1, 20, axis=shell.normal(-1.085, t)[0])
    # the header above the windscreen: glossy black strip, screen with its light frame, red clock
    a = np.linspace(-1.12, 1.12, 40); at = lambda b, up: np.array([shell.point(x, b, depth(np.array([abs(x)]), np.array([b])) - up)[0] for x in a]); sheet('header_strip', np.stack([at(t, .0070) for t in (3.300, 3.330, 3.360, 3.385)], 1), 'in_gloss')      # the flat pieces of the lining stand out up to 5 mm there
    M = Plane((5.42, 0, 3.225), (-1, 0, -.10), (0, -1, 0)); slab('monitor_case', M, box(.205, .118, .008), -.035, 0, 'in_light', .004); back('monitor_case', M, box(.205, .118, .008), -.035, 'in_light'); picture('monitor', M, .198, .111, 'monitor', 'in_lit', h=.0012)
    p = at(3.343, .0090); picture('clock', Plane(p[25], np.cross(at(3.357, .0090)[25] - at(3.329, .0090)[25], p[26] - p[24]), (0, -1, 0)), .045, .014, 'clock', 'in_lit')
    # black blind over the driver's window
    y = shell.point(1.88, 2.44, -.085)[0, 1]; pipe('side_blind', [(4.85, y, 2.492), (5.575, y, 2.492)], .026, 'in_black', sides=18); slab('side_blind_cloth', Plane((5.212, y + .006, 2.448), (0, -1, 0), (1, 0, 0)), box(.345, .035, .004), -.004, .004, 'in_black', .002)
    for x in (4.845, 5.580):
        kit.box('side_blind_end', (x - .008, x + .008), (y - .034, y + .055), (2.455, 2.528), 'in_black', .004)


def build():
    lining()
    floors()
    partition()
    guide_seat()
    on_the_walls()
