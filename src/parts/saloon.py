"""The saloon around the seats: walls between the windows, floor, stairs of the middle door, luggage racks with their lamps, ceiling, screen, stickers on the rear window.
Shapes from photos. The lamps are on, so that the saloon shows through the dark glass."""
import numpy as np

import kit
import shell
import sizes as s
from dashboard import Plane, back, box, picture, pipe, slab
from letters import text
from lines import END, LINE, join, rounded
from panels import rear_panel, windows
from seats import INNER, LEFT, OUTER, PODIUM, RIGHT
from skin import fill, offset, patch

FRONT, BACK = 4.20, -5.98                            # X where the driver's area begins and of the rear wall
AISLE, EDGE = 1.50, .225                             # height of the floor in the aisle and half its width
STAIRS = s.MIDDLE_DOOR                               # X of the stairs on the right side
CEILING, STEP_UP = 3.452, -4.72                      # behind this X the aisle is as high as the podium


def flat(name, corners, material, step=.34):
    """A flat piece with points for the light: four corners, turning to the left for someone who looks at it."""
    a, b, c, d = np.asarray(corners, float); n, m = (max(1, int(np.ceil(np.linalg.norm(e) / step))) for e in (b - a, d - a)); u, v = (g.ravel()[:, None] for g in np.meshgrid(np.arange(n + 1) / n, np.arange(m + 1) / m))
    p = (a * (1 - u) + b * u) * (1 - v) + (d * (1 - u) + c * u) * v; k = lambda i, j: j * (n + 1) + i; o = kit.mesh(name, shell.indoors(p, .05).tolist(), [(k(i, j), k(i + 1, j), k(i + 1, j + 1), k(i, j + 1)) for j in range(m) for i in range(n)], material)
    if material == 'in_wood':
        side = min(range(3), key=lambda i: np.ptp(p[:, i])); kit.uvs(o, p[:, [(1, 2), (2, 0), (1, 0)][side]] / 1.2)
    return o


def swept(name, line, x, material, side=1, angle=35):
    """A section [(y, z), ...] drawn along the bus through the places x; its face lies on the left of its direction for someone who looks to the rear, on the left side of the bus."""
    q = np.asarray(line, float); m = len(q); v = [(a, side * y, z) for a in x for y, z in q]; f = [(i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j)[::-side] for i in range(len(x) - 1) for j in range(m - 1)]
    return kit.sharp(kit.mesh(name, v, f, material, smooth=True), angle)


def walls():
    """The lining between and below the windows, all the way around the rear, and the edges of the windows."""
    glass = [np.asarray(w.outline, float) for w in windows() if w.name == 'side_glass' and np.min(np.asarray(w.outline)[:, 0]) > 2]; clean = lambda h: h[np.linalg.norm(h - np.roll(h, 1, 0), axis=1) > .008]; closed = lambda h: np.concatenate([h, h[:1]])
    plain = [clean(np.clip(h, (2.96, 0), (99, 9))) for h in glass]; moved = lambda h, d: offset(closed(h), d * np.sign(np.sum(h[:, 0] * np.roll(h[:, 1], -1) - np.roll(h[:, 0], -1) * h[:, 1])))[:-1]; holes, outer = [moved(h, .007) for h in plain], [moved(h, -.004) for h in plain]; rear = next(np.asarray(w.outline, float) for w in windows() if w.name == 'rear_glass'); rear = rear[rear[:, 0] < END]; rear = join((END, rear[0, 1]), rear, (END, rear[-1, 1])); turn = 12.84
    # the lining lies a little deeper than the gaps of the body (.055), or it would show in them
    for side in (1, -1):                             # black behind the glass, as in the photos: in front of the lining of the driver's area and above the racks
        for a, b, low in ((1.44, 2.215, 2.60), (2.215, 2.966, 2.385), (2.966, 12.86, 3.095)):
            v, f = fill([(a, low), (b, low), (b, 3.42), (a, 3.42)], (), .12 if a < 2.9 else .32); kit.mesh('backing', shell.point(side * v[:, 0], v[:, 1], -.050).tolist(), (f if side > 0 else f[:, ::-1]).tolist(), 'in_deep', smooth=True)
        for outline, cut, step in ((join((2.90, PODIUM), (turn, PODIUM), (turn, 3.42), (2.90, 3.42)), holes, .30), (join((turn, PODIUM), (END, PODIUM), rear, (END, 3.42), (turn, 3.42)), [], .11)):
            v, f = fill(outline, cut, step); kit.mesh('wall', shell.point(side * v[:, 0], v[:, 1], -.058).tolist(), (f[:, ::-1] if side > 0 else f).tolist(), 'in_light', smooth=True)
        for h, o in zip(holes, outer):               # from behind the folded edge of the black glass to the lining
            n = len(h); i = np.arange(n); j = (i + 1) % n; q = np.concatenate([shell.point(side * h[:, 0], h[:, 1], -.059), shell.point(side * h[:, 0], h[:, 1], -.047), shell.point(side * o[:, 0], o[:, 1], -.046)]); kit.sharp(kit.mesh('window_edge', q.tolist(), np.concatenate([np.stack([i, j, j + n, i + n], 1)[:, ::-side] + n * m for m in (0, 1)]).tolist(), 'in_black', smooth=True), 40)


def floor():
    a, b = STAIRS; flat('aisle', [(STEP_UP, EDGE, AISLE), (STEP_UP, -EDGE, AISLE), (FRONT, -EDGE, AISLE), (FRONT, EDGE, AISLE)], 'in_wood', .23); flat('aisle', [(-6.094, EDGE, PODIUM), (-6.094, -EDGE, PODIUM), (STEP_UP, -EDGE, PODIUM), (STEP_UP, EDGE, PODIUM)], 'in_wood')
    flat('aisle', [(-6.066, .58, PODIUM), (-6.066, -.58, PODIUM), (BACK, -.58, PODIUM), (BACK, .58, PODIUM)], 'in_wood')                   # up to the rear wall, or the blue body shows below it
    flat('aisle_step', [(STEP_UP, EDGE, AISLE), (STEP_UP, EDGE, PODIUM), (STEP_UP, -EDGE, PODIUM), (STEP_UP, -EDGE, AISLE)], 'in_wood')
    for side, parts in ((1, [(BACK, FRONT)]), (-1, [(BACK, b), (a, FRONT)])):
        for x0, x1 in parts:
            order = lambda c: c if side > 0 else c[::-1]; flat('podium', order([(x0, side * 1.21, PODIUM), (x0, side * EDGE, PODIUM), (x1, side * EDGE, PODIUM), (x1, side * 1.21, PODIUM)]), 'in_wood')
            flat('podium_side', order([(max(x0, STEP_UP), side * EDGE, PODIUM), (max(x0, STEP_UP), side * EDGE, AISLE), (x1, side * EDGE, AISLE), (x1, side * EDGE, PODIUM)]), 'in_grey', .5)
            kit.box('podium_edge', (max(x0, STEP_UP), x1), (side * (EDGE - .004), side * (EDGE + .022)), (PODIUM - .002, PODIUM + .008), 'in_silver')
    for y0, y1, z in ((-1.21, -EDGE, PODIUM), (-EDGE, EDGE, AISLE), (EDGE, 1.21, PODIUM)):                       # below the floor, where it ends at the driver's area
        flat('floor_front', [(FRONT, y0, .42), (FRONT, y1, .42), (FRONT, y1, z), (FRONT, y0, z)], 'in_rubber', .6)
    # the stairs of the middle door, a shut door at their end, a rail in front of them and a panel behind them
    steps = [(-EDGE, AISLE), (-.50, AISLE - .24), (-.77, AISLE - .48), (-1.19, AISLE - .72)]
    for (y0, z0), (y1, z1) in zip(steps, steps[1:]):
        flat('stair', [(b, y0, z0), (b, y0, z1), (a, y0, z1), (a, y0, z0)], 'in_wood'); flat('stair', [(b, y0, z1), (b, y1, z1), (a, y1, z1), (a, y0, z1)], 'in_wood')
    for x, sign in ((a, -1), (b, 1)):
        c = [(x, -EDGE, AISLE - .72), (x, -1.20, AISLE - .72), (x, -1.20, PODIUM), (x, -EDGE, PODIUM)]; flat('stair_side', c if sign < 0 else c[::-1], 'in_grey', .5)
    flat('stair_door', [(a, -1.192, AISLE - .72), (b, -1.192, AISLE - .72), (b, -1.192, PODIUM), (a, -1.192, PODIUM)], 'in_light', .25)
    P = Plane((b - .035, -.70, 2.03), (1, 0, 0), (0, 1, 0)); slab('stair_panel', P, box(.42, .36, .05), -.012, .012, 'in_leather', .005, .12); slab('stair_panel', Plane(P.m, (-1, 0, 0), (0, -1, 0)), box(.42, .36, .05), .010, .012, 'in_leather', .002, .12)
    for x in (b - .035, a + .03):
        pipe('stair_rail', [(x, -.262, PODIUM), (x, -.262, 2.44 if x < a else 2.36), (x, -1.145, 2.44 if x < a else 2.36), (x, -1.145, PODIUM)], .0165, 'in_light', .09, 12)


RACK = [(1.176, 3.112), (1.125, 3.072), (1.045, 3.052), (.90, 3.058), (.76, 3.072), (.695, 3.086), (.655, 3.108), (.632, 3.140), (.626, 3.180)]        # its underside, from the wall inwards
LIP = [(.626, 3.180), (.616, 3.184), (.612, 3.196), (.616, 3.208), (.630, 3.212)]                                                                       # the bright rail along its edge
INSIDE = [(.630, 3.212), (.680, 3.206), (.760, 3.300), (.715, 3.392), (.668, 3.410)]                                                                   # mostly in the dark
LAMP = [(.668, 3.392), (.650, 3.372), (.622, 3.372), (.600, 3.390), (.594, 3.428)]                                                                     # the light strip between rack and ceiling

CAP = [(.674, 3.396), (.654, 3.362), (.618, 3.362), (.592, 3.386), (.586, 3.432)]


def racks():
    x = np.linspace(-5.62, FRONT - .02, 25); middle = np.array([.60, .52, .30, 0, -.30, -.52, -.60]); swept('ceiling', [(y, CEILING + .040 * (1 - (y / .6) ** 2)) for y in middle], [BACK, -5.8, *x, FRONT], 'in_light')
    for side in (1, -1):
        rail = kit.box('curtain_rail', (x[0] + .02, x[-1] - .02), (side * 1.105, side * 1.174), (3.036, 3.108), 'in_rack'); kit.bright([rail], .11)
        for line, name, material in ((RACK, 'rack', 'in_rack'), (LIP, 'rack_rail', 'in_silver'), (INSIDE, 'rack_inside', 'in_light'), (LAMP, 'lamp', 'in_lamp')):
            o = swept(name, line, x, material, side); kit.bright([o] if name == 'rack' else [], .11)      # light of the reading lamps and from the seats, which the calculation hardly finds
        swept('ceiling_side', [(.668, 3.410), (.60, CEILING)], x[::4], 'in_light', side); swept('ceiling_end', [(1.10, 3.40), (.90, 3.42), (.60, CEILING)], [BACK, -5.8, x[0]], 'in_light', side)
        end = join(RACK, LIP[1:], INSIDE[1:], (.90, 3.445), (1.13, 3.36)); c = end.mean(0); n = len(end)                                                    # both ends are closed
        for at, way in ((x[0], -1), (x[-1], 1)):
            small = c + (end - c) * (.86, .80); v = [(at + .040 * way, side * y, z) for y, z in small] + [(at, side * y, z) for y, z in end]; turn = way * side; kit.mesh('rack_end', v, [(i, (i + 1) % n, n + (i + 1) % n, n + i)[::turn] for i in range(n)], 'in_light')
            v, f = fill(small, (), .10); kit.mesh('rack_end', [(at + .040 * way, side * y, z) for y, z in v], f[:, ::turn].tolist(), 'in_light')
        for at in np.linspace(x[0] + .045, x[-1] - .045, 8):                                                                                       # the caps between the pieces of the light strip, with a small blue lamp
            swept('lamp_cap', CAP, (at - .045, at + .045), 'in_grey', side); q = np.array([(.6535, 3.3612), (.6185, 3.3612)])
            swept('lamp_night', q, (at - .020, at + .020), 'in_night', side)
        for at, way in ((x[0], -1), (x[-1], 1)):
            v = [(at, side * y, z) for y, z in CAP]; f = tuple(range(len(v))); kit.mesh('lamp_end', v, [f[::-1] if way * side > 0 else f], 'in_grey')
    # above the entrance: from the ceiling and the racks up to the lining of the driver's area
    t = np.linspace(3.24, shell.T_TOP, 24); outer = shell.point(np.full(24, 2.90), t, -.085)[:-1, 1:]; y = np.linspace(1.16, 0, 24)[:-1]; inner = np.stack([y, np.interp(y, [0, .30, .52, .60, 1.16], [CEILING + .038, CEILING + .028, CEILING + .008, CEILING - .004, 3.20])], 1); right = lambda q: q[::-1] * (-1, 1)
    v, f = fill(np.concatenate([outer, right(outer), right(inner)[::-1], inner[::-1]]), (), .08); kit.mesh('header', [(FRONT + .002, *q) for q in v], f.tolist(), 'in_light')      # even triangles: single ones are too bright by chance


def service():
    """Below the racks, one for each pair of seats: an oval with two air outlets, a loudspeaker and two reading lamps."""
    oval = lambda a, b, n=26: np.stack([a * np.sign(np.cos(w)) * np.abs(np.cos(w)) ** .8, b * np.sin(w)], 1) if (w := np.arange(n) * 2 * np.pi / n) is not None else None
    for side, rows in ((1, LEFT), (-1, RIGHT)):
        for x in rows:
            P = Plane((x + .20, side * 1.015, 3.055), (0, side * .06, -1), (1, 0, 0)); slab('unit', P, oval(.155, .070), -.012, .016, 'in_black', .006, .06); slab('unit_mesh', P, oval(.060, .036, 16), .014, .0175, 'in_grey', .001, .08)
            for u in (-1, 1):
                w = np.linspace(-.95, .95, 7); lamp = np.concatenate([np.stack([.092 * np.sin(w), u * (.022 + .034 * np.cos(w))], 1), np.stack([.080 * np.sin(w), u * (.022 + .020 * np.cos(w))], 1)[::-1]]); v = P.at(lamp, .0172); n = len(w)
                f = [(i, i + 1, 2 * n - 2 - i, 2 * n - 1 - i) for i in range(n - 1)]; o = kit.mesh('unit_lamp', v.tolist(), f, 'in_warm'); o.data.calc_loop_triangles()
                if o.data.polygons[0].normal.dot(P.n.tolist()) < 0: o.data.flip_normals()


def ceiling():
    """Air intake, two hatches and round vents, and the screen at the middle door."""
    down = lambda x, up=0.: Plane((x, 0, CEILING + .038 - up), (0, 0, -1), (1, 0, 0))
    for x, a, b in ((2.55, .36, .23), (-1.55, .38, .30), (-4.15, .38, .30)):
        slab('hatch', down(x), box(a, b, .05), 0, .016, 'in_light', .008, .2); slab('hatch_lid', down(x), box(a - .05, b - .05, .03), .012, .018, 'in_grey' if x > 0 else 'in_light', .003, .2)
        for v in np.linspace(-.13, .13, 6) if x < 0 else ():
            slab('slot', down(x).part(0, v), box(a - .09, .010, .009, n=2), .016, .0186, 'in_deep', .001, .5)
    for x in (.75, .20, -2.75):
        kit.turned('vent', (x, 0, CEILING + .040), [(.090, 0), (.088, .012), (.070, .020), (.060, .014), (.030, .018), (0, .018)], 'in_light', 1, 28, axis=(0, 0, -1))
    M = Plane((.10, -.80, 2.875), (-1, 0, -.10), (0, -1, 0)); slab('screen_case', M, box(.262, .162, .012), -.035, 0, 'in_light', .005, .2); back('screen_case', M, box(.262, .162, .012), -.035, 'in_light'); picture('screen', M, .247, .140, 'monitor', 'in_lit', h=.0012); kit.box('screen_arm', (.105, .150), (-.84, -.76), (3.0, 3.10), 'in_grey')


def behind_the_rear_window():
    """The stickers on the glass."""
    on = lambda up: lambda a, b: rear_panel(a, b) + up
    patch('rear_sticker', rounded([(END - .665, 3.178), (END - .395, 3.178), (END - .395, 3.232), (END - .665, 3.232)], .006, 4), 'sign_white', on(.0016), flange=0); at = np.array([3.205]); text('rear_sticker_text', 'EMERGENCY EXIT', (END - .53, 3.205), .0196, 'sign_red', float(rear_panel(END, at)[0]) + .0030, .235)
    for side in (1, -1):
        patch('rear_strip', rounded([(END - .795, 3.075), (END - .765, 3.075), (END - .765, 3.215), (END - .795, 3.215)], .004, 3), 'sign_white', on(.0016), side, flange=0)


def build():
    walls()
    floor()
    racks()
    service()
    ceiling()
    behind_the_rear_window()
