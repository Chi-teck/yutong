"""The body shell in its colours: walls, roof, black front and side areas, bumpers, engine cover, windows.

One smooth surface (shell.py) cut along the lines traced from the photos (lines.json) and along the gaps and windows of panels.py.
"""
from functools import cache

import numpy as np

import roof
import shell
import sizes as s
from kit import bright
from lines import BOTTOM, END, LINE, corner, dotted, join
from panels import BELT_START, SHOULDER, COVER_EDGE, cover_edge, CROWN, EXHAUST_HOLE, FOG, FOG_HOLLOW, FOG_OPENING, FOG_TRIM, fog_level, FRONT_GAP as GAP, GRILLE, GRILLE_BEVEL, GRILLE_HOLLOW, GRILLE_TURN, LAMP_HOLLOW, PAD_OPENING, PLATE_HOLLOW, REAR_CROWN, RIDGES, glass_top, front_gaps, gap, rear_gaps, rear_panel, round_level, ROUND_OPENING, side_gaps, side_holes, windows
from skin import Region, distance, inside, map_out, offset, ramp

SKIRT = [(13.319, .4742), (13.20, .471), (13.05, .466), (12.90, .459), (12.75, .449), *(p for p in LINE['rear_skirt'] if p[0] < 12.6)]
SKIRT = np.stack([np.linspace(13.319, 12.0131, 66), np.interp(np.linspace(13.319, 12.0131, 66), *np.array(SKIRT)[::-1].T)], 1)     # lower edge behind the rear wheels


LEDGE = np.concatenate([LINE['tail_outer'], LINE['cover_low'][1:]])       # lower edge of the lamps and the engine cover in one line


def top_of_bumper(x):
    """t of the upper edge of the front bumper at each s."""
    line = join(LINE['bumper_top'], LINE['lamp_low'][::-1][1:], LINE['door_low'][::-1]); return np.interp(x, line[:, 0], line[:, 1])


def slope(k):
    """From 0 to 1: nearly straight, with short round ends."""
    k = np.clip(k, 0, 1); return .55 * k + .45 * ramp(0, 1, k)


def round_edge(d, high=.045):
    """From 1 at an edge to 0 at the distance high: a quarter of an ellipse."""
    return 1 - np.sqrt(1 - (1 - np.clip(d / high, 0, 1)) ** 2)


def closed(outline):
    return np.concatenate([outline, outline[:1]])


def evened(x0, x1, t0, t1, blur, x_end=np.inf, step=.002):
    """For a function of (s, t) that gives the depth of a hollow: works it out once on a grid between these borders and evens it out over blur metres, so that
    reflections see no corners. The hollow must end before the borders, except at x_end, the middle of the bus."""
    def wrap(depth):
        @cache
        def grid():
            x, t = np.arange(x0, x1, step), np.arange(t0, t1, step); g = [v.ravel() for v in np.meshgrid(x, t, indexing='ij')]; n = int(round(2.6 * blur / step))
            deep = depth(*g).reshape(len(x), len(t)); w = np.exp(-(np.arange(-n, n + 1) * step / blur) ** 2 / 2); w /= w.sum()
            for axis in (0, 1):
                deep = np.apply_along_axis(np.convolve, axis, deep, w, 'same')
            return x, t, deep

        def read(x, t):
            a, b, deep = grid(); i, j = (np.clip((v - w[0]) / step, 0, len(w) - 1.001) for v, w in ((np.minimum(x, 2 * x_end - x), a), (t, b)))
            k, l = i.astype(int), j.astype(int); i, j = i - k, j - l
            return (deep[k, l] * (1 - i) + deep[k + 1, l] * i) * (1 - j) + (deep[k, l + 1] * (1 - i) + deep[k + 1, l + 1] * i) * j
        return read
    return wrap


# ---- how far each area stands out of the smooth surface

def hem(x):
    """t of the lower edge: the front bumper rises towards the middle."""
    return shell.T_BOTTOM + .075 * (1 - ramp(.85, 1.45, x))


def body(x, t):
    """Rounded lower edge, a ledge under the engine cover and the tail lamps, rounded edges of the rear pillars."""
    low = np.where(x > SKIRT[-1, 0], np.interp(x, *SKIRT[::-1].T), shell.T_BOTTOM)
    out = -.018 * round_edge(t - low)
    out = out - (.006 + .024 * ramp(13.2, 13.6, x)) * (1 - slope(distance(LEDGE, x, t) / .062)) * (1 - ramp(1.05, 1.45, t))
    return lamp_cup(x, t, out - lamp_hollow(x, t) + horn(x, t) + wheel_panels(x, t) - .012 * (1 - ramp(0, .035, distance(LINE['rear_pillar'], x, t))))


def lamp_cup(x, t, out):
    """The round lamp sits in a shallow cup that begins softly around it."""
    near = np.flatnonzero((x > 13.18) & (x < 13.38) & (t > .57) & (t < .78)); up, r = round_level(x[near], t[near]); k = np.clip((r - .0530) / .017, 0, 1)
    out[near] = up + (out[near] - up) * (1 - (1 - k) ** 2) * (up < out[near]) + (out[near] - up) * (up >= out[near]); return out


@evened(13.02, 13.47, .52, .85, .004)
def lamp_hollow(x, t):
    """A wedge-shaped hollow around the round rear lamp: it begins softly on the side and ends at a crease."""
    return .021 * ramp(13.14, 13.36, x) * inside(LAMP_HOLLOW, x, t) * slope(distance(closed(LAMP_HOLLOW), x, t) / .018)


def wheel_panels(x, t):
    """The panel around each wheel stands out below its upper edge, like a shoulder: most at its front end. It fades away downwards.
    The curve of the shoulder goes on 6 mm above its edge, inside the gap, because the normals are measured that far to both sides."""
    out = np.zeros(len(x))
    for ridge in RIDGES:
        down = np.interp(x, *ridge.T) - .006 - t; k = (x - ridge[0, 0]) / (ridge[-1, 0] - ridge[0, 0])
        size = np.where((k > 0) & (k < 1) & (down > -.006), .024 - .013 * k, 0)
        out += size * (1 - (1 - np.minimum(down / .024, 1)) ** 2) * (1 - ramp(.055, .38, down))
    return out


def calm(line, reach=.10):
    """The line without the small wobbles of tracing, which reflections would show, in steps of 1 cm."""
    line = np.asarray(line, float); run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))]); at = np.arange(-.3, run[-1] + .3, .01)
    ends = lambda v: np.interp(at, run, v) + np.where(at < 0, at * (v[3] - v[0]) / run[3], 0) + np.where(at > run[-1], (at - run[-1]) * (v[-1] - v[-4]) / (run[-1] - run[-4]), 0)
    p = np.stack([ends(v) for v in line.T], 1); w = np.exp(-np.linspace(-2, 2, int(4 * reach / .01) | 1) ** 2 / 2); w /= w.sum(); k = len(w) // 2
    return np.stack([np.convolve(v, w, 'valid') for v in p.T], 1)


SOFT_PILLAR = calm(LINE['rear_pillar'])


@evened(12.2, END + .3, 2.85, 4.12, .012, END)                  # again on a fine grid, or reflections show the steps of the coarse one
@evened(12.2, END + .3, 2.85, 4.12, .045, END, .008)
def horn(x, t):
    """The rear pillars swell towards the roof, so that the corner looks almost square from the side."""
    out = np.zeros(len(x)); near = np.flatnonzero((x > 12.4) & (t > 3.05) & (t < 3.95)); x, t = x[near], t[near]
    if len(near):
        back = -shell.normal(x, t)[:, 0]                      # only where the surface looks backwards: the roof stays straight
        out[near] = .045 * ramp(0, .60, back) * ramp(3.05, 3.50, t) * (1 - ramp(3.52, 3.92, t)) * (.6 + .4 * ramp(0, .20, distance(SOFT_PILLAR, x, t)))
    return out


def bumper(x, t):
    """Stands proud of the silver panel, with a rounded upper edge."""
    down = top_of_bumper(x) - t; low = hem(x)
    out = .013 - .030 * (1 - ramp(-.005, .05, down))
    return out * (1 - ramp(1.0, GAP - .02, x)) - .018 * round_edge(t - low) - fog_hollow(x, t)


@evened(.66, 1.34, .38, .86, .0104)
def fog_hollow(x, t):
    """The hollow around the fog lamp."""
    return .026 * inside(FOG_HOLLOW, x, t) * ramp(0, .030, distance(closed(FOG_HOLLOW), x, t)) * (.55 + .45 * ramp(.78, .92, x))


def fog_trim(x, t):
    """The black trim follows the hollow at its edge and goes back to a level face around the lamp, which looks straight ahead."""
    edge = bumper(x, t) - .003; level = np.minimum(edge, fog_level(x, t)); p = shell.point(x, t, level)
    return edge + (level - edge) * (1 - ramp(.060, .135, np.hypot(p[:, 1] - FOG[1], p[:, 2] - FOG[2])))


def chrome_strip(x, t):
    """A flat moulding that leans back a little, so that it mirrors the lamps and the roof; its lower edge stands out sharply."""
    low, high = (np.interp(x, *LINE[k].T) for k in ('chrome_low', 'chrome_top'))
    k = np.clip((t - low) / (high - low), 0, 1)
    return front_panel(x, low) * (1 - k) - .003 * k + .013 * (.35 + .65 * ramp(-.06, .12, k)) * np.sqrt(np.clip(1 - k ** 2.2, 0, 1))


def under(x, t):
    """The black strip below the bumper comes out to a rounded edge first and falls back below it."""
    d = distance(LINE['rear_edge'], END - np.abs(x - END), t); return -.012 - .55 * (np.sqrt((d - .027) ** 2 + .004 ** 2) - .004) * np.where(d < .027, 1, .35)


def tail_lamp(x, t):
    """Lies behind the bumper at its lower end."""
    return -.002 - .014 * (1 - ramp(.95, 1.35, t))


def front_panel(x, t):
    return -.006 - .012 * (1 - ramp(.75, 1.0, t)) * (1 - ramp(.8, 1.3, x))


def cover(x, t):
    """The engine cover bulges out, has a round upper edge, a shallow basin around the grilles, a bevel around each grille and a hollow for the plate."""
    x = END - np.abs(np.asarray(x, float) - END); return cover_sheet(x, t) - grille_bevel(x, t) - plate_hollow(x, t)


@evened(13.36, 13.94, 1.13, 1.92, .0030)
def grille_bevel(x, t):
    return .017 * inside(GRILLE_BEVEL, x, t) * slope(distance(closed(GRILLE_BEVEL), x, t) / .024)


@evened(13.94, END + .05, 1.17, 1.53, .0036, END)
def plate_hollow(x, t):
    """Deepest at the top, below the chrome handle."""
    return np.interp(t, [1.216, 1.49], [.009, .042]) * inside(PLATE_HOLLOW, x, t) * slope(distance(PLATE_HOLLOW[:-1], x, t) / .016) * slope((1.497 - t) / .010)


@evened(12.30, 12.88, 1.68, 2.24, .0030)
def side_grille_hollow(x, t):
    """The bevel around the small grille on the right side."""
    return .013 * inside(GRILLE_HOLLOW, x, t) * slope(distance(closed(GRILLE_HOLLOW), x, t) / .015)


@evened(13.40, END + .05, 1.95, 2.30, .0030, END)
def overhang(x, t):
    """Below its lower edge the panel under the rear window turns in and reaches down behind the engine cover, so that this band faces the ground."""
    top = np.interp(x, *LINE['cover_top'].T); drop = np.maximum(top - cover_edge(x), 1e-6)
    return .040 * (drop / .058) ** .8 * (1 - (1 - np.clip((top - t) / drop, 0, 1)) ** 1.6)


def cover_sheet(x, t):
    edge = ramp(13.12, 13.45, x); down = np.where(t > 1.8, distance(COVER_EDGE, x, t), 1)
    out = .012 * edge * ramp(0, .12, down) - .012 * edge * (1 - np.sqrt(1 - (1 - np.clip(down / .014, 0, 1)) ** 2))
    basin = join(LINE['recess'], (END + .1, 1.067), (END + .1, 1.9), (13.206, 1.9))
    depth = ramp(0, .085, distance(LINE['recess'], x, t)) * inside(basin, x, t) * (1 - ramp(1.15, 1.85, t))
    return out - .045 * depth - .028 * edge * (1 - ramp(0, .20, distance(LINE['cover_low'], x, t)))


HEM = np.stack([np.linspace(-.1, 1.45, 130), hem(np.linspace(-.1, 1.45, 130))], 1)


def regions():
    L = dict(LINE); seam = L['corner_seam'][-1:]; top = L['lamp_top']                      # silver, white and lamp meet in one point
    L['lamp_top'] = join(top[top[:, 0] < seam[0, 0] - .004], seam, top[top[:, 0] > seam[0, 0] + .004])
    x_rear = shell.SIDE_S - s.REAR_PILLAR
    side_black = join(L['stripe_upper'][0], BELT_START, corner((9, s.BELT), (x_rear, s.BELT), (x_rear, 3), .02), corner((x_rear, 3), (x_rear, glass_top(13)), (9, glass_top(13)), .13),
                      (10.7, glass_top(13)), (8.4, glass_top(0)), (2.6, glass_top(0)), L['pillar_rear'][8:], L['corner_low'], L['lamp_rear'], L['door_low'][::-1], L['stripe_lower'][::-1][:1], L['stripe_upper'][::-1])
    stripe = join(L['stripe_upper'], L['stripe_lower'][::-1])
    front = join((-.1, .998), L['chrome_low'][1:] + (0, .02), (GAP - .15, 1.10), L['pillar_front'][::-1], CROWN, (-.1, CROWN[-1, 1]))
    silver = join((-.1, L['chrome_top'][0, 1]), L['chrome_top'], L['corner_seam'], L['lamp_top'][::-1][L['lamp_top'][::-1][:, 0] < seam[0, 0]], L['bumper_top'][::-1][1:], (-.1, L['bumper_top'][0, 1]))
    white = join(L['corner_top'], L['corner_seam'], L['lamp_top'][L['lamp_top'][:, 0] > seam[0, 0]], L['corner_low'][::-1])
    chrome = join((-.1, L['chrome_top'][0, 1]), L['chrome_top'], L['chrome_low'][::-1], (-.1, L['chrome_low'][0, 1]))
    chin = join((-.1, L['bumper_top'][0, 1]), L['bumper_top'], L['lamp_low'][::-1][1:], L['door_low'][::-1][L['door_low'][::-1][:, 0] < GAP], (GAP, np.interp(GAP, *L['door_low'][::-1].T)), (GAP, BOTTOM), (-.1, BOTTOM))
    lamp = join(L['lamp_top'], L['lamp_rear'][1:], L['lamp_low'][1:-1])
    rear_black = join(L['rear_pillar'][::-1], REAR_CROWN, (END + .1, REAR_CROWN[-1, 1]), (END + .1, COVER_EDGE[-1, 1]), COVER_EDGE[::-1])
    rear_blue = join(L['rear_glass_low'], (END + .1, L['rear_glass_low'][-1, 1]), (END + .1, 2.0), (13.40, 2.0), (13.34, 2.587))
    rear_cover = join(COVER_EDGE, (END + .1, COVER_EDGE[-1, 1]), (END + .1, L['cover_low'][-1, 1]), L['cover_low'][::-1], L['tail_inner'][::-1], L['cover_side'][::-1])
    tail = join(L['tail_inner'], L['tail_outer'][::-1][1:-1])
    strip = join((END + .1, L['rear_edge'][0, 1]), L['rear_edge'], SKIRT, (12.016, BOTTOM), (END + .1, BOTTOM))
    arch = lambda line: (lambda o: join((o[0, 0], BOTTOM), o, (o[-1, 0], BOTTOM)))(offset(line, .010))
    return [Region('body', 'paint_blue', [(-.1, BOTTOM), (END + .1, BOTTOM), (END + .1, shell.T_TOP + .1), (-.1, shell.T_TOP + .1)], body),
            Region('body', 'paint_blue', offset(closed(GRILLE_HOLLOW), -.012 * np.sign(GRILLE_TURN))[:-1], lambda x, t: body(x, t) - side_grille_hollow(x, t), None, -1),
            Region('side_black', 'panel_black', side_black, lambda x, t: horn(x, t) - .003),
            Region('stripe', 'paint_white', stripe),
            Region('front_black', 'panel_black', front, -.004),
            Region('front_silver', 'paint_silver', silver, front_panel),
            Region('front_white', 'paint_white', white, -.004),
            Region('front_chrome', 'chrome', chrome, chrome_strip),
            Region('bumper', 'paint_blue', chin, bumper),
            Region('fog_trim', 'plastic_grain', FOG_TRIM, fog_trim),
            Region('lamp_cover', 'clear_cover', lamp, -.004),                 # the lamp itself is in front_lamps.py
            Region('rear_black', 'panel_black', rear_black, rear_panel),
            Region('rear_blue', 'paint_blue', rear_blue, lambda x, t: rear_panel(x, t) - overhang(x, t), 'rear_black'),
            Region('rear_cover', 'paint_blue', rear_cover, cover),
            Region('tail_lamp', 'clear_cover', tail, tail_lamp),              # the lamp itself is in rear_lamps.py
            Region('rear_under', 'plastic_gloss', strip, under),
            *windows(), *side_gaps(), *side_holes(), *front_gaps(), *rear_gaps(), Region('hole_grille', None, GRILLE, round=.002), Region('hole_exhaust', None, EXHAUST_HOLE, side=-1, round=.003), Region('hole_round', None, ROUND_OPENING, round=.0015),
            gap(join(FOG_TRIM, FOG_TRIM[:1]), .003, .003, .035), Region('hole_fog', None, FOG_OPENING, round=.002), Region('hole_plate', None, PAD_OPENING),
            Region('hole_under', None, join((END + .1, .43), (13.42, .43), SKIRT, (12.016, BOTTOM), (END + .1, BOTTOM))),
            Region('hole_bumper', None, join((-.1, BOTTOM), HEM, (HEM[-1, 0], BOTTOM))),
            Region('hole_front', None, arch(L['arch_front']), round=.010),
            Region('hole_rear', None, arch(L['arch_rear']), round=.010)]


def air_conditioner():
    """Rows of points along the edge of the air conditioner: without them its shadow on the roof has teeth."""
    half = join(*(o[o[:, 1] > .02] for o in (dotted(roof.outline(front), .09) for front in (True, False))))
    return [(shell.on_roof(*offset(half, d).T), (-1e-4,)) for d in (-.10, -.055, -.028, -.012, 0, .015, .035, .060)]


def build():
    L = LINE; fine = (.008, .018, .030, .045, .058)
    edge = dotted([(2.7, glass_top(0)), (8.4, glass_top(0)), (10.7, glass_top(13)), (shell.SIDE_S - s.REAR_PILLAR - .15, glass_top(13))], .10)      # the roof bends here and mirrors the lamps along its whole length
    door = L['door_low'][::-1]; lip, low = dotted(join(L['bumper_top'], L['lamp_low'][::-1][1:], door[door[:, 0] < GAP - .02][1:]), .012), join(HEM[HEM[:, 0] > .02], dotted([(1.45, shell.T_BOTTOM), (2.95, shell.T_BOTTOM)], .03)[1:])      # upper and lower edge of the bumper, the lower one goes on to the wheel
    made = map_out(regions(), [*air_conditioner(), (edge, (.011, .024, .038, .053, .070, .090)), (edge[edge[:, 0] < 12.33], np.arange(.115, .32, .025)), (lip, np.arange(.008, .062, .0065)), (lip[(lip[:, 0] > .80) & (lip[:, 0] < 1.12)], -np.arange(.0675, .088, .0065)), (dotted(closed(FOG_HOLLOW), .008), (.001, .0055, .010, .0145, *-np.arange(.019, .042, .0045))), (join(FOG_TRIM, FOG_TRIM[:1]), (.008, .014, .021, .029, .038)), *((L[k], (.0025, .006, .011, .017)) for k in ('chrome_top', 'chrome_low')), ((L['chrome_top'] + L['chrome_low'][np.linspace(0, len(L['chrome_low']) - 1, len(L['chrome_top'])).astype(int)]) / 2, (.001,)), (low, (.0001, .0045, .010, *np.arange(.017, .068, .007))), (SKIRT, (.0045, .010, .019, .031, .046)), (L['cover_top'], (.001, .004, .008, .013, .020, .030)), (COVER_EDGE, (.0075, .010, .013, .018, .025)), (LEDGE[LEDGE[:, 1] < 1.5], (*fine, .066)), (L['rear_pillar'], (.014, .024, .034)), *((dotted(r, .012), SHOULDER) for r in RIDGES),
                        (closed(GRILLE_BEVEL), (.001, .004, .009, .014, .020, .027)), (L['recess'], (.004, .012, .021, .030, .040, .050, .061, .073, .085, .095)), (dotted(join(PLATE_HOLLOW[:-2], (END, 1.216)), .008), (.001, .005, .010, .016, .023, .031)),
                        (closed(GRILLE_HOLLOW), (.001, .005, .009)), (closed(LAMP_HOLLOW), (.001, .005, .010, .015, .021)), (closed(ROUND_OPENING), (.003, .006, .010, .014, .018, .023)), (L['rear_edge'], (.008, .016, .021, .024, .027, .030, .033, .038, .046))])
    bright([made['fog_trim'], made['front_chrome'], made['rear_under']], .5)
