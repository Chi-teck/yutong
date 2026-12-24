"""Where the body is divided: gaps between panels, doors and luggage doors, joints of the glass, and the windows.

All places are (s, t) on the body surface, see shell.py. parts/body.py cuts the surface along them.
"""
import numpy as np

import shell
import sizes as s
from lines import BOTTOM, END, LINE, across, corner, even, join, level, rounded, s_at, spaced, upright
from skin import Region, gap, offset, ramp, ribbon

DOOR = s.FRONT_DOOR[1]                                # rear edge of the front door; the same seam is on the left
FRONT_GAP = LINE['pillar_rear'][-1, 0]                # the upright gap between the front corner and the door
REAR = s_at(s.REAR_PILLAR, 2)
GLASS = ('side_black', 'side_glass', 'front_black', 'windscreen', 'rear_black', 'rear_glass')      # joints stay inside these
BELT_START = [(3.985, 2.381), (4.3, 2.374), (4.6, s.BELT)]        # the lower edge of the glass from the tip of the white stripe to the belt


def glass_top(x):
    """t of the upper edge of the side glass: it rises towards the rear."""
    return np.interp(x, [8.4, 10.7], [3.452, 3.497])


def crown(end, middle):
    """Rear edge of the black roof edge at the front (front edge at the rear), from the top end of the pillar line to the middle (X): a flat curve with a round end."""
    x, w, _ = shell.point(*end)[0]; y = 1 - np.linspace(0, 1, 28)[1:] ** 2
    return np.abs(shell.on_roof(middle + (x - middle) * (.3 * y ** 2 + .7 * (1 - (1 - y ** 6) ** .5)), w * y))      # left side; the middle may come out as minus


CROWN, REAR_CROWN = crown(LINE['pillar_front'][0], 5.02), crown(LINE['rear_pillar'][0], -5.68)


def stripe_split():
    """The black line in the white stripe is the gap below the glass: next to the upper edge of the stripe, nearer to it towards the tip."""
    line = LINE['stripe_upper'][::-1]; line = line[line[:, 0] > s_at(DOOR, 1.5) - .02]
    return line - (offset(line, 1) - line) * np.interp(line[:, 0], [2.3, 2.7, 3.3, 3.8, 3.95], [.040, .034, .030, .018, .010])[:, None]


def wheel_panel(name, front, rear):
    """Upper edge of the panel around a wheel, exactly between its two upright seams."""
    a, b = s_at(front, 1.1), s_at(rear, 1.1); line = LINE[name]; x = np.linspace(a, b, 40)
    return np.stack([x, np.interp(x, line[:, 0], line[:, 1])], 1)


RIDGES = [wheel_panel('ridge_front', *s.WHEEL_PANEL_FRONT), wheel_panel('ridge_rear', *s.WHEEL_PANEL_REAR)]

SHOULDER = (.0115, .016, .020, .023, .026, .0285, .031, .035)      # rows of points below the ridges, where the panels around the wheels bend (parts/body.py)


def glass_edge():
    """All around the black side of the bus: from the front door along the white stripe, the belt, the rear corner, the roof, and down the front pillar."""
    top = level(0, REAR - .14, 2.6); top[:, 1] = glass_top(top[:, 0]); high = top[0, 1]
    return join(stripe_split(), BELT_START, level(s.BELT, 4.8, REAR - .02), corner((9, s.BELT), (REAR, s.BELT), (REAR, 3), .02),
                corner((REAR, 3), (REAR, high), (9, high), .13), top, LINE['pillar_rear'][8:])


# Fog lamps: the black trim, the hollow in the bumper around it, and the opening for the lamp, a circle seen from the front
FOG_TRIM = even(rounded([(1.170, .712), (1.100, .708), (.848, .631), (.819, .617), (.819, .597), (.902, .540), (.943, .528), (1.112, .523), (1.150, .550)], [.022, .03, .014, .009, .009, .02, .02, .02, .02]), .006)
FOG_HOLLOW = rounded([(1.206, .750), (1.200, .570), (1.166, .476), (.780, .482), (.752, .520), (.812, .655), (.858, .684), (1.110, .750)], [.03, .07, .06, .03, .02, .05, .03, .05])
FOG = (5.950, *s.FRONT_FOG_LAMP[1:])                  # X, Y, Z of the front of the ring


def fog_level(x, t):
    """Lift of a level face behind the ring that looks straight ahead."""
    return (FOG[0] - .004 - shell.point(x, t)[:, 0]) / np.maximum(shell.normal(x, t)[:, 0], .3)


def fog_opening():
    """A circle on that level face. The lift also moves points sideways, so their places on the body are found step by step."""
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False); want = np.stack([FOG[1] + .053 * np.cos(a), FOG[2] + .053 * np.sin(a)], 1); at = want
    for _ in range(12):
        q = shell.on_front(*at.T); at = at + want - shell.point(*q.T, fog_level(*q.T))[:, 1:]
    return q


FOG_OPENING = fog_opening()
PAD_OPENING = spaced(join((-.1, .4935), corner((-.1, .4935), (.240, .4935), (.240, .6585), .024), corner((.240, .4935), (.240, .6585), (-.1, .6585), .024), (-.1, .6585)), .012)      # behind the pad of the front plate (plates.py), so that the bumper stays light up to its edge
CHROME_SEAM = .915                                    # the chrome strip has a short outer piece from here on


# Rear: the openings of the two grilles in the engine cover with the bevel around them, the hollow for the plate, the hollows around the round lamps, and the hole for the
# exhaust. Read from photos.
GRILLE = even(rounded([(13.622, 1.806), (13.538, 1.729), (13.438, 1.619), (13.456, 1.472), (13.485, 1.350), (13.530, 1.255), (13.592, 1.222), (13.820, 1.206), (13.850, 1.243), (13.752, 1.5)],
                      [.012, .05, .06, .06, .05, .045, .025, .018, .018, .10]), .008)
GRILLE_BEVEL = even(offset(join(GRILLE, GRILLE[:1]), -.026)[:-1], .008)
PLATE_HOLLOW = join((13.985, 1.497), corner((13.985, 1.497), (14.028, 1.216), (END + .1, 1.216), .03), (END + .1, 1.216), (END + .1, 1.497))
LAMP_HOLLOW = even(rounded([(13.10, .806), (13.265, .796), (13.348, .770), (13.428, .652), (13.392, .604), (13.256, .568), (13.10, .560)], [.02, .04, .03, .018, .03, .05, .02]), .006)
ROUND_LAMP = (13.280, .672)                           # (s, t) of its middle
ROUND_AXIS = np.array((-np.cos(.16), np.sin(.16), 0))    # it looks almost straight back, although the bumper turns away to the side
ROUND_AT = shell.point(*ROUND_LAMP)[0] - .0215 * ROUND_AXIS      # middle of the level bottom of the cup it sits in


def round_level(x, t):
    """Lift of the level face that the round lamp stands on, and how far each of its points is from the middle of the lamp."""
    p, n = shell.point(x, t), shell.normal(x, t); up = (ROUND_AT - p) @ ROUND_AXIS / np.maximum(n @ ROUND_AXIS, .3)
    return up, np.linalg.norm(p + n * up[:, None] - ROUND_AT, axis=1)


def round_circle(radius, n=64):
    """(s, t) of a circle on that face, found step by step."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); want = np.stack([radius * np.cos(a), radius * np.sin(a)], 1); q = want * .98 + ROUND_LAMP; side = np.cross((0, 0, 1), ROUND_AXIS)
    for _ in range(15):
        d = shell.point(*q.T, round_level(*q.T)[0]) - ROUND_AT; q = q + (want - np.stack([d @ side, d[:, 2]], 1))
    return q


ROUND_OPENING = round_circle(.0530)
EXHAUST = shell.point(-13.573, .552)[0]
EXHAUST_HOLE = np.stack([13.573 + .082 * np.cos(np.linspace(0, 2 * np.pi, 48, endpoint=False)), .552 + .082 * np.sin(np.linspace(0, 2 * np.pi, 48, endpoint=False))], 1)
LAMP_SPLIT = [(13.0184, 1.4308), (13.1862, 1.4215)]   # between the two parts of the tail lamps


# Sides: the openings of the grilles, and handles, locks and the small window of the driver's sleeping place as (s, t) of their middles. s has the sign of the side, so it
# always grows to the right of someone who looks at the bus.
SIDE_GRILLES = {1: rounded(LINE['grille_left'][:-1], [.03, .055, .055, .067, .067, .15, .04, .08, .11, .11, .065, .06])[::-1], -1: rounded(LINE['grille_right'][:-1], [.03, .02, .024, .05, .024, .022, .05, .024, .024, .05, .024])}
GRILLE_TURN = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(SIDE_GRILLES[-1], np.roll(SIDE_GRILLES[-1], -1, 0)))      # above 0: its outline turns to the left
GRILLE_HOLLOW = even(offset(join(SIDE_GRILLES[-1], SIDE_GRILLES[-1][:1]), -.017 * np.sign(GRILLE_TURN))[:-1], .008)      # the bevel around the one on the right
HANDLES = [(5.516, .677), (7.176, .677), (8.610, .677), (-8.623, .668), (-6.718, .671), (-5.532, .669)]
PULLS = [(5.513, 1.360), (7.170, 1.360), (-6.719, 1.354), (-5.534, 1.352)]
LOCKS = [(-7.950, 1.106), (-2.076, 1.055)]
CABIN_WINDOWS = [(8.609, 1.204), (-8.626, 1.191)]


def oval(a, b, power=2.0, middle=(0, 0), n=72):
    """An ellipse, or with a higher power something between it and a rectangle."""
    k = np.linspace(0, 2 * np.pi, n, endpoint=False); f = lambda v: np.sign(v) * np.abs(v) ** (2 / power)
    return np.stack([middle[0] + a * f(np.cos(k)), middle[1] + b * f(np.sin(k))], 1)


def box(a, b, radius, middle=(0, 0)):
    return rounded([(middle[0] + x * a, middle[1] + y * b) for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))], radius, 9 if radius < .035 else 17)


# their plates; the body is cut open 4 mm inside them, so that it stays light up to the edge of the plate
PLATES = {'handle': oval(.1060, .0635, 2.7), 'pull': spaced(box(.0665, .0380, .0240), .02), 'lock': spaced(box(.0905, .0575, .0130), .02), 'cabin': spaced(box(.1900, .1010, .0980), .03)}


def side_holes():
    """What is cut out of the body on the sides."""
    out = [Region(f'hole_grille_{side}', None, o, 0, None, side, .003) for side, o in SIDE_GRILLES.items()]
    for kind, places in (('handle', HANDLES), ('pull', PULLS), ('lock', LOCKS), ('cabin', CABIN_WINDOWS)):
        hole = (lambda o: offset(join(o, o[:1]), .004)[:-1])(PLATES[kind][::2])
        out += [Region('hole_side', None, (hole + (x, t)) * (np.sign(x), 1), side=int(np.sign(x))) for x, t in places]
    return out


def flap_line():
    """The black flap below the windscreen: level at the top, round at the corner, then down to the chrome strip."""
    return join(level(1.217, -.1, 1.12), corner((1, 1.217), (1.166, 1.217), (1.140, 1.140), .035), (1.140, 1.140))


def joint(line, side=0, width=.007):
    """Between two pieces of glass: filled with matt sealant almost to the surface."""
    return Region('joints', 'shadow_black', ribbon(line, width / 2), -.0045, GLASS, side)


def flap(s0, t0, s1, t1, side):
    outline = rounded([(s0, t0), (s1, t0), (s1, t1), (s0, t1)], .02)
    return gap(join(outline, outline[:1]), .002, .0015, .006, side)


def side_gaps():
    door, waist = s_at(DOOR, 1.5), across('stripe_lower', s.WAIST)
    ends = [q for r in RIDGES for q in (r[0], r[-1])]          # the seams beside a ridge have points where its rows end, or the reflections break off there

    def down(x, side):
        line = upright(x, s.WAIST, BOTTOM)
        for a, t in ends:
            if abs(a - s_at(x, 1.1)) < .001:
                more = t - np.array(SHOULDER); line = np.concatenate([line, np.stack([np.interp(-more, -line[:, 1], line[:, 0]), more], 1)]); line = line[np.argsort(-line[:, 1])]
        return gap(line, side=side)
    middle_front, middle_rear = (s_at(x, 1.5) for x in s.MIDDLE_DOOR)
    lip = ribbon(level(s.DOOR_TOP + .018, across('pillar_rear', s.DOOR_TOP + .018) + .01, door + .01), .012)
    return [Region('door_lip', 'panel_black', lip, .016), gap(glass_edge(), .006), gap(stripe_split(), .010),
            gap(join(LINE['pillar_rear'][-1], (FRONT_GAP, BOTTOM))),
            *(joint(upright(x, s.BELT, glass_top(s_at(x, 3)))) for x in s.GLASS_SEAMS),
            joint(upright(DOOR, s.DOOR_TOP, glass_top(0))), joint(level(s.BELT, door, 3.86)),
            # front door on the right, the driver's window and the panel below it on the left
            gap(level(s.DOOR_TOP, across('pillar_rear', s.DOOR_TOP), door), .012), gap(upright(DOOR, s.DOOR_TOP, BOTTOM), .012, side=-1), gap(upright(DOOR, s.DOOR_TOP, BOTTOM), side=1),
            joint(level(1.583, across('pillar_rear', 1.583), door), 1), gap(level(.89, FRONT_GAP, door), side=1),
            gap(level(1.367, door, s_at(s.WHEEL_PANEL_FRONT[0], 1.367))),
            # middle door
            *(gap(level(s.WAIST, a, b), round=.007, side=side) for a, b, side in ((waist, REAR, 1), (waist, middle_front, -1), (middle_rear, REAR, -1))),
            gap(join((middle_front, BOTTOM), (middle_front, 2.35), (middle_rear, 2.35), (middle_rear, BOTTOM)), .012, side=-1), gap(level(2.352, middle_front - .011, middle_rear + .011), .022, side=-1),
            # luggage doors and the panels around the wheels
            *(down(x, 0) for x in s.WAIST_SEAMS), *(down(x, 1) for x in s.WAIST_SEAMS_L), *(down(x, -1) for x in s.WAIST_SEAMS_R),
            *(gap(line, .004) for line in RIDGES),
            gap(join((REAR, s.BELT), (REAR, BOTTOM))),
            flap(4.349, 1.218, 4.562, 1.369, 1), flap(4.404, 1.231, 4.558, 1.370, -1), flap(10.904, .850, 11.083, 1.060, 1), flap(11.255, 1.158, 11.443, 1.320, -1)]


def front_gaps():
    L = LINE; middle = lambda name: join((-.1, L[name][0, 1]), L[name]); low = L['door_low'][::-1]
    return [gap(join(CROWN[::-1], L['pillar_front'][1:]), .003, .003),
            joint(middle('windscreen_top')), joint(join(middle('windscreen_low'), (across('pillar_front', 1.543), 1.543))), joint(flap_line(), width=.006),
            gap(join((1.40, 3.012), (1.505, 2.975)), .003, .002), gap(join((1.272, 1.607), (1.375, 1.602)), .003, .002),
            gap(join(middle('bumper_top'), L['lamp_low'][::-1][1:], low[low[:, 0] < FRONT_GAP][1:], (FRONT_GAP, np.interp(FRONT_GAP, *low.T))), .002, .002),
            gap(L['lamp_top'], .002, .002), gap(L['corner_seam'], .005, .002),
            gap(join((CHROME_SEAM + .012, np.interp(CHROME_SEAM + .012, *L['chrome_low'].T)), (CHROME_SEAM, np.interp(CHROME_SEAM, *L['chrome_top'].T) + .001)), .0022, .0008, .010)]


def cover_edge(x):
    """t of the upper edge of the engine cover: the panel above it reaches down behind it, except at the corners."""
    return np.interp(x, *LINE['cover_top'].T) - .058 * ramp(13.503, 13.655, x)


COVER_EDGE = np.stack([np.linspace(LINE['cover_top'][0, 0], END, 100), cover_edge(np.linspace(LINE['cover_top'][0, 0], END, 100))], 1)


def rear_gaps():
    L = LINE; middle = lambda name: join(L[name], (END + .1, L[name][-1, 1])); lamp = across('tail_outer', 1.43)
    deep = lambda line, width, round=.004: gap(line, width, round, .055)
    return [deep(join(REAR_CROWN[::-1], L['rear_pillar'][1:]), .006), deep(join(L['cover_side'][::-1], COVER_EDGE[1:4]), .008), deep(join(COVER_EDGE, (END + .1, COVER_EDGE[-1, 1])), .004, .003), deep(offset(L['tail_inner'], .0045), .010, .003), deep(L['tail_outer'], .004, .002), deep(LAMP_SPLIT, .005, .001), deep(middle('cover_low'), .006),
            joint(middle('rear_crown_low')), joint(join((across('rear_pillar', 2.615), 2.615), (END + .1, 2.615))), gap(middle('rear_glass_low'), .003, .002, .05),
            gap(join((REAR, 3.288), (across('rear_pillar', 3.285), 3.285)), .003, .003), gap(join((REAR, 1.427), (lamp, 1.431)), .005, .003),
            deep(join((13.4994, .8748), (13.512, .860), (13.515, .84), (13.515, BOTTOM)), .007),
            deep(join((END + .1, L['rear_edge'][0, 1]), L['rear_edge']), .006, .003), gap(join((14.221, L['rear_edge'][0, 1]), (14.221, BOTTOM)), .003, .002, .045)]


def windows():
    """The clear part of every piece of glass; the black area around it stays."""
    L = LINE; out = []
    # side windows, one between every two joints; the first one lies above the front door
    edges = [s_at(x, 3) for x in (DOOR, *s.GLASS_SEAMS, s.REAR_PILLAR)]
    for a, b in zip(edges, edges[1:]):
        out.append(Region('side_glass', 'glass_dark', rounded([(a + .07, s.BELT + .06), (b - .07, s.BELT + .06), (b - .07, glass_top(b) - .07), (a + (.07 if a > 3 else .0), glass_top(a) - .07)], .09), -.003))
    pillar = offset(L['pillar_rear'], .08); pillar = pillar[(pillar[:, 1] > s.DOOR_TOP + .06) & (pillar[:, 1] < glass_top(0) - .09)]
    out.append(Region('side_glass', 'glass_dark', join(pillar, (s_at(DOOR, 2.7) - .07, s.DOOR_TOP + .06), (s_at(DOOR, 3.1) - .07, 3.1), (s_at(DOOR, glass_top(0) - .09) - .07, glass_top(0) - .09)), -.003))
    # driver's window: a frame with two sliding panes and a low fixed one
    out += [Region('driver_frame', 'plastic_black', rounded([(2.262, 2.462), (1.497, 2.462), (1.462, 1.628), (2.266, 1.628)], .03), -.005, None, 1),
            Region('driver_glass', 'glass_clear', rounded([(2.230, 2.432), (1.900, 2.432), (1.900, 1.835), (2.240, 1.835)], .02), -.014, None, 1),
            Region('driver_glass', 'glass_clear', rounded([(1.866, 2.432), (1.528, 2.432), (1.503, 1.835), (1.866, 1.835)], .02), -.020, None, 1),
            Region('driver_glass', 'glass_clear', rounded([(2.240, 1.765), (1.500, 1.765), (1.495, 1.655), (2.240, 1.655)], .015), -.012, None, 1)]
    # front door: two panes with a bar between them, and the low triangular window in its black area
    out += [Region('door_glass', 'glass_clear', rounded([(2.158, 2.455), (1.502, 2.455), (1.476, 2.10), (1.470, 1.675), (2.190, 1.675)], .04), -.010, None, -1),
            Region('door_glass', 'glass_clear', rounded([(2.175, 1.560), (1.474, 1.560), (1.497, 1.135), (1.78, 1.285), (2.12, 1.487)], [.03, .03, .04, .05, .03]), -.010, None, -1),
            Region('door_black', 'panel_black', join(L['low_window'], corner(L['low_window'][-1], (L['low_window'][-1, 0], .472), (1.9, .472), .04), (2.279, .472)), -.004, None, -1),
            Region('door_glass', 'glass_clear', join(L['low_glass'], corner(L['low_glass'][-1], (L['low_glass'][-1, 0], .545), (1.9, .545), .02), corner((1.9, .545), (2.168, .545), (2.168, .7), .02)), -.004, None, -1)]
    # windscreen and rear window
    side = offset(L['pillar_front'], -.05); side = side[(side[:, 1] > 1.75) & (side[:, 1] < 2.92)][::-1]
    low, top = L['windscreen_low'] + (0, .075), L['windscreen_top'] - (0, .035); low, top = low[low[:, 0] < 1.10], top[top[:, 0] < 1.20]
    out.append(Region('windscreen', 'glass_screen', join((-.1, low[0, 1]), low, corner(low[-1], (side[0, 0], low[-1, 1]), side[0], .10), side, corner(side[-1], (side[-1, 0] + .035, top[-1, 1] - .03), top[-1], .12), top[::-1], (-.1, top[0, 1])), -.004))
    out.append(Region('rear_glass', 'glass_rear', join((END + .1, 2.745), corner((END, 2.745), (13.63, 2.745), (13.53, 2.85), .04), corner((13.63, 2.745), (13.54, 2.85), (13.42, 2.852), .03), corner((13.54, 2.85), (13.415, 2.852), (13.385, 3.24), .03),
                                                         corner((13.415, 2.852), (13.383, 3.245), (END, 3.27), .05), (END + .1, 3.27)), rear_panel))
    return out


def rear_panel(x, t):
    """The rear window and the panel below it lie behind the pillars."""
    return -.020 - .008 * ramp(2.1, 2.7, t) + .022 * ramp(3.22, 3.68, t)
