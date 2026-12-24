"""The things that stand and hang at the walls of the hangar, and the cones. Each function makes one thing in its own axes: x to the right, y out of the wall, z up;
the floor is at z = 0, the painted concrete of the wall at y = 0, and x = 0 is the middle of the thing. hangar.py says where they stand (placed()).

Visitors see them from at least 17 m away, about 100-200 pixels a metre: a rounded edge or a gap of 5 mm still counts, anything smaller does not.
"""
import numpy as np

from shapes import add, arc, flat, label, linear, look, placed, prism, rbox, rounded, spin, surface, tube

rng = np.random.default_rng(11)
some = lambda a, b: float(rng.uniform(a, b))


def screw(x, y, z, r=.006, colour='zinc', around=6):
    spin([(r, 0), (0, r * .6)], colour, (x, y, z), 'y', around, crease=80)


def clamp(x, z, r=.02):
    """A clamp that holds a pipe at the wall."""
    with surface(kind='metal'):
        rbox((x - r - .022, x + r + .022), (0, .006), (z - .012, z + .012), 'zinc', .002, skip='-y', inset=.006); spin([(r + .003, -.010), (r + .003, .010)], 'zinc', (x, r + .012, z), around=12)


def around(r, a, b, low, high, colour, n=6):
    """A label on a round body with the axis z, from a to b degrees."""
    t = np.radians(np.linspace(a, b, n)); P = np.array([[(r * np.cos(q), r * np.sin(q), z) for q in t] for z in (low, high)]).reshape(-1, 3); m = P * (1, 1, 0) / r
    with surface(scene='page'):
        add(P, P + m * .01, m, [f for i in range(n - 1) for f in ((i, i + 1, i + 1 + n), (i, i + 1 + n, i + n))], linear(colour))


def warning(x, y, z, size):
    """The yellow triangle with a lightning bolt."""
    corner = lambda s, r: [q for a in (90, 210, 330) for q in arc(x + (s / 1.732 - 2 * r) * np.cos(np.radians(a)), z + (s / 1.732 - 2 * r) * np.sin(np.radians(a)), r, a - 60, a + 60, 5)]
    flat(corner(size, size * .06), y, 'black'); flat(corner(size * .80, size * .035), y + .002, 'handle_yellow'); k = size / 200
    flat([(x + a * k, z + b * k) for a, b in ((12, 62), (-20, 0), (0, 4), (-13, -34), (-22, -30), (-9, -52), (6, -28), (-3, -31), (22, 18), (3, 14), (24, 60))], y + .004, 'black')


# ---- hand tools. They hang at a board: x = 0, z = 0 is the hook

def spanner(s):
    """A combination spanner, s metres across the flats, hanging from its ring."""
    long = .05 + 11 * s; o = 255; d = lambda t, w: (t * np.cos(np.radians(o)) - w * np.sin(np.radians(o)), t * np.sin(np.radians(o)) + w * np.cos(np.radians(o)) - long)
    line = arc(0, 0, .80 * s, -68, 248, 12) + arc(0, -long, 1.08 * s, 106, 227, 7) + [d(-.25 * s, -.5 * s), d(-.45 * s, 0), d(-.25 * s, .5 * s)] + arc(0, -long, 1.08 * s, 283, 434, 8)
    with surface(kind='chrome'):
        prism(line, (.004, .008 + .15 * s), 'zinc', .002, holes=[arc(0, 0, .53 * s, 0, 330, 12)])


def screwdriver(long, colour):
    with surface(kind='chrome'):
        spin([(0, -long), (.0035, -long), (.0035, .002)], 'zinc', (0, .03, 0), around=6)
    with surface(kind='plastic'):
        spin([(.009, 0), (.0145, .008), (.0115, .024), (.0165, .045)], 'black', (0, .03, 0), around=8); spin([(.0165, .045), (.0165, .088), (.011, .104), (0, .106)], colour, (0, .03, 0), around=8)


def pliers(colour, nose=.055, wide=.020):
    with surface(kind='chrome'):
        prism([(-.013, -.022), (.013, -.022), (wide, .004), (wide * .8, .018), (.006, nose), (-.006, nose), (-wide * .8, .018), (-wide, .004)], (.008, .020), 'metal', .003); spin([(.009, 0), (.009, .003), (0, .004)], 'zinc', (0, .020, .002), 'y', 8)
    flat([(-.0012, .012), (.0012, .012), (.0012, nose - .001), (-.0012, nose - .001)], .022, 'black')
    with surface(kind='plastic'):
        for s in (-1, 1):
            tube([(s * .008, .014, -.020), (s * .021, .014, -.052), (s * .024, .014, -.095), (s * .017, .014, -.150)], .0085, colour, 6, 2)


def hammer():
    with surface(kind='wood'):
        spin([(.012, -.30), (.017, -.285), (.0155, -.20), (.010, -.08), (.012, .012), (0, .013)], 'beech', (0, .026, 0), around=10)
    with surface(kind='metal'):
        rbox((-.028, .026), (.012, .040), (-.014, .014), 'edge', .004); spin([(.011, .024), (.011, .034), (.0155, .038), (.0155, .056), (.013, .060), (0, .060)], 'metal', (0, .026, 0), 'x', 10)
        with placed((0, .012, 0)):
            prism([(-.026, -.013), (-.026, .013), (-.066, .003), (-.066, -.004)], (0, .028), 'edge', .003)


def mallet():
    with surface(kind='wood'):
        spin([(.013, -.29), (.016, -.28), (.012, -.10), (.012, 0)], 'beech', (0, .036, 0), around=10)
    with surface(kind='rubber'):
        spin([(0, -.056), (.031, -.056), (.034, -.050), (.034, .050), (.031, .056), (0, .056)], 'black', (0, .036, .02), 'x', 14)


def hacksaw():
    with surface(kind='chrome'):
        tube([(-.155, .014, 0), (.138, .014, 0), (.15, .014, -.012), (.15, .014, -.100)], .0065, 'zinc')
    with surface(kind='metal'):
        rbox((-.155, .158), (.012, .016), (-.104, -.084), 'dark', .0005)
    with surface(kind='plastic'):
        prism([(-.146, .012), (-.146, -.110), (-.172, -.150), (-.250, -.176), (-.276, -.152), (-.264, -.060), (-.228, -.005), (-.186, .014)], (.002, .028), 'handle_red', .006, holes=[[(-.172, -.026), (-.172, -.098), (-.190, -.122), (-.242, -.140), (-.236, -.066), (-.212, -.028)]])


def adjustable(long=.25):
    """An adjustable spanner, hanging from the hole in its handle."""
    k = long / .25; line = arc(0, 0, .013, -30, 210, 7) + [(-.010, -.165), (-.026, -.190), (-.031, -.232), (-.016, -.262), (-.006, -.226), (.013, -.221), (.017, -.252), (.031, -.243), (.029, -.200), (.011, -.170)]
    with surface(kind='chrome'):
        prism([(x * k, z * k) for x, z in line], (.004, .016), 'zinc', .003, holes=[arc(0, 0, .006 * k, 0, 300, 6)])


def pipe_wrench():
    with surface(kind='paint'):
        prism(arc(0, 0, .015, 0, 180, 5) + [(-.013, -.22), (-.040, -.24), (-.044, -.30), (.020, -.30), (.016, -.24)], (.004, .026), 'handle_red', .004, holes=[arc(0, .002, .007, 0, 300, 6)])
    with surface(kind='chrome'):
        prism([(-.036, -.29), (-.036, -.375), (.020, -.388), (.030, -.372), (-.012, -.352), (-.012, -.29)], (.008, .022), 'metal', .002); prism([(-.010, -.300), (.022, -.300), (.026, -.333), (-.010, -.325)], (.006, .024), 'metal', .002)


def ratchet():
    with surface(kind='chrome'):
        spin([(.020, .004), (.020, .022), (.017, .025), (0, .025)], 'zinc', (0, 0, -.215), 'y', 14); prism([(-.007, -.20), (.007, -.20), (.008, -.10), (-.008, -.10)], (.006, .018), 'zinc', .003)
    with surface(kind='plastic'):
        spin([(0, -.105), (.011, -.103), (.0145, -.09), (.0125, -.05), (.014, .01), (.010, .020), (0, .021)], 'black', (0, .014, 0), around=8)


def sockets(count=9):
    """Sockets by size on a rail."""
    with surface(kind='metal'):
        rbox((-.022 * count, .022 * count), (0, .012), (-.010, .010), 'dark', .002, skip='-y')
    with surface(kind='chrome'):
        for i in range(count):
            r = .019 - .0012 * i; spin([(r, .010), (r, .048), (r * .85, .050), (r * .72, .048)], 'zinc', (.044 * (i - (count - 1) / 2), 0, 0), 'y', 12)
    for i in range(count):
        flat(arc(.044 * (i - (count - 1) / 2), 0, (.019 - .0012 * i) * .74, 0, 315, 8), .046, 'hole')


def level(colour='handle_yellow', long=.60):
    with surface(kind='plastic'):
        rbox((-long / 2, long / 2), (.002, .024), (-.026, .026), colour, .003)
        for s in (-1, 1):
            rbox((s * (long / 2 - .004), s * (long / 2 + .006)), (.001, .025), (-.027, .027), 'black', .003)
    for x, w, h in ((-long * .36, .020, .030), (0, .050, .018), (long * .36, .020, .030)):
        flat(rounded((x - w / 2 - .006, x + w / 2 + .006), (-h / 2 - .005, h / 2 + .005), .005, 3), .026, 'black'); flat(rounded((x - w / 2, x + w / 2), (-h / 2, h / 2), .004, 3), .028, 'glass_green')


def tape(colour, r=.05):
    with surface(kind='plastic'):
        spin([(r * .74, .002), (r, .002), (r, .046), (r * .74, .048)], colour, (0, 0, -r * .7), 'y', 20); spin([(r * .74, .047), (r * .70, .047), (r * .70, .002)], 'card', (0, 0, -r * .7), 'y', 16)


def hang(tool, x, z, *a, tilt=0, hook=True):
    with placed((x, 0, z), (0, tilt, 0)):
        tool(*a)
    if hook:
        with surface(kind='metal'):
            spin([(.0035, 0), (.0035, .034), (0, .035)], 'zinc', (x, 0, z), 'y', 6)


def spanners(x, z, sizes=(32, 30, 27, 24, 22, 19, 17, 14, 13, 10)):
    for s in sizes:
        s /= 1000; x += 1.15 * s; hang(spanner, x, z, s, tilt=some(-1.5, 1.5)); x += 1.15 * s + .012


def screwdrivers(x, z, count=7):
    with surface(kind='metal'):
        rbox((x - .03, x + .055 * count - .025), (0, .045), (z - .004, z), 'dark', .0015); rbox((x - .03, x + .055 * count - .025), (0, .003), (z - .03, z), 'dark', .001, skip='-y')
    for i in range(count):
        with placed((x + .055 * i, 0, z)):
            screwdriver((.20, .17, .15, .12, .10, .16, .08, .14)[i % 8], ('handle_red', 'handle_red', 'handle_red', 'handle_yellow', 'handle_yellow', 'handle_blue', 'handle_blue')[i % 7])


def tool_board(width, plan, low=1.13, high=2.05):
    """Perforated steel sheets with hooks and tools; plan 0-3 is the order of the tools; 2 needs a width of 2.4 m, 3 one of 2.6 m."""
    n = round(width / .65); w = width / n
    for i in range(n):
        with surface(kind='board', wall=look['group']):                 # flat and parallel to the wall: it gets the shadows of the tools from the picture of the light on the wall
            rbox((-width / 2 + i * w + .002, -width / 2 + (i + 1) * w - .002), (.004, .034), (low, high), 'board', .004, skip='-y')
        with surface(kind='metal'):
            for a in (.018, w - .018):
                for z in (low + .018, high - .018):
                    screw(-width / 2 + i * w + a, .034, z)
    with placed((0, .034, 0)):
        l = -width / 2
        if plan == 0:
            spanners(l + .06, 1.96); hang(level, l + .42, 1.25, hook=False); screwdrivers(l + .96, 1.90); hang(hammer, l + 1.46, 1.95); hang(mallet, l + 1.63, 1.94)
            for i, colour in enumerate(('handle_red', 'handle_blue', 'handle_red')):
                hang(pliers, l + .99 + .085 * i, 1.46, colour, (.055, .075, .040)[i], (.020, .017, .024)[i], hook=False)
            with placed((l + 1.46, 0, 1.25)):
                sockets(8)
            hang(hacksaw, l + 1.50, 1.56, hook=False); hang(adjustable, l + .86, 1.60); hang(tape, l + 1.83, 1.92, 'handle_yellow'); hang(tape, l + 1.83, 1.72, 'dark')
        elif plan == 1:
            hang(hacksaw, l + .33, 1.96, hook=False); hang(hammer, l + .60, 1.96); hang(hammer, l + .75, 1.96); hang(mallet, l + .92, 1.94); spanners(l + 1.08, 1.96, (27, 24, 22, 19, 17, 13, 10))
            for i, colour in enumerate(('handle_blue', 'handle_red', 'handle_yellow', 'handle_red')):
                hang(pliers, l + .13 + .085 * i, 1.62, colour, (.040, .055, .075, .050)[i], hook=False)
            with placed((l + .28, 0, 1.28)):
                sockets(9)
            screwdrivers(l + .60, 1.50, 8); hang(pipe_wrench, l + 1.24, 1.55); hang(adjustable, l + 1.37, 1.56, .22); hang(ratchet, l + 1.49, 1.55); hang(tape, l + 1.68, 1.50, 'handle_yellow', .055); hang(level, l + .83, 1.21, 'handle_red', hook=False)
        elif plan == 2:
            screwdrivers(l + .10, 1.90, 8); hang(pipe_wrench, l + .66, 1.96); hang(adjustable, l + .80, 1.96, .30); hang(adjustable, l + .92, 1.96, .20); spanners(l + 1.02, 1.96)
            hang(level, l + .42, 1.32, 'handle_blue', .7, hook=False); hang(hammer, l + 1.94, 1.96); hang(hammer, l + 2.10, 1.96, tilt=2); hang(mallet, l + 2.27, 1.94)
            with placed((l + 1.14, 0, 1.30)):
                sockets(10)
            for i, colour in enumerate(('handle_red', 'handle_red', 'handle_blue', 'handle_yellow')):
                hang(pliers, l + 1.52 + .085 * i, 1.42, colour, (.055, .040, .075, .050)[i], hook=False)
            hang(hacksaw, l + 2.16, 1.48, hook=False); hang(ratchet, l + .98, 1.62); hang(tape, l + .20, 1.62, 'dark', .055); hang(tape, l + .34, 1.62, 'handle_yellow')
        else:
            hang(pipe_wrench, l + .12, 1.96); hang(adjustable, l + .26, 1.96, .30); hang(adjustable, l + .39, 1.96, .22); hang(hacksaw, l + .82, 1.96, hook=False); screwdrivers(l + 1.14, 1.90, 7); hang(tape, l + 1.68, 1.97, 'handle_yellow'); hang(tape, l + 1.68, 1.80, 'dark')
            for i, colour in enumerate(('handle_yellow', 'handle_red', 'handle_blue')):
                hang(pliers, l + .62 + .09 * i, 1.50, colour, (.050, .070, .040)[i], hook=False)
            with placed((l + 1.22, 0, 1.46)):
                sockets(9)
            spanners(l + 1.86, 1.96, (32, 27, 24, 19, 17, 14, 12)); hang(level, l + 1.32, 1.24, 'handle_red', .7, hook=False); hang(hammer, l + .20, 1.54); hang(mallet, l + .36, 1.53); hang(ratchet, l + 2.02, 1.48); hang(ratchet, l + 2.12, 1.48)


# ---- things on and under the bench

def vice():
    with surface(kind='paint'):
        spin([(.082, 0), (.082, .012), (.050, .030), (.046, .062), (0, .062)], 'cabinet_blue', around=18)
        rbox((-.042, .042), (-.10, .055), (.055, .115), 'cabinet_blue', .012); rbox((-.030, .030), (.05, .165), (.062, .104), 'cabinet_blue', .008)
        rbox((-.068, .068), (.012, .050), (.10, .162), 'cabinet_blue', .008); rbox((-.068, .068), (.112, .150), (.070, .162), 'cabinet_blue', .010); rbox((-.036, .036), (-.085, .0), (.11, .140), 'metal', .006)
    with surface(kind='chrome'):
        rbox((-.070, .070), (.046, .058), (.128, .164), 'zinc', .002); rbox((-.070, .070), (.104, .116), (.128, .164), 'zinc', .002)
        spin([(.012, .15), (.012, .215), (.019, .220), (.019, .245), (0, .248)], 'zinc', (0, 0, .083), 'y', 12)
        with placed((0, .232, .083), (0, 24, 0)):
            tube([(-.11, 0, .02), (.11, 0, .02)], .0065, 'zinc')
            for s in (-1, 1):
                spin([(0, -.012), (.011, -.008), (.011, .008), (0, .012)], 'zinc', (s * .11, 0, .02), 'x', 8, crease=70)


def toolbox(colour='cabinet_red', long=.44):
    """A box of sheet steel with a lid like a roof, a handle and two catches."""
    side = [(-.095, .118), (.095, .118), (.095, .142), (.058, .192), (.030, .200), (-.030, .200), (-.058, .192), (-.095, .142)]
    with surface(kind='paint'):
        rbox((-long / 2, long / 2), (-.10, .10), (0, .112), colour, .006, .12); rbox((-long / 2 + .006, long / 2 - .006), (-.094, .094), (.108, .122), 'hole', .001)
        with placed((-long / 2, 0, 0), (0, 0, -90)):                    # the lid: its section, drawn out along the box
            prism([(-a, b) for a, b in side], (0, long), colour, .004, crease=50)
        with placed((long / 2, 0, 0), (0, 0, 90)):
            prism(side, (long - .02, long), colour, .004, crease=50)
    with surface(kind='chrome'):
        for x in (-long * .30, long * .30):
            rbox((x - .016, x + .016), (.098, .108), (.082, .142), 'zinc', .003); rbox((x - .011, x + .011), (.106, .113), (.090, .112), 'zinc', .002); rbox((x - .012, x + .012), (-.012, .012), (.198, .216), 'zinc', .003)
    with surface(kind='plastic'):
        tube([(-long * .30, 0, .208), (-long * .27, 0, .234), (-long * .2, 0, .242), (long * .2, 0, .242), (long * .27, 0, .234), (long * .30, 0, .208)], .010, 'black', 8)


def bin_(colour, wide=.20, deep=.30, high=.15):
    """An open box for small parts, lower at the front, with some screws in it."""
    with surface(kind='plastic'):
        for x, s in ((-wide / 2, -1), (wide / 2, 1)):
            with placed((x - s * .002, 0, 0), (0, 0, -90 * s)):         # a side, seen from outside
                prism([(-s * a, b) for a, b in ((-deep / 2, 0), (deep / 2, 0), (deep / 2 + .02, high * .42), (deep * .22, high * .62), (deep * .10, high), (-deep / 2, high))], (-.004, .002), colour, .002)
            with placed((x - s * .004, 0, 0), (0, 0, 90 * s)):          # and from inside
                prism([(s * a, b) for a, b in ((-deep / 2, 0), (deep / 2, 0), (deep / 2 + .02, high * .42), (deep * .22, high * .62), (deep * .10, high), (-deep / 2, high))], (0, .002), colour, .001)
        rbox((-wide / 2, wide / 2), (deep / 2 - .006, deep / 2 + .012), (.004, high * .40), colour, .004); rbox((-wide / 2, wide / 2), (-deep / 2, -deep / 2 + .006), (0, high), colour, .002); rbox((-wide / 2 + .002, wide / 2 - .002), (deep / 2 + .010, deep / 2 + .024), (high * .36, high * .44), colour, .004)
    flat(rounded((-wide * .30, wide * .30), (high * .10, high * .30), .003, 2), deep / 2 + .014, 'white')
    rbox((-wide / 2 + .004, wide / 2 - .004), (-deep / 2, deep / 2), (0, high * .34), 'edge', .004, .08, '-z')
    with surface(kind='chrome'):
        for _ in range(9):
            with placed((some(-.38, .38) * wide, some(-.05, .42) * deep, high * .36), (some(-90, 90), some(0, 90), 0)):
                spin([(.011, -.006), (.011, .006), (.005, .006), (.005, .034), (0, .034)], 'zinc', around=6)


def can(colour, r=.033, high=.19, cap='dark'):
    """A spray can with a printed band."""
    with surface(kind='paint'):
        spin([(r * .96, 0), (r, .004), (r, high * .80)], colour, around=14, crease=60); spin([(r, high * .80), (r * .92, high * .83), (r * .55, high * .88)], 'zinc', around=14); spin([(r * .72, high * .84), (r * .72, high * .98), (r * .60, high), (0, high)], cap, around=12)
        spin([(r + .0016, high * .28), (r + .0016, high * .60)], 'white', around=14)


def canister(colour, wide=.24, deep=.15, high=.30):
    """A canister for oil, with a handle in its top."""
    with surface(kind='plastic'):
        w = wide / 2; line = [(-w + .015, 0), (w - .015, 0), (w, .015), (w, high * .74), (w - .02, high * .88), (w * .55, high * .93), (-w * .35, high * .93), (-w * .5, high * .88), (-w, high * .80), (-w, .015)]
        prism(line, (-deep / 2, deep / 2), colour, .012, crease=50, holes=[rounded((-w * .10, w * .62), (high * .72, high * .83), .012, 3)]); spin([(.026, 0), (.026, .028), (.022, .032), (0, .032)], 'black', (-w * .70, 0, high * .84), around=12)
    flat(rounded((-w * .72, w * .72), (high * .14, high * .56), .006, 3), deep / 2 + .002, 'white'); flat(rounded((-w * .72, w * .72), (high * .42, high * .56), .003, 2), deep / 2 + .004, 'handle_red')


def drill():
    """A cordless drill that stands on its battery."""
    with surface(kind='plastic'):
        spin([(0, -.085), (.024, -.082), (.031, -.070), (.031, .045), (.025, .060)], 'handle_blue', (0, 0, .195), 'x', 14); spin([(.0315, -.045), (.0315, -.035)], 'black', (0, 0, .195), 'x', 14)
        prism([(-.050, .045), (-.004, .045), (-.012, .100), (-.004, .178), (-.050, .178), (-.058, .100)], (-.018, .018), 'dark', .008); rbox((-.075, .030), (-.034, .034), (0, .050), 'dark', .008); rbox((-.070, .024), (-.035, .035), (.030, .040), 'handle_blue', .004)
    with surface(kind='metal'):
        spin([(.024, .060), (.024, .085), (.016, .112), (.006, .116), (.003, .117), (.003, .185), (0, .186)], 'edge', (0, 0, .195), 'x', 12)


def crate(wide, deep, high, colour):
    """A stacking crate of plastic with ribs, a thick rim and holes for the hands."""
    w, d = wide / 2, deep / 2
    with surface(kind='plastic'):
        rbox((-w + .012, w - .012), (-d + .012, d - .012), (0, high - .01), colour, .006, .2); rbox((-w, w), (-d, d), (high - .045, high), colour, .006, .2, '-z'); rbox((-w + .004, w - .004), (-d + .004, d - .004), (.012, .024), colour, .004); rbox((-w + .018, w - .018), (-d + .018, d - .018), (high - .002, high + .002), 'dark', .0002, skip='-z')
        n = max(2, round(wide / .13))
        for x in np.linspace(-w + .03, w - .03, n + 1):
            rbox((x - .005, x + .005), (d - .013, d - .002), (.02, high - .04), colour, .002, skip='-y-z+z')
        for y in np.linspace(-d + .03, d - .03, 4):
            for s in (-1, 1):
                rbox((s * (w - .013), s * (w - .002)), (y - .005, y + .005), (.02, high - .04), colour, .002, skip='-z+z')
    flat(rounded((-.055, .055), (high - .085, high - .055), .014, 4), d - .010, 'hole')


def bench(width, plan, board, colour='steel'):
    """A workbench with drawers, a vice, a shelf and a tool board above it. plan 0-3: what lies on it and under it; board: see tool_board()."""
    w = width / 2; back, front = .05, .77; flip = (1, -1, 1, -1)[plan]
    with surface(kind='wood'):
        rbox((-w, w), (back, front), (.850, .900), 'beech', .007, .12)
    with surface(kind='steel'):
        for s in (-1, 1):
            for y in (back + .06, front - .06):
                rbox((s * (w - .10), s * (w - .04)), (y - .03, y + .03), (.008, .85), colour, .005, .3, '-z+z'); rbox((s * (w - .125), s * (w - .015)), (y - .055, y + .055), (0, .008), colour, .002, skip='-z', inset=.01)
            rbox((s * (w - .09), s * (w - .05)), (back + .09, front - .09), (.79, .85), colour, .004, skip='+z'); rbox((s * (w - .09), s * (w - .05)), (back + .09, front - .09), (.17, .21), colour, .004)
        for y in (back + .06, front - .06):
            rbox((-w + .10, w - .10), (y - .02, y + .02), (.785, .85), colour, .004, .4, '+z')
        rbox((-w + .05, w - .05), (back + .06, front - .05), (.195, .225), colour, .004, .15)
    x = flip * (w - .40)                                                # a block of drawers under the top
    with surface(kind='paint'):
        rbox((x - .26, x + .26), (back + .06, front - .045), (.32, .785), 'cabinet', .005, .15); rbox((x - .245, x + .245), (front - .05, front - .042), (.335, .772), 'hole', .001)
        for a, b in ((.338, .480), (.486, .628), (.634, .770)):
            rbox((x - .243, x + .243), (front - .05, front - .028), (a, b), 'cabinet_blue', .003)
    with surface(kind='chrome'):
        for b in (.480, .628, .770):
            rbox((x - .09, x + .09), (front - .012, front - .004), (b - .050, b - .038), 'zinc', .003)
            for s in (-1, 1):
                rbox((x + s * .085 - .005, x + s * .085 + .005), (front - .03, front - .008), (b - .049, b - .039), 'zinc', .002)
    with placed((-flip * (w - .26), front - .165, .90)):
        vice()
    things = {0: [(-.28, .36, 8, bin_, 'cabinet_blue'), (-.05, .34, -4, bin_, 'handle_yellow'), (.42, .40, -7, toolbox), (.10, .60, 0, can, 'handle_red'), (.80, .30, 0, can, 'handle_blue'), (.89, .33, 0, can, 'dark')],
              1: [(.27, .36, 5, toolbox, 'cabinet_blue', .42), (-.66, .34, 3, bin_, 'handle_red'), (-.43, .33, -2, bin_, 'cabinet_blue'), (-.16, .42, 62, drill)],
              2: [(-.52, .34, 0, bin_, 'cabinet_blue'), (-.30, .34, 0, bin_, 'cabinet_blue'), (-.08, .34, 0, bin_, 'handle_yellow'), (.88, .38, 10, toolbox), (.28, .42, 66, drill), (.12, .30, 0, can, 'cabinet_red'), (.52, .28, 0, canister, 'edge')],
              3: [(-.70, .32, 0, bin_, 'handle_yellow'), (-.48, .32, 0, bin_, 'handle_yellow'), (-.16, .32, 2, canister, 'cabinet_red'), (.10, .36, -8, crate, .30, .20, .15, 'crate'), (.36, .30, 0, can, 'dark'), (.45, .33, 0, can, 'handle_blue')]}[plan]
    for x, y, yaw, thing, *a in things:
        with placed((x, y, .90), (0, 0, yaw)):
            thing(*a)
    things = {0: [(-.60, .42, 3, crate, .60, .40, .22, 'crate'), (-.02, .45, -6, canister, 'handle_blue')], 1: [(.42, .42, -2, crate, .40, .40, .28, 'crate'), (.02, .44, 5, toolbox, 'dark', .40)],
              2: [(-.70, .42, -2, crate, .60, .40, .28, 'crate'), (.02, .42, 2, crate, .60, .40, .17, 'cabinet_blue')], 3: [(-.02, .42, 1, crate, .60, .40, .17, 'cabinet_blue'), (.52, .44, -8, canister, 'handle_yellow')]}[plan]
    for x, y, yaw, thing, *a in things:
        with placed((x, y, .225), (0, 0, yaw)):
            thing(*a)
    tool_board(width, board)


# ---- cabinets

def castor(x, y, turn=0):
    with placed((x, y, 0), (0, 0, turn)):
        with surface(kind='metal'):
            rbox((-.035, .035), (-.045, .045), (.118, .126), 'zinc', .002, skip='+z')
            for s in (-1, 1):
                with placed((s * .021, 0, 0), (0, 0, 90)):
                    prism([(-.030, .118), (.030, .118), (.012, .045), (-.012, .045)], (-.002, .002), 'zinc', .001)
        with surface(kind='rubber'):
            spin([(.020, -.016), (.046, -.016), (.052, -.010), (.052, .010), (.046, .016), (.020, .016)], 'black', (0, 0, .052), 'x', 12)
        with surface(kind='plastic'):
            spin([(0, -.018), (.030, -.018), (.030, .018), (0, .018)], 'cabinet', (0, 0, .052), 'x', 8)


def cabinet(width, high, colour, drawers, door=0, chest=0):
    """A tool cabinet on wheels. drawers: their heights from the bottom up, as shares; door: width of a door on the right; chest: height of a second cabinet on top."""
    w = width / 2; back, front = .10, .56; low = .126
    for s in (-1, 1):
        castor(s * (w - .075), back + .07, some(-40, 40)); castor(s * (w - .075), front - .07, some(-40, 40))

    def body(z0, z1, heights, right=0.):
        with surface(kind='paint'):
            rbox((-w, w), (back, front), (z0, z1), colour, .010, .13); rbox((-w + .014, w - .014), (front - .006, front + .002), (z0 + .016, z1 - .012), 'hole', .0005)
        z = z0 + .019; k = (z1 - z0 - .030) / sum(heights); edge = w - .017 - right
        for h in heights:
            a, b = z, z + h * k - .005; z += h * k
            with surface(kind='paint'):
                rbox((-w + .017, edge), (front - .003, front + .016), (a, b - .020), colour, .003, .3)
            with surface(kind='metal'):
                rbox((-w + .017, edge), (front - .003, front + .024), (b - .019, b), 'zinc', .004); rbox((-w + .020, edge - .003), (front + .012, front + .0245), (b - .0225, b - .019), 'hole', .001)
        if right:
            with surface(kind='paint'):
                rbox((edge + .005, w - .017), (front - .003, front + .016), (z0 + .019, z1 - .016), colour, .004, .2)
            with surface(kind='plastic', scene='page'):
                rbox((edge + .022, edge + .044), (front + .012, front + .030), ((z0 + z1) / 2 - .06, (z0 + z1) / 2 + .06), 'black', .005)
            for i in range(6):
                flat(rounded((edge + right * .3, edge + right * .75), (z0 + .10 + i * .022, z0 + .110 + i * .022), .004, 2), front + .018, 'hole')
        with surface(kind='chrome', scene='page'):
            spin([(.009, 0), (.009, .004), (0, .005)], 'zinc', (w - .045 - right, front + .016, z1 - .052), 'y', 8)
    body(low, high, drawers, door)
    with surface(kind='plastic'):
        for s in (-1, 1):                                               # corners that protect the walls
            rbox((s * (w - .035), s * (w + .008)), (front - .035, front + .008), (low - .004, low + .05), 'black', .008)
    top = high
    if chest:
        body(high + .004, high + chest, [1, 1, 1.4]); top = high + chest
    with surface(kind='rubber'):
        rbox((-w + .004, w - .004), (back + .004, front + .006), (top, top + .022), 'dark', .007, .2, '-z'); rbox((-w + .022, w - .022), (back + .022, front - .014), (top + .021, top + .024), 'black', .0003, skip='-z')
    with surface(kind='chrome'):                                        # handle at the side
        z = high - .09; tube([(w, back + .07, z), (w + .040, back + .07, z), (w + .052, back + .085, z), (w + .052, front - .085, z), (w + .040, front - .07, z), (w, front - .07, z)], .011, 'zinc', 8)
    return top + .022


# ---- electrics

def switchboard(plan=0, up=None):
    """A steel cabinet at the wall with a door, a lock and pipes that come from the roof at the height up, or from the cable tray of the long walls."""
    wide, z0, z1, deep = ((.80, .55, 2.10, .27), (.60, .85, 1.95, .22))[plan]; w = wide / 2; d = deep
    with surface(kind='paint'):
        rbox((-w, w), (.0, d), (z0, z1), 'cabinet', .008, .2, '-y'); rbox((-w + .022, w - .022), (d - .004, d + .002), (z0 + .022, z1 - .022), 'hole', .0005); rbox((-w + .028, w - .028), (d + .001, d + .020), (z0 + .028, z1 - .028), 'cabinet', .006, .2, '-y')
        rbox((-w - .012, w + .012), (.0, d + .035), (z1, z1 + .014), 'cabinet', .005, .3, '-y')      # a small roof
    with surface(kind='metal'):
        for z in (z0 + .16, (z0 + z1) / 2, z1 - .16):
            spin([(0, -.035), (.009, -.035), (.009, .035), (0, .035)], 'zinc', (-w + .020, d + .012, z), around=10)
    middle = (z0 + z1) / 2
    with surface(kind='plastic', scene='page'):                         # handle that swings out, with its lock; small parts would only leave stains in the light of the door
        flat(rounded((w - .105, w - .063), (middle - .115, middle + .115), .012, 4), d + .022, 'dark'); rbox((w - .098, w - .070), (d + .020, d + .042), (middle - .10, middle + .055), 'black', .007)
    with surface(kind='chrome', scene='page'):
        spin([(.011, 0), (.011, .010), (0, .011)], 'zinc', (w - .084, d + .021, middle + .085), 'y', 12)
    warning(0, d + .022, z1 - .30, (.25, .20)[plan]); flat(rounded((-.10, .10), (z1 - .125, z1 - .075), .004, 2), d + .022, 'white'); label(('DB-1', 'DB-2')[plan], .052, 0, d + .024, z1 - .100, 'black')
    for i in range(7 if plan == 0 else 4):
        flat(rounded((-.13, .13), (z0 + .10 + i * .024, z0 + .110 + i * .024), .004, 2), d + .022, 'hole')
    if plan == 0:
        for i, colour in enumerate(('sign_green', 'handle_yellow', 'handle_red')):       # signal lamps
            with surface(kind='chrome', scene='page'):
                spin([(.016, 0), (.016, .006), (.012, .008)], 'zinc', (-.055 + i * .055, d + .020, z1 - .46), 'y', 12)
            with surface(kind='paint', scene='page'):
                spin([(.0115, 0), (.010, .012), (0, .016)], colour, (-.055 + i * .055, d + .021, z1 - .46), 'y', 12)
    for i, x in enumerate((-.12, .0, .12) if plan == 0 else (-.05, .05)):
        r = (.024, .016, .016)[i]; y = .05; top = up or 6.78
        with surface(kind='plastic'):
            spin([(r + .012, 0), (r + .012, .020), (r + .005, .022), (r + .005, .045), (r, .048)], 'black', (x, y + .03, z1 + .014), around=12)
        with surface(kind='metal'):
            tube([(x, y + .03, z1 + .03), (x, y + .03, 2.26), (x, r - .018, 2.40), *((x, r - .018, z) for z in np.linspace(3.2, top, 5)), *([] if up else [(x, .10, 6.86), (x, .42, 6.94)])], r, 'pipe_grey', 10)
    with placed((0, -.03, 0)):
        for z in np.arange(2.75, (up or 6.78) - .1, 1.3):
            for i, x in enumerate((-.12, .0, .12) if plan == 0 else (-.05, .05)):
                clamp(x, z, (.024, .016, .016)[i])


def control_box():
    """The buttons of a gate: a housing with a lid and four screws, the main switch and a cable that comes from the motor above."""
    with surface(kind='plastic'):
        rbox((-.115, .115), (0, .080), (1.32, 1.70), 'gate', .010, .2, '-y'); rbox((-.111, .111), (.078, .083), (1.324, 1.696), 'dark', .001); rbox((-.115, .115), (.082, .118), (1.32, 1.70), 'white', .012, .2, '-y')
        spin([(.020, 0), (.020, .018), (.013, .020), (.013, .036), (.010, .040)], 'black', (-.02, .045, 1.70), around=12)
    with surface(kind='metal', scene='page'):
        for x in (-.095, .095):
            for z in (1.342, 1.678):
                screw(x, .118, z, .007)
        for z in (1.63, 1.545, 1.46):
            spin([(.0265, 0), (.021, .010)], 'zinc', (-.028, .118, z), 'y', 12)
    with surface(kind='plastic', scene='page'):
        for z, colour in ((1.63, 'dark'), (1.545, 'handle_red'), (1.46, 'dark')):
            spin([(.020, 0), (.020, .014 if colour == 'dark' else .024), (.016, .018 if colour == 'dark' else .028), (0, .020 if colour == 'dark' else .030)], colour, (-.028, .118, z), 'y', 10)
        spin([(.024, 0), (.024, .008), (0, .009)], 'handle_yellow', (0, .118, 1.372), 'y', 16); rbox((-.006, .006), (.124, .142), (1.352, 1.392), 'handle_red', .003)
    for z, s in ((1.63, 1), (1.46, -1)):
        flat([(.030, z - s * .012), (.062, z - s * .012), (.046, z + s * .016)], .120, 'black')
    flat(rounded((.033, .059), (1.532, 1.558), .002, 2), .120, 'handle_red')
    with surface(kind='rubber'):
        tube([(-.02, .045, 1.73), (-.02, .045, 2.25), (-.02, -.008, 2.38), (-.02, -.008, 3.6), (-.02, -.008, 5.0), (0, .10, 5.25)], .010, 'dark', 6)
    with placed((0, -.03, 0)):
        for z in (2.6, 3.4, 4.2, 4.8):
            with surface(kind='metal'):
                rbox((-.045, .005), (0, .004), (z - .008, z + .008), 'zinc', .001, inset=.004); rbox((-.034, -.006), (.002, .036), (z - .008, z + .008), 'zinc', .003)


def bollard():
    """A yellow post with a white ring on a plate with four bolts."""
    with surface(kind='worn'):
        rbox((-.13, .13), (-.13, .13), (0, .012), 'yellow', .003, skip='-z', inset=.01); spin([(.092, .012), (.084, .022), (.084, .78)], 'yellow', around=18, step=.26)
        spin([(.084, .88), (.084, 1.00), (.074, 1.022), (.045, 1.036), (0, 1.040)], 'yellow', around=18)
    with surface(kind='paint'):
        spin([(.084, .78), (.0852, .782), (.0852, .878), (.084, .88)], 'white', around=18, crease=80)
    with surface(kind='metal'):
        for x in (-.103, .103):
            for y in (-.103, .103):
                spin([(.018, .012), (.018, .026), (.009, .027), (.009, .040), (0, .041)], 'zinc', (x, y, 0), around=6)


# ---- stores

def tyre():
    """A lying tyre; its axis is z and its middle at 0."""
    side = [(.300, .105), (.335, .128), (.390, .145), (.452, .141), (.507, .115)]
    with surface(kind='tread'):
        spin([(.507, -.115), (.518, -.090), (.521, 0), (.518, .090), (.507, .115)], 'rubber', around=32, pattern=True, crease=50)
    with surface(kind='rubber'):
        spin([(r, -h) for r, h in side], 'rubber', around=32, crease=50); spin(side[::-1], 'rubber', around=32, crease=50); spin([(.300, .105), (.300, -.105)], 'black', around=32)      # as many pieces as the tread, or there are cracks


def tyre_rack(count, upper=None, step=.345):
    """A rack with two rows of tyres that stand on two beams each."""
    wide = count * step + .10; w = wide / 2; high = 2.42; y0, y1 = .31, .77
    with surface(kind='paint'):
        for s in (-1, 1):
            x = s * w
            for y in (y0, y1):
                rbox((x - .035, x + .035), (y - .03, y + .03), (.006, high), 'uprights', .005, .35, '-z'); rbox((x - .06, x + .06), (y - .055, y + .055), (0, .006), 'uprights', .001, skip='-z', inset=.01)
                for z in np.arange(.15, high - .05, .10):
                    if y == y1:
                        flat(rounded((x - .008, x + .008), (z - .016, z + .016), .006, 3), y + .032, 'hole')
            zs = np.linspace(.25, high - .2, 5)
            for i, (a, b) in enumerate(zip(zs, zs[1:])):
                p, q = (y0, y1) if i % 2 else (y1, y0); tube([(x, p, a), (x, q, b)], .012, 'uprights', 6, caps=False)
    for z, n in ((.24, count), (1.38, count if upper is None else upper)):
        with surface(kind='metal'):
            for y in (y0, y1):
                rbox((-w + .036, w - .036), (y - .022, y + .022), (z - .055, z), 'zinc', .008, .3)
                for s in (-1, 1):
                    rbox((s * (w - .040), s * (w - .034)), (y - .036, y + .036), (z - .10, z + .05), 'zinc', .001)
        lift = np.sqrt(.521 ** 2 - (.022 - (y1 - y0) / 2) ** 2)
        for i in range(n):
            with placed((-w + .05 + (i + .5) * step + some(-.008, .008), (y0 + y1) / 2, z + lift), (0, 90, some(-2, 2))):
                with placed(turn=(0, 0, some(0, 360))):
                    tyre()
                if rng.random() < .6:                                    # a paper label with print and a coloured stripe
                    with placed(turn=(0, 0, 90 + some(-19, -12))):
                        around(.5235, -9, 9, -.050, .050, 'gate'); around(.5255, 4.5, 9, -.050, .050, ('handle_blue', 'handle_red', 'handle_yellow')[(i + n) % 3])
                        for a, b, w_ in ((1, 2.8, .040), (-1.6, -.6, .040), (-3.4, -2.4, .028), (-7.6, -5, .036)):
                            around(.5255, a, b, -.040, -.040 + 2 * w_, 'dark', 3)


def tyre_stack(count=3):
    for i in range(count):
        with placed((some(-.02, .02), .60 + some(-.02, .02), .146 + i * .291), (0, 0, some(0, 360))):
            tyre()


def drum(colour, label_colour='white', pump=False):
    """A steel drum for 200 litres, with its hoops, a rim, two plugs and a label."""
    hoop = lambda z: [(.286, z - .022), (.293, z - .012), (.298, z), (.293, z + .012), (.286, z + .022)]
    with surface(kind='paint'):
        spin([(.280, 0), (.292, .004), (.292, .016), (.286, .022), *hoop(.29), *hoop(.585), (.286, .855), (.292, .861), (.292, .876), (.286, .880), (.280, .876), (.278, .862), (0, .862)], colour, around=36, crease=62, step=.14)
        around(.289, 62, 118, .35, .47, 'white', 9); around(.289, 62, 118, .47, .525, label_colour, 9)
        for low, high, a, b in ((.435, .455, 72, 113), (.415, .421, 80, 113), (.400, .406, 84, 113), (.385, .391, 76, 113), (.362, .385, 66, 72)):
            around(.291, a, b, low, high, 'dark', 7)
    with surface(kind='metal'):
        spin([(.034, .862), (.034, .872), (.028, .875), (0, .873)], 'zinc', (.0, .20, 0), around=12); spin([(.018, .862), (.018, .870), (0, .872)], 'zinc', (0, -.20, 0), around=10)
        if pump:
            spin([(.020, .87), (.020, 1.16), (.030, 1.165), (.030, 1.22), (0, 1.23)], 'zinc', (0, .20, 0), around=12); tube([(0, .20, 1.19), (.06, .22, 1.20), (.15, .25, 1.19), (.17, .26, 1.13)], .013, 'zinc', 8, 3); tube([(-.02, .20, 1.20), (-.10, .20, 1.24), (-.12, .20, 1.36)], .009, 'edge', 6, 3)


def drums(colours, pump=None):
    """Drums on a low steel tray that catches what drips."""
    wide = len(colours) * .66 + .06; w = wide / 2
    with surface(kind='worn'):
        rbox((-w, w), (.08, .80), (.02, .15), 'yellow', .006, .2, '-z'); rbox((-w + .012, w - .012), (.092, .788), (.149, .152), 'edge', .0003, skip='-z')
        for x in (-w + .12, w - .12):
            rbox((x - .05, x + .05), (.10, .78), (0, .03), 'edge', .003, skip='-z')
    for i, colour in enumerate(colours):
        with placed((-w + .36 + i * .66, .44, .15), (0, 0, some(-14, 14))):
            drum(colour, ('sign_red', 'handle_yellow', 'handle_blue')[i % 3], pump == i)


def pallet():
    """A wooden pallet of 1.2 x 0.8 m, with its long side to the viewer; its middle is at 0."""
    with surface(kind='wood'):
        for y, d in ((-.35, .10), (0, .145), (.35, .10)):
            rbox((-.60, .60), (y - d / 2, y + d / 2), (0, .022), 'pallet', .003, .4, '-z')
            for x in (-.5275, 0, .5275):
                rbox((x - .0725, x + .0725), (y - d / 2, y + d / 2), (.022, .100), 'pallet', .003, skip='-z+z')
        for x in (-.5275, 0, .5275):
            rbox((x - .0725, x + .0725), (-.40, .40), (.100, .122), 'pallet', .003)
        for i, y in enumerate((-.3275, -.18, 0, .18, .3275)):
            d = (.145, .10, .145, .10, .145)[i]; rbox((-.60, .60), (y - d / 2, y + d / 2), (.122, .144), 'pallet', .003, .3)


def carton(wide, deep, high, look_=0, words=None):
    """A box of cardboard. look_ 0: its long side with arrows and a label, 1: its short side with the tape and the edges of the flaps, 2: strapped, with a large label; words: printed on it."""
    w, d = wide / 2, deep / 2; y = d + .002
    with surface(kind='card'):
        rbox((-w, w), (-d, d), (0, high), ('card', 'carton_light', 'carton_dark')[look_], .004, .16)
        if look_ == 1:
            with surface(scene='page'):
                rbox((-.030, .030), (-d + .002, d + .002), (high - .002, high + .002), 'tape', .0003); rbox((-.030, .030), (d - .002, d + .002), (high - .11, high + .002), 'tape', .0003); rbox((-.030, .030), (d - .002, d + .002), (0, .09), 'tape', .0003)
        else:
            with surface(scene='page'):
                rbox((-w + .002, w - .002), (-.030, .030), (high - .002, high + .002), 'tape', .0003)
                for s in (-1, 1):
                    rbox((s * (w - .002), s * (w + .002)), (-.030, .030), (high * .72, high + .002), 'tape', .0003)
    if look_ == 1:
        for x in (-.0315, .0315):
            flat([(x - .001, high - .11), (x + .001, high - .11), (x + .001, high), (x - .001, high)], y + .001, 'wood')
        for s in (-1, 1):                                               # edges of the flaps
            flat([(s * .034, high * .5 - .002), (s * (w - .004), high * .5 - .002), (s * (w - .004), high * .5 + .001), (s * .034, high * .5 + .001)], y, 'wood')
    wide_, high_ = (.14, .10) if look_ != 2 else (.21, .15); x1 = (w - .05, -w + .05 + wide_, .10)[look_]; z1 = (high - .05, high * .42, high - .12)[look_]
    flat(rounded((x1 - wide_, x1), (z1 - high_, z1), .002, 2), y, 'white')
    for a, b, c, e in ((.10, .62, .22, .30), (.10, .80, .42, .47), (.10, .70, .54, .59), (.10, .45, .66, .71), (.62, .90, .62, .90)):
        flat([(x1 - wide_ * (1 - a), z1 - high_ * e), (x1 - wide_ * (1 - b), z1 - high_ * e), (x1 - wide_ * (1 - b), z1 - high_ * c), (x1 - wide_ * (1 - a), z1 - high_ * c)], y + .002, 'dark')
    if look_ != 1:
        for x in (-w + .07, -w + .13):
            flat([(x - .006, .045), (x + .006, .045), (x + .006, .085), (x + .020, .085), (x, .112), (x - .020, .085), (x - .006, .085)], y, 'dark')
        flat([(-w + .045, .032), (-w + .155, .032), (-w + .155, .038), (-w + .045, .038)], y, 'dark')
    if words:
        label(words, .058, (.05, .0, .12)[look_], y, (high * .42, high * .72, .10)[look_], 'dark')
    if look_ == 2:
        with surface(kind='plastic', scene='page'):
            for x in (-w * .55, w * .55):                               # straps
                rbox((x - .008, x + .008), (-d, d + .003), (high - .002, high + .003), 'dark', .0005); rbox((x - .008, x + .008), (d - .002, d + .004), (0, high + .003), 'dark', .0005); rbox((x - .014, x + .014), (d, d + .007), (high * .60, high * .60 + .03), 'zinc', .001)


def goods(plan):
    """A pallet with cartons or crates."""
    with placed((0, .52, 0), (0, 0, some(-1.5, 1.5))):
        pallet()
        things = {0: [(-.29, 0, .144, 1, carton, .56, .70, .46, 0, 'FILTERS'), (.30, .02, .144, -2, carton, .54, .66, .40, 1), (-.24, -.02, .605, 4, carton, .50, .56, .30, 1), (.33, .0, .545, -6, carton, .38, .46, .24, 0)],
                  1: [(-.30, -.19, .144, 0, crate, .60, .40, .28, 'crate'), (-.30, .21, .144, 0, crate, .60, .40, .28, 'crate'), (.31, .20, .144, 0, crate, .60, .40, .28, 'cabinet_blue'), (.31, -.20, .144, 0, crate, .60, .40, .28, 'crate'),
                      (-.30, .20, .425, 1, crate, .60, .40, .28, 'cabinet_blue'), (-.30, -.20, .425, 0, crate, .60, .40, .28, 'crate'), (.31, .20, .425, -1, crate, .60, .40, .17, 'crate'), (-.30, .20, .706, -1, crate, .60, .40, .22, 'crate')],
                  2: [(0, 0, .144, 1, carton, 1.10, .74, .62, 2, 'GLASS'), (-.22, .02, .765, -3, carton, .60, .50, .28, 0)],
                  3: [(-.36, .02, .144, 0, carton, .40, .70, .32, 1), (.05, .0, .144, 1, carton, .40, .72, .32, 1), (.42, .02, .144, -1, carton, .32, .66, .52, 0), (-.16, .02, .465, -2, carton, .72, .60, .36, 0, 'BRAKE PADS'), (-.30, .03, .825, 7, carton, .34, .40, .22, 1)]}[plan]
        for x, y, z, yaw, thing, *a in things:
            with placed((x, y, z), (0, 0, yaw)):
                thing(*a)


# ---- safety, doors, hoses

def extinguisher(plan=0):
    """A fire extinguisher on its bracket below a red sign; plan 1 has a second one with a wide black horn."""
    rbox((-.112, .112), (0, .004), (1.578, 1.802), 'white', .001, skip='-y'); flat(rounded((-.106, .106), (1.584, 1.796), .010, 4), .006, 'sign_red')
    flat(rounded((-.040, .012), (1.605, 1.715), .014, 4), .008, 'white'); flat([(-.024, 1.715), (-.004, 1.715), (-.004, 1.733), (.038, 1.752), (.038, 1.760), (-.030, 1.744)], .008, 'white')
    flat([(.040, 1.605), (.066, 1.605), (.080, 1.632), (.070, 1.672), (.060, 1.650), (.050, 1.690), (.030, 1.640)], .008, 'white')
    for x, gas in ((0, False), (.27, True))[:1 + plan]:
        with placed((x, .115, .52)):
            r, h = (.080, .50) if not gas else (.068, .58)
            with surface(kind='paint'):
                spin([(r * .80, 0), (r * .97, .012), (r, .04), (r, h - .07), (r * .90, h - .03), (r * .62, h), (.022, h + .018)], 'sign_red', around=26, crease=60, step=.12)
                around(r + .002, 40, 140, h * .38, h * .72, 'white', 9)
                for low, high, a, b, colour in ((.63, .70, 48, 132, 'sign_red'), (.50, .60, 52, 84, 'dark'), (.50, .60, 96, 128, 'dark'), (.41, .425, 50, 130, 'dark'), (.445, .46, 50, 130, 'dark')):
                    around(r + .004, a, b, h * low, h * high, colour)
            with surface(kind='metal'):
                spin([(.024, h + .012), (.024, h + .030), (.017, h + .034), (.017, h + .062), (0, h + .064)], 'brass', around=12); spin([(r + .003, h * .80), (r + .003, h * .80 + .022)], 'zinc', around=22); rbox((-.02, .02), (-.115, -r + .004), (h * .78, h * .84), 'zinc', .002)
                spin([(.017, 0), (.017, .012), (0, .013)], 'white', (0, .016, h + .046), 'y', 12)
            with surface(kind='plastic'):
                with placed((.004, 0, h + .060), (0, -14, 0)):
                    rbox((-.020, .115), (-.010, .010), (.012, .022), 'black', .003)
                with placed((.004, 0, h + .052), (0, 8, 0)):
                    rbox((-.010, .105), (-.010, .010), (-.006, .004), 'black', .003)
            with surface(kind='rubber'):
                if gas:
                    tube([(-.015, 0, h + .045), (-.065, .02, h + .03), (-.105, .03, h - .06), (-.108, .03, h - .16)], .009, 'black', 8, 4); spin([(.050, .10), (.046, .13), (.018, h - .20), (.014, h - .15), (0, h - .15)], 'black', (-.108, .03, 0), around=16, crease=60)
                else:
                    tube([(-.015, 0, h + .045), (-.070, .02, h + .035), (-.102, .035, h - .08), (-.098, .040, .18), (-.094, .040, .10)], .010, 'black', 8, 4)


def door(high=2.08):
    """A steel door in its frame, with a closer, and a lit sign above it."""
    with surface(kind='paint'):
        for s in (-1, 1):
            rbox((s * .48, s * .56), (-.02, .045), (0, high + .08), 'frame', .006, .4, '-z-y')
        rbox((-.56, .56), (-.02, .045), (high, high + .08), 'frame', .006, .4, '-y'); rbox((-.482, .482), (-.01, .004), (0, high + .002), 'hole', .0005, skip='-y-z')
        rbox((-.474, .474), (.002, .026), (.008, high - .006), 'cabinet', .004, .16, '-y')
    with surface(kind='metal', scene='page'):
        rbox((-.44, .44), (.025, .028), (.03, .24), 'zinc', .001); rbox((.375, .425), (.025, .033), (.93, 1.17), 'zinc', .004); rbox((-.48, .48), (.0, .012), (0, .008), 'zinc', .002, skip='-z')
        for z in (.25, 1.05, 1.85):
            spin([(0, -.05), (.010, -.05), (.010, .05), (0, .05)], 'zinc', (-.482, .040, z), around=10)
        spin([(.007, 0), (.007, .003), (0, .003)], 'hole', (.400, .033, .975), 'y', 8)
    with surface(kind='chrome'):
        tube([(.400, .033, 1.08), (.400, .078, 1.08), (.392, .086, 1.08), (.280, .086, 1.08)], .010, 'zinc', 8)
        rbox((-.40, -.17), (.026, .078), (high - .13, high - .065), 'cabinet', .006); rbox((-.42, .0), (.044, .060), (high + .018, high + .038), 'zinc', .003); tube([(-.34, .052, high - .066), (-.34, .052, high - .040), (-.08, .052, high + .026)], .008, 'zinc', 6)
    with placed((0, -.03, 0)), surface(kind='plastic'):                 # the sign hangs on the light sheets above the dark band
        rbox((-.23, .23), (0, .075), (2.33, 2.53), 'white', .008, .2, '-y'); flat(rounded((-.215, .215), (2.345, 2.515), .006, 3), .077, 'sign_green'); label('EXIT', .155, 0, .079, 2.432, 'white', 4)


def hose(colour='cabinet_blue', turns=5):
    """An air hose wound over a hook, with the filter, the gauge and the valve it is connected to."""
    with surface(kind='metal'):
        rbox((-.07, .07), (0, .006), (1.60, 1.74), 'zinc', .003, skip='-y'); rbox((-.055, .055), (0, .13), (1.655, 1.672), 'zinc', .004); rbox((-.055, .055), (.122, .130), (1.66, 1.71), 'zinc', .003)
    with surface(kind='rubber'):
        for i in range(turns):
            a, b = .155 + .008 * (i % 3) + some(0, .012), .31 + .016 * i + some(-.008, .008); y = .022 + .022 * i; t = np.radians(np.linspace(90, 450, 13)[:-1] + 1e-3); k = some(-.012, .012)
            P = [(a * np.sign(np.cos(q)) * abs(np.cos(q)) ** .85 * (.82 + .18 * (1 - np.sin(q)) / 2 * 2) + k * (1 - np.sin(q)), y, 1.685 - b + b * np.sin(q)) for q in t]; tube(P + P[:1], .0105, colour, 5, 3, caps=False)
        tube([(-.045, .120, 1.683), (-.155, .125, 1.50), (-.205, .11, 1.20), (-.29, .09, 1.09), (-.345, .07, 1.24), (-.345, .055, 1.42)], .0105, colour, 6, 5)
        tube([(.045, .125, 1.683), (.150, .13, 1.50), (.190, .13, 1.18), (.185, .12, .86)], .0105, colour, 6, 5)
    with surface(kind='chrome'):
        spin([(.011, .78), (.016, .80), (.016, .845), (.012, .865)], 'brass', (.185, .12, 0), around=10)
    with placed((-.345, 0, 0)):
        with placed((0, -.03, 0)):
            for z in (2.7, 3.9, 5.1, 6.2):
                clamp(0, z, .0135)
        with surface(kind='metal'):
            tube([(0, .055, 1.70), (0, .055, 2.26), (0, -.0045, 2.40), (0, -.0045, 3.6), (0, -.0045, 5.0), (0, -.0045, 6.40), (0, .07, 6.52), (0, .16, 6.55), (0, .46, 6.55)], .0135, 'pipe_grey', 8)      # from the main along the wall
            spin([(.010, 1.40), (.0155, 1.40), (.018, 1.42), (.018, 1.45), (.030, 1.455), (.030, 1.468)], 'brass', (0, .055, 0), around=10)
        with surface(kind='plastic'):
            rbox((-.032, .032), (.012, .098), (1.60, 1.68), 'cabinet', .008); spin([(.027, 1.46), (.030, 1.47), (.030, 1.60)], 'glass_green', (0, .055, 0), around=14); spin([(.022, 1.68), (.022, 1.715), (.018, 1.72), (0, 1.72)], 'black', (0, .055, 0), around=12)
        with surface(kind='chrome'):
            spin([(.026, 0), (.026, .016), (.023, .018)], 'zinc', (0, .098, 1.64), 'y', 16)
        flat(arc(0, 1.64, .0235, 0, 337, 14), .112, 'white'); flat([(-.002, 1.632), (.002, 1.632), (.014, 1.655), (.012, 1.656)], .114, 'sign_red')
        with surface(kind='metal'):
            rbox((-.012, .012), (.04, .07), (1.725, 1.755), 'brass', .003)
        with surface(kind='plastic'):
            rbox((-.006, .070), (.075, .083), (1.735, 1.747), 'sign_red', .003)


def cone():
    """A traffic cone; the camera can come close to it."""
    with surface(kind='plastic'):
        rbox((-.19, .19), (-.19, .19), (.012, .036), 'cone', .010, .1, '-z')
        for x in (-.15, .15):
            for y in (-.15, .15):
                rbox((x - .035, x + .035), (y - .035, y + .035), (0, .014), 'cone', .004, skip='-z+z')
        r = lambda z: .137 - .112 * (z - .036) / .62
        spin([(.160, .036), (.147, .040), (.139, .050), (r(.075), .075), (r(.195), .195)], 'cone', around=48, crease=60, step=.05); spin([(r(.335), .335), (r(.435), .435)], 'cone', around=48, step=.05); spin([(r(.525), .525), (r(.63), .63), (r(.64) - .003, .640), (.019, .642), (.014, .638), (.014, .60)], 'cone', around=48, crease=60, step=.05)
        for a, b in ((.195, .335), (.435, .525)):                       # sleeves that shine back
            spin([(r(a), a), (r(a) + .0025, a + .0015), (r(b) + .0025, b - .0015), (r(b), b)], 'white', around=48, step=.05)
