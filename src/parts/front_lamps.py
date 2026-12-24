"""Headlights and front fog lamps: everything behind the clear covers. The openings are cut in body.py.

Outlines are (s, t), read from a photo. The bezel is a silver sheet with two openings: the main one with the lens
in a ring, and the high beam with a fluted reflector and a bulb. Strips of clear plastic lie on the bezel; the upright one is lit.
"""
import numpy as np

import shell
import sizes as s
from kit import bright, join as unite, turned
from lines import LINE, join, rounded, spaced
from panels import FOG
from skin import distance, fill, offset, patch, ramp, ribbon, strip, to_object, well

MAIN = rounded([(1.179, 1.004), (1.119, .974), (.993, .908), (.980, .818), (1.042, .829), (1.105, .845), (1.150, .878)], [.012, .02, .012, .012, .02, .03, .03])
HIGH = rounded([(.936, .879), (.700, .775), (.747, .765), (.894, .797), (.921, .809), (.931, .828)], [.010, .006, .008, .014, .014, .014])
GUIDE = [(1.213, 1.018), (1.200, .955), (1.180, .885), (1.170, .866), (1.152, .851), (1.109, .834), (1.042, .817), (.9665, .7995)]      # clear strip, from the outer end down and inwards
BAR = [(.987, .911), (.970, .797)], [(.953, .895), (.947, .793)]      # the two edges of the lit strip between the openings
FRAME = [(.9475, .889), (.938, .828), (.926, .803), (.897, .787), (.820, .770), (.748, .754), (.680, .766)]      # thin clear strip around the high beam
TOP = join(FRAME[-1], offset(LINE['lamp_top'], -.0165)[5:-3])         # and along the upper edge
SMOKE = offset(LINE['lamp_rear'], -.0135)               # dark strip along the outer end
SMOKE = join(SMOKE[0] + (SMOKE[0] - SMOKE[1]) * .8, SMOKE, SMOKE[-1] + (SMOKE[-1] - SMOKE[-2]) * .8)
BULB = shell.point(.854, .826)[0][1:]                   # Y, Z of the high beam bulb
DEEP, RIM = -.046, -.013                                # the bezel in its middle and at its edge


def outline():
    """The edge of the bezel: just under the cover."""
    o = join(LINE['lamp_top'], LINE['lamp_rear'][1:], LINE['lamp_low'][1:-1])
    return offset(np.concatenate([o, o[:1]]), -.0045)[:-1]


EDGE = outline()


def bezel(x, t):
    d = distance(np.concatenate([EDGE, EDGE[:1]]), x, t)
    return RIM + (DEEP - RIM) * ramp(.002, .013, d)


def smooth(line, n=90):
    """More points on a line, with its corners rounded."""
    p = np.asarray(line, float); run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    at = np.linspace(-.02, run[-1] + .02, n + 40); q = np.stack([np.interp(at, run, v) for v in p.T], 1); w = np.hanning(13)[1:-1]; w /= w.sum()
    q = np.stack([np.convolve(v, w, 'valid') for v in q.T], 1)
    return q[(np.hypot(*(q - p[0]).T) > .003) & (np.hypot(*(q - p[-1]).T) > .003)]


def fluted(o, middle, every, step):
    """Points for a surface with upright flutes, over the outline o: five rows for every flute, two of them right beside its edges, so that few points give clean edges."""
    k = np.arange(np.floor((o[:, 0].min() - middle) / every), np.ceil((o[:, 0].max() - middle) / every)); across = (middle + every * (k[:, None] + (.06, .27, .5, .73, .94))).ravel()
    return np.stack([a.ravel() for a in np.meshgrid(across, np.arange(o[:, 1].min(), o[:, 1].max(), step))], 1)


def dish_facing(name, o, x, sign, points, step):
    """A reflector seen from the front, with its own points (y, z) and with normals that are exact between the flutes."""
    v, f = fill(o, (), step, (), points); (y, z), h = v.T, 5e-4
    n = np.stack([np.ones(len(v)), sign * (x(y - h, z) - x(y + h, z)) / (2 * h), (x(y, z - h) - x(y, z + h)) / (2 * h)], 1); n /= np.linalg.norm(n, axis=1, keepdims=True); p = np.stack([x(y, z), sign * y, z], 1)
    return to_object(name, p, n, p, n, f if sign > 0 else f[:, ::-1], 'lamp_mirror', 0)


def headlight(sign):
    lens = (s.FRONT_LAMP_LENS[0], *s.FRONT_LAMP_LENS[1:])
    edge = spaced(EDGE, .010); closed = np.concatenate([edge, edge[:1]]); rows = [(d, offset(closed, -d)[:-1]) for d in (.002, .0045, .0075, .0105, .0135, .0175)]      # where the bezel goes down behind its edge
    silver = [patch(f'bezel_{sign}', edge, 'lamp_silver', bezel, sign, step=.02, holes=(MAIN, HIGH), h=4e-3, flange=.008, extra=np.concatenate([q[distance(closed, *q.T) > .97 * d] for d, q in rows]))]
    # behind the main opening: upright flutes on the outer side, steps around the lens elsewhere
    y0, z0 = lens[1:]

    def shroud(x, t):
        p = shell.point(x, t); r = np.hypot(p[:, 1] - y0, p[:, 2] - z0)
        flutes = .010 * np.abs(np.sin(np.pi * x / .017)) * ramp(1.095, 1.115, x)
        return -.092 + flutes + .020 * ramp(.105, .060, r) * -1 + .004 * np.floor(np.clip(r - .058, 0, .06) / .012)
    # points: upright rows on the flutes, elsewhere circles around the lens, two of them right beside every step
    o = offset(join(MAIN, MAIN[:1]), -.006)[:-1]; upright = fluted(o, 0, .017, .003); r, w = (q.ravel() for q in np.meshgrid(.058 + .012 * (np.arange(6)[:, None] + (.09, .36, .64, .91)), np.arange(0, 2 * np.pi, .065)))
    circles = shell.on_front(y0 + r * np.cos(w), z0 + r * np.sin(w)); points = np.concatenate([upright[upright[:, 0] > 1.097], circles[circles[:, 0] < 1.096]])
    mirror = [patch(f'shroud_{sign}', o, 'lamp_mirror', shroud, sign, step=.008, flange=0, h=8e-4, extra=points)]
    ring = [(.057, -.085), (.057, -.004), (.0555, -.0008), (.053, 0), (.0505, -.0012), (.0495, -.004), (.0465, -.005), (.0465, -.009), (.0435, -.010), (.0425, -.014), (.0405, -.015), (.0405, -.022)]
    silver.append(turned(f'ring_{sign}', lens, ring, 'lamp_silver', sign, 54))
    a = np.linspace(np.pi / 2, 0, 11)
    glass = [turned(f'lens_{sign}', (lens[0] - .018, y0, z0), [(.040 * np.sin(b), .020 * np.cos(b)) for b in a[:-1]] + [(0, .020)], 'lamp_lens', sign, 48)]
    # high beam: a dish with upright flutes, cut off by its opening
    yb, zb = BULB

    def dish(y, z):
        q = shell.on_front(y.ravel(), z.ravel()); front = shell.point(*q.T)[:, 0] - .054 * shell.normal(*q.T)[:, 0]; r = np.hypot(y - yb, z - zb)
        return front - .055 * np.exp(-(r / .085) ** 2) - .006 * (1 - np.abs(np.sin(np.pi * (y - yb) / .0135)) * ramp(.018, .03, r))
    back = dish(np.array([yb]), np.array([zb]))[0]
    high = shell.point(*offset(join(HIGH, HIGH[:1]), -.005)[:-1].T)[:, 1:]
    mirror.append(dish_facing(f'dish_{sign}', high, dish, sign, fluted(high, yb, .0135, .006), .012))
    bulb = (back, yb, zb)
    silver.append(turned(f'socket_{sign}', bulb, [(.018, -.01), (.018, .010), (.0165, .0118), (.0145, .0118), (.0135, .010), (.0135, -.01)], 'lamp_silver', sign, 28))
    mirror.append(turned(f'cap_{sign}', bulb, [(.0085, -.01), (.0085, .022), (.0075, .0255), (.005, .0275), (0, .0283)], 'lamp_mirror', sign, 24))
    dark = [well(f'well{i}_{sign}', offset(join(o, o[:1]), -.0006)[:-1], 'lamp_dark', DEEP - .004, -.125, sign) for i, o in enumerate((MAIN, HIGH))]
    base, guide = DEEP - .002, smooth(GUIDE); bend = (guide[:, 1] > .885).sum() + 1; along = lambda d, part=slice(None): offset(guide, d)[part]
    edges = [np.array(e) for e in BAR]
    panel = np.array([edges[1][0] + (.001, -.003), edges[0][0] + (-.001, -.004), edges[0][1] + (-.001, .003), edges[1][1] + (.001, .002)])
    clear = [strip(f'guide_{sign}', guide[:bend], .0078, .010, 'lamp_guide', base, sign, .0009, .0062), strip(f'guide_low_{sign}', guide[bend - 1:], .0078, .010, 'lamp_guide', base, sign, step=.006),
             strip(f'frame_{sign}', smooth(FRAME), .0035, .010, 'lamp_guide', base, sign, step=.007), strip(f'top_{sign}', TOP, .0030, .011, 'lamp_guide', base, sign, step=.012)]
    mirror += [strip(f'edge{i}_{sign}', line, wide, height, 'lamp_mirror', base, sign, step=.006) for i, (line, wide, height) in enumerate((
        (along(.0093), .0013, .013), (along(-.0093), .0013, .013), (along(.0027, slice(bend, None)), .0008, .0115), (along(-.0027, slice(bend, None)), .0008, .0115), (edges[0], .0020, .013), (edges[1], .0020, .013)))]
    lit = [patch(f'lit_{sign}', panel, 'lamp_lit', base + .008, sign, step=.01, flange=.008)]
    smoke = [patch(f'smoke_{sign}', ribbon(SMOKE, .0125), 'lamp_smoke', -.0095, sign, step=.015, flange=.02)]
    return dict(silver=silver, mirror=mirror, lens=glass, guide=clear, lit=lit, smoke=smoke, dark=dark)


def fog_lamp(sign):
    x, y, z = FOG; at = (x, y, z)
    ring = [(.0515, -.045), (.0560, -.0055), (.0562, -.003), (.0550, -.0008), (.0530, 0), (.0505, -.0006), (.0478, -.003), (.0465, -.0065), (.0465, -.010)]
    chrome = [turned(f'fog_ring_{sign}', at, ring, 'chrome', sign, 54)]
    black = [turned(f'fog_tube_{sign}', at, [(.0468, -.008), (.0400, -.0100), (.0380, -.0125), (.0380, -.05), (0, -.05)], 'plastic_black', sign, 54)]
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False); disc = np.stack([y + .0378 * np.cos(a), z + .0378 * np.sin(a)], 1)

    def dish(b, c):
        r = np.hypot(b - y, c - z)
        return x - .042 + 17 * r ** 2 - .0030 * np.abs(np.sin(np.pi * (b - y) / .0105)) * ramp(.011, .018, r) * ramp(.0375, .032, r)
    mirror = [dish_facing(f'fog_dish_{sign}', disc, dish, sign, fluted(disc, y, .0105, .004), .006)]
    mirror.append(turned(f'fog_cap_{sign}', at, [(.0065, -.042), (.0065, -.022), (.0055, -.0195), (0, -.0185)], 'lamp_mirror', sign, 24))
    silver = [turned(f'fog_socket_{sign}', at, [(.0115, -.043), (.0115, -.034), (.0105, -.033), (.0090, -.033), (.0085, -.043)], 'lamp_silver', sign, 28)]
    dome = [(.0382 * np.sin(b), -.0125 + .008 * np.cos(b)) for b in np.linspace(np.pi / 2, 0, 7)[:-1]] + [(0, -.0045)]
    cover = [turned(f'fog_cover_{sign}', at, dome, 'clear_cover', sign, 48)]
    return dict(chrome=chrome, black=black, fog_mirror=mirror, fog_silver=silver, cover=cover)


def build():
    groups = {}
    for make in (headlight, fog_lamp):
        for sign in (1, -1):
            for kind, objects in make(sign).items():
                groups.setdefault(kind, []).extend(objects)
    for kind, objects in groups.items():
        made = unite(f'front_lamps_{kind}', objects)
        if kind not in ('cover', 'black', 'chrome'):
            bright([made], .3 if kind.startswith('fog') else .5)
