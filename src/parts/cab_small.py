"""Small things behind the windscreen: the two fans on the pillars, the interior mirror, the sun blinds with their rods. Places from photos of the
inside through the fitted cameras, and from one of the outside."""
import numpy as np

import kit
import shell
from lines import rounded
from steering import tube

FAN, FAN_ROOT = np.array((5.795, .990, 1.970)), np.array((5.745, 1.180, 1.985))      # middle of the blades and foot of the arm, on the left; the right one is mirrored
FAN_LOOKS = np.array((-1, -.38, .30))                 # towards the driver
MIRROR, MIRROR_ROOT = np.array((5.610, -.925, 2.775)), np.array((5.600, -1.185, 2.850))
MIRROR_LOOKS = np.array((-.82, .54, -.19))            # halfway between the driver's eyes and the passengers
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
flip = lambda p, sign: np.asarray(p, float) * (1, sign, 1)


def fan(sign):
    hub, axis, root = flip(FAN, sign), unit(flip(FAN_LOOKS, sign)), flip(FAN_ROOT, sign); u = unit(np.cross((0, 0, 1), axis)); w = np.cross(axis, u); at = lambda x, y, z: hub + u * x + w * y + axis * z
    black = [kit.turned('fan_motor', hub, [(.012, -.074), (.024, -.066), (.027, -.014), (.022, -.010), (.0215, .012), (.018, .0185), (.008, .0215), (0, .0215)], 'in_black', axis=axis, segments=20, angle=40)]
    for k in range(3):                                # a blade is a round leaf that is twisted and a little hollow
        turn = np.radians(100 + 120 * k); along, across = np.array((np.cos(turn), np.sin(turn))), np.array((-np.sin(turn), np.cos(turn))); a = np.arange(22) * 2 * np.pi / 22; p = [(0, 0)] + [(r * np.cos(b), r * np.sin(b)) for r in (.65, 1) for b in a]
        places = []
        for x, y in p:
            r, side = .052 + .0400 * x, .0410 * y * (1 - .10 * x); q = along * r + across * side; places.append(at(*q, .001 - side * .42 * (1 - .35 * x) - .10 * (x * x + y * y) * .03))
        f = [(0, 1 + i, 1 + (i + 1) % 22) for i in range(22)] + [(1 + 22 * j + i, 1 + 22 * (j + 1) + i, 1 + 22 * (j + 1) + (i + 1) % 22, 1 + 22 * j + (i + 1) % 22) for j in range(1) for i in range(22)]; n = len(places); back = [q - axis * .0016 for q in map(np.array, places)]
        rim = [(1 + 22 + i, n + 1 + 22 + i, n + 1 + 22 + (i + 1) % 22, 1 + 22 + (i + 1) % 22) for i in range(22)]
        black.append(kit.sharp(kit.mesh('fan_blade', np.array([*places, *back]).tolist(), [*f, *(tuple(i + n for i in t)[::-1] for t in f), *rim], 'in_black', smooth=True), 50))
    behind = at(0, 0, -.066); inward = unit(flip((-.25, -1, .05), sign)); knee = root + inward * .055; way = [behind, behind - axis * .022, (behind - axis * .040) * .45 + knee * .55 + (0, 0, .010), knee, root + inward * .004]; k = np.linspace(0, len(way) - 1, 13)
    p = np.stack([np.interp(k, range(len(way)), c) for c in np.array(way).T], 1)
    for _ in range(3): p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    black.append(tube('fan_arm', p, .0052, 'in_black', 8)); black.append(kit.turned('fan_joint', knee, [(.004, -.012), (.0095, -.010), (.0105, 0), (.0095, .010), (0, .012)], 'in_black', axis=(0, 0, 1), segments=12, angle=60))
    black.append(kit.turned('fan_foot', root, [(.026, -.012), (.026, .003), (.024, .006), (.010, .008), (.008, .014), (0, .015)], 'in_black', axis=inward, segments=16, angle=40)); return black


def mirror():
    axis = unit(MIRROR_LOOKS); u = unit(np.cross((0, 0, 1), axis)); w = np.cross(axis, u); o = rounded([(-.150, -.085), (.150, -.085), (.150, .085), (-.150, .085)], .036, 7); n = len(o); reach = np.array((.150, .085))
    at = lambda q, z: MIRROR + u * q[:, :1] + w * q[:, 1:] + axis * np.reshape(z, (-1, 1)); shrink = lambda d: o * (1 - d / reach)       # the outline, moved inwards by d
    rows = [(shrink(.0100), .0065), (shrink(.0060), .0100), (shrink(.0020), .0090), (shrink(0), .0050), (shrink(0), -.004), (shrink(.004), -.014), (shrink(.014), -.026), (shrink(.032), -.034), (shrink(.055), -.0375)]
    v = np.concatenate([at(q, z) for q, z in rows]); f = [(i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n)[::-1] for i in range(len(rows) - 1) for j in range(n)] + [tuple(range((len(rows) - 1) * n, len(rows) * n))[::-1]]
    kit_back = kit.sharp(kit.mesh('mirror_inside_back', v.tolist(), [t[::-1] for t in f[:-1]] + [f[-1]], 'in_light', smooth=True), 60)
    # the glass is slightly round, so that it shows the whole saloon
    rings = [0, .35, .7, 1]; g = np.concatenate([[(0, 0)], *(shrink(.0100) * r for r in rings[1:])]); bow = .0066 + .004 * np.clip(1 - (g / reach) ** 2, 0, 1).prod(1)
    f = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)] + [(1 + n * j + i, 1 + n * (j + 1) + i, 1 + n * (j + 1) + (i + 1) % n, 1 + n * j + (i + 1) % n) for j in range(2) for i in range(n)]
    kit.mesh('mirror_inside', at(g, bow).tolist(), f, 'in_mirror', smooth=True)
    ball = MIRROR - axis * .040 + (0, 0, .0); inward = unit(np.array((-.1, 1, -.1))); way = [ball, ball - axis * .030, MIRROR_ROOT + inward * .060, MIRROR_ROOT + inward * .010]; k = np.linspace(0, 3, 13); p = np.stack([np.interp(k, range(4), c) for c in np.array(way).T], 1)
    for _ in range(3): p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    foot = rounded([(-.022, -.040), (.022, -.040), (.022, .040), (-.022, .040)], .02, 7); a, b = np.array((1., 0, 0)), np.array((0, 0, 1.)); m = len(foot)
    plate = np.concatenate([MIRROR_ROOT + inward * z + a * foot[:, :1] * r + b * foot[:, 1:] * r for r, z in ((1, -.02), (1, .006), (.86, .012))]); q = [(i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j) for i in range(2) for j in range(m)] + [tuple(range(2 * m, 3 * m))]
    light = [tube('mirror_arm', p, .0085, 'in_light', 10), kit.turned('mirror_joint', ball, [(.012, -.018), (.016, -.012), (.018, 0), (.016, .008), (0, .010)], 'in_light', axis=axis, segments=20, angle=60), kit.sharp(kit.mesh('mirror_foot', plate.tolist(), [t[::-1] for t in q], 'in_light', smooth=True), 45)]
    kit.join('mirror_inside_arm', light)


ROLL_T, HAND = 3.095, .085                            # height of the rollers on the windscreen, and how far the cloth hangs down


def blinds():
    black, metal = [], []
    for sign in (1, -1):
        near, far = (shell.point(sign * a, ROLL_T, lift)[0] for a, lift in ((.055, -.115), (1.010, -.075))); line = far - near; along = unit(line); long = np.linalg.norm(line)
        black.append(kit.turned('blind_roll', near, [(0, 0), (.024, 0), (.024, long), (0, long)], 'in_black', axis=along, segments=24))
        out = unit(np.cross(along, (0, 0, 1))); out *= np.sign(out[0]); lean = shell.point(sign * .5, ROLL_T - .2, -.06)[0] - shell.point(sign * .5, ROLL_T, -.06)[0]; lean = unit(lean); hang = lambda k, d, z=0.0: near + line * k + out * (.022 + z) + lean * d
        for metalside in (.0, .0012):                 # cloth, both faces
            q = [hang(k, d, metalside) for d in (-.004, HAND) for k in np.linspace(.03, .97, 7)]; f = [(i, i + 1, i + 8, i + 7) for i in range(6)]
            black.append(kit.mesh('blind_cloth', np.array(q).tolist(), f if (metalside == 0) == (sign > 0) else [t[::-1] for t in f], 'in_black'))
        a, b = hang(.03, HAND), hang(.97, HAND); black.append(tube('blind_bar', [a, a + (b - a) * .5, b], .0085, 'in_black', 14))
        c, e = hang(.5, HAND + .004), along; way = [c - e * .036, c - e * .030 + lean * .020, c - e * .020 + lean * .026, c + e * .020 + lean * .026, c + e * .030 + lean * .020, c + e * .036]; black.append(tube('blind_grip', way, .0042, 'in_black', 8))
        rods = [(sign * .020, None), (sign * 1.120, b)]
        for place, end in rods:                       # the cloth slides along these rods
            t = np.linspace(3.10, 2.04 if end is None else 1.80, 8); p = shell.point(np.full(8, place), t, -.045); metal.append(tube('blind_rod', p, .0032, 'in_chrome', 6))
            black += [kit.turned('rod_end', p[i], [(.0075, -.010), (.0085, -.006), (.0085, .006), (.0075, .010), (0, .010)], 'in_black', axis=p[-1] - p[0], segments=10, angle=40) for i in (-1,)]
        slide = shell.point(sign * 1.120, b[2], -.045)[0]; metal.append(tube('blind_guide', [b, (b + slide) / 2, slide], .0036, 'in_chrome', 6)); slide = shell.point(sign * .020, a[2], -.045)[0]; metal.append(tube('blind_guide', [a, (a + slide) / 2, slide], .0036, 'in_chrome', 6))
    return black, metal


def build():
    black, metal = blinds(); mirror()
    for sign in (1, -1):
        black += fan(sign)
    kit.join('cab_small_black', black); kit.join('blind_rods', metal)
