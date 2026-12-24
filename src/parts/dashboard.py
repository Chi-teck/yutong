"""The dashboard with its gauges, screen, switches, middle console and side console. Its body runs through the sections of STATIONS, from the front door to the driver's window; panels, frames and
switches stand on flat pieces (Plane). All places come from interior photos with fitted cameras."""
import numpy as np

import kit
import shell
import sizes as s
from lines import corner, even, join, rounded, spaced
from skin import banded, fill, offset, ramp


class Plane:
    """A flat piece: u to the right and v upwards for someone who looks at it, h towards them. middle, normal and right are bus axes; turn (degrees) turns u and v to the left."""
    def __init__(self, middle, normal, right, turn=0):
        self.m = np.array(middle, float); self.n = np.array(normal, float) / np.linalg.norm(normal); r = np.array(right, float); r -= self.n * (r @ self.n); r /= np.linalg.norm(r)
        a = np.radians(turn); w = np.cross(self.n, r); self.u, self.v = r * np.cos(a) + w * np.sin(a), w * np.cos(a) - r * np.sin(a)

    def at(self, q, h=0.0):
        q = np.atleast_2d(np.asarray(q, float)); return self.m + q[:, :1] * self.u + q[:, 1:2] * self.v + np.reshape(h, (-1, 1)) * self.n

    def part(self, u, v, turn=0, h=0.0):
        """A plane of its own at a place of this one."""
        a = np.radians(turn); return Plane(self.at((u, v), h)[0], self.n, self.u * np.cos(a) + self.v * np.sin(a))


SCREEN = Plane((5.618, .105, 1.561), (-.825, .056, .563), (0, -1, 0))        # the panel with the large screen
SWITCH = Plane((5.417, 1.053, 1.667), (-.041, -.932, .359), (1, 0, 0))       # the panel with the switches at the driver's window
SHELF = Plane((5.42, .02, 1.367), (-.59, .13, .80), (0, -1, 0))              # the console below the screen, with the gear lever
GAUGE = Plane(s.GAUGES, (-np.cos(np.radians(16)), 0, np.sin(np.radians(16))), (0, -1, 0))

SCREEN_FRAME = rounded([(-.352, -.037), (-.196, .186), (.452, .083), (.392, .012), (.236, -.150), (.095, -.168)], [.030, .055, .008, .045, .085, .10])[::-1]
SWITCH_FRAME = rounded([(.330, -.010), (.250, .066), (.120, .084), (-.168, .080), (-.092, -.098), (-.030, -.150), (.080, -.176), (.250, -.208), (.352, -.226)], [.05, .05, .10, .025, .05, .05, .10, .08, .03])
turned_left = lambda o: o if sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(o, np.roll(o, -1, 0))) > 0 else o[::-1]
SCREEN_FRAME, SWITCH_FRAME = (even(turned_left(o), .013) for o in (SCREEN_FRAME, SWITCH_FRAME))

# From the front door (right) to the driver's window: D: between the windscreen and the edge of the upper side, R: that edge, F: upper and lower edge of the black front, K: three points of the
# grey part below it. The upper side starts at the windscreen, or at the wall where the first number of W is None.
on = lambda plane, u, v, h=-.004: tuple(plane.at((u, v), h)[0])
STATIONS = [       # W                      D                     R                     F upper                    F lower                     K1                     K2                    K3
    ((-1.165, 1.600), (5.80, -1.165, 1.655), (5.730, -1.165, 1.652), (5.735, -1.165, 1.640), (5.735, -1.165, 1.632), (5.735, -1.165, 1.45), (5.720, -1.165, 1.24), (5.83, -1.165, 1.14)),
    ((-.850, 1.600), (5.87, -.850, 1.660), (5.715, -.850, 1.660), (5.722, -.850, 1.646), (5.722, -.850, 1.636), (5.718, -.850, 1.45), (5.700, -.850, 1.23), (5.83, -.850, 1.10)),
    ((-.620, 1.600), (5.88, -.620, 1.662), (5.705, -.620, 1.664), (5.712, -.620, 1.648), (5.712, -.620, 1.636), (5.695, -.620, 1.46), (5.670, -.610, 1.24), (5.80, -.620, 1.06)),
    ((-.440, 1.600), (5.88, -.440, 1.662), (5.695, -.440, 1.664), (5.700, -.440, 1.646), (5.690, -.440, 1.610), (5.650, -.440, 1.50), (5.600, -.410, 1.26), (5.68, -.420, 1.03)),
    ((-.300, 1.600), (5.88, -.300, 1.664), (5.692, -.310, 1.668), on(SCREEN, .420, .080), on(SCREEN, .400, .030), on(SHELF, .262, .107), (5.475, -.262, 1.25), (5.50, -.250, 1.03)),
    ((-.130, 1.600), (5.89, -.130, 1.672), (5.700, -.150, 1.683), on(SCREEN, .260, .112), on(SCREEN, .225, -.145), on(SHELF, .165, -.030), (5.335, -.140, 1.20), (5.345, -.120, 1.03)),
    ((.060, 1.600), (5.89, .060, 1.680), (5.712, .060, 1.700), on(SCREEN, .050, .146), on(SCREEN, .040, -.158), on(SHELF, .010, -.112), (5.310, .010, 1.20), (5.310, .020, 1.03)),
    ((.210, 1.600), (5.89, .210, 1.692), (5.722, .215, 1.718), on(SCREEN, -.110, .172), on(SCREEN, -.180, -.092), on(SHELF, -.180, -.075), (5.345, .160, 1.20), (5.350, .160, 1.03)),
    ((.330, 1.600), (5.88, .330, 1.728), (5.720, .330, 1.750), on(SCREEN, -.215, .165), on(SCREEN, -.330, -.048), on(SHELF, -.330, .045), (5.440, .290, 1.20), (5.460, .270, 1.03)),
    ((.440, 1.600), (5.86, .440, 1.772), (5.710, .435, 1.788), (5.752, .440, 1.757), (5.690, .455, 1.545), on(SHELF, -.400, .165), (5.590, .390, 1.24), (5.640, .380, 1.05)),
    ((.540, 1.600), (5.83, .540, 1.800), (5.700, .535, 1.814), (5.772, .540, 1.782), (5.700, .545, 1.545), (5.680, .530, 1.480), (5.740, .520, 1.28), (5.820, .520, 1.10)),
    ((.660, 1.600), (5.82, .660, 1.807), (5.696, .660, 1.820), (5.775, .660, 1.788), (5.702, .660, 1.545), (5.690, .660, 1.475), (5.780, .660, 1.30), (5.860, .660, 1.10)),
    ((.780, 1.600), (5.83, .780, 1.800), (5.698, .785, 1.814), (5.772, .780, 1.782), (5.700, .775, 1.545), (5.690, .780, 1.475), (5.770, .780, 1.28), (5.840, .780, 1.10)),
    ((.900, 1.600), (5.83, .900, 1.770), (5.700, .900, 1.792), (5.755, .895, 1.763), (5.690, .880, 1.535), (5.660, .860, 1.460), (5.700, .880, 1.24), (5.760, .880, 1.05)),
    ((1.020, 1.610), (5.80, 1.030, 1.735), (5.680, 1.030, 1.776), (5.715, 1.020, 1.756), (5.660, .960, 1.500), (5.620, .945, 1.440), (5.620, .950, 1.22), (5.660, .950, 1.04)),
    ((None, 5.700), (5.66, 1.150, 1.782), (5.600, 1.105, 1.776), on(SWITCH, .200, .072), on(SWITCH, .190, -.200), (5.560, .965, 1.445), (5.545, .960, 1.22), (5.550, .960, 1.03)),
    ((None, 5.480), (5.48, 1.165, 1.780), (5.465, 1.112, 1.772), on(SWITCH, .060, .083), on(SWITCH, .060, -.176), (5.460, .975, 1.450), (5.450, .965, 1.22), (5.450, .965, 1.03)),
    ((None, 5.320), (5.32, 1.165, 1.776), (5.320, 1.112, 1.768), on(SWITCH, -.090, .080), on(SWITCH, -.050, -.142), (5.350, .980, 1.455), (5.340, .965, 1.22), (5.340, .965, 1.03)),
    ((None, 5.225), (5.225, 1.170, 1.765), (5.232, 1.115, 1.757), on(SWITCH, -.170, .078), on(SWITCH, -.100, -.085), (5.290, .985, 1.460), (5.290, .965, 1.22), (5.290, .965, 1.03))]
STEPS = 5                                            # pieces between two stations


def edge_of_deck(w):
    a, b = w
    return shell.point(*shell.on_front(abs(a), b)[0], -.050)[0] * (1, np.sign(a) or 1, 1) if a is not None else np.array((b, 1.200, 1.772))


def smooth(p, steps=STEPS):
    """A smooth line through the rows of p (stations, ..., 3)."""
    p = np.asarray(p, float); n = len(p); d = np.linalg.norm((p[1:] - p[:-1]).reshape(n - 1, -1), axis=1) ** .5 + 1e-6; x = np.concatenate([[0], np.cumsum(d)]); slope = np.gradient(p, x, axis=0); out = []
    for i in range(n - 1):
        for k in np.arange(steps) / steps:
            h = x[i + 1] - x[i]; out.append((2 * k ** 3 - 3 * k ** 2 + 1) * p[i] + (k ** 3 - 2 * k ** 2 + k) * h * slope[i] + (3 * k ** 2 - 2 * k ** 3) * p[i + 1] + (k ** 3 - k ** 2) * h * slope[i + 1])
    return np.array([*out, p[-1]])


TOP_OF_SHELF = {4: (.262, .125), 5: (.165, .105), 6: (.010, .108), 7: (-.150, .150), 8: (-.315, .185), 9: (-.400, .195)}      # (u, v) on the console, where the front of the screen panel ends
SECTIONS = smooth([[edge_of_deck(w), *rest, SHELF.at(TOP_OF_SHELF[i])[0] if i in TOP_OF_SHELF else np.array(rest[3]) * .7 + np.array(rest[4]) * .3] for i, (w, *rest) in enumerate(STATIONS)])        # (along the dashboard, 9 points, 3)

for i in range(13 * STEPS, 15 * STEPS + 1):          # round the corner the edge stays low, behind the black border of the windscreen, then climbs up the wall
    k = (i / STEPS - 13) / 2; e = shell.on_front(.900, 1.600)[0]; SECTIONS[i, 0] = shell.point(e + (7.1 - 5.700 - e) * k, 1.600 + .172 * ramp(.62, 1, k), -.050 - .020 * k)[0]


def curve(a, b, c, k):
    """From a to c, pulled towards b."""
    k = np.reshape(k, (-1, 1, 1)); return ((1 - k) ** 2 * a + 2 * k * (1 - k) * b + k ** 2 * c).transpose(1, 0, 2)


def deck(k):
    """The upper side: points for each k from 0 (windscreen) to 1 (its edge)."""
    w, d, r = SECTIONS[:, 0], SECTIONS[:, 1], SECTIONS[:, 2]; return curve(w, 2 * d - (w + r) / 2, r, k)


def sheet(name, rows, material, angle=40, flip=False):
    """A surface through a grid of points (n, m, 3)."""
    n, m, _ = rows.shape; f = [(i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j)[::-1 if flip else 1] for i in range(n - 1) for j in range(m - 1)]
    return kit.sharp(kit.mesh(name, rows.reshape(-1, 3).tolist(), f, material, smooth=True), angle)


def slab(name, plane, outline, low, high, material, edge=.003, step=.05, holes=()):
    """A plate with a rounded edge: stands from low up to high over the plane."""
    o = turned_left(np.asarray(outline, float)); rows = [0, edge * .3, edge]; v, f = banded(o, rows, step=step) if not len(holes) else banded(o, rows, [(turned_left(np.asarray(h, float)), rows) for h in holes], step=step)
    n = len(o); h = np.full(len(v), high); h[:n], h[n:2 * n] = high - edge, high - edge * .3; first = 3 * n
    for q in holes:
        k = len(q); h[first:first + k], h[first + k:first + 2 * k] = high - edge, high - edge * .3; first += 3 * k
    p = plane.at(v, h); m = len(p); wall = plane.at(o, low); i = np.arange(n); j = (i + 1) % n; faces = [*map(tuple, f.tolist()), *map(tuple, np.stack([m + i, m + j, j, i], 1).tolist())]
    return kit.sharp(kit.mesh(name, np.concatenate([p, wall]).tolist(), faces, material, smooth=True), 50)


def back(name, plane, outline, low, material):
    """Closes a slab from behind, where that side can be seen."""
    v, f = fill(turned_left(np.asarray(outline, float)), (), .15); return kit.mesh(name, plane.at(v, low).tolist(), f[:, ::-1].tolist(), material)


def rim(name, plane, outline, half, low, high, material):
    """A rounded frame along a closed outline."""
    o = turned_left(np.asarray(outline, float)); c = np.concatenate([o, o[:1]]); shape = [(-1, 0), (-.90, .65), (-.45, 1), (.45, 1), (.90, .65), (1, 0)]
    p = np.stack([plane.at(offset(c, -d * half)[:-1] if d else o, low + (high - low) * z) for d, z in shape]); m, n = len(shape), len(o)
    f = [(i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n) for i in range(m - 1) for j in range(n)]
    o = kit.mesh(name, p.reshape(-1, 3).tolist(), f, material, smooth=True); return kit.sharp(o, 60)


def box(a, b, radius=.004, middle=(0, 0), n=5):
    return rounded([(middle[0] + x * a, middle[1] + y * b) for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))], radius, n)


circle = lambda r, middle=(0, 0), n=32: np.stack([middle[0] + r * np.cos(np.arange(n) * 2 * np.pi / n), middle[1] + r * np.sin(np.arange(n) * 2 * np.pi / n)], 1)


def picture(name, plane, a, b, what, material='in_picture', middle=(0, 0), h=.001):
    q = np.array([(-a, b), (a, b), (a, -b), (-a, -b)]) + middle; return kit.picture(name, plane.at(q, h), what, material, (3, 3) if a > .03 else (1, 1))


def knob(name, plane, middle, profile, material, n=28):
    """A round part on a plane: profile as in kit.turned, x counts from the plane."""
    return kit.turned(name, plane.at(middle)[0], profile, material, 1, n, axis=plane.n)


def switch(plane, u, v, what, a=.0108, b=.0235, turn=0):
    """A rocker switch: a curved face with its symbol from cab.png and four sides."""
    p = plane.part(u, v, turn); g = np.linspace(-1, 1, 6); wide = np.array([-1, -.86, .86, 1]); q = np.array([(x * a, y * b) for y in g for x in wide]); tall = np.interp(g, [-1, -.7, .1, .6, 1], [.0085, .0125, .0095, .0100, .0075])
    h = np.array([t - (.0016 if abs(x) == 1 else 0) for t in tall for x in wide]); f = [(j * 4 + i, j * 4 + i + 1, (j + 1) * 4 + i + 1, (j + 1) * 4 + i) for j in range(5) for i in range(3)]
    loop = [0, 1, 2, 3, 7, 11, 15, 19, 23, 22, 21, 20, 16, 12, 8, 4]; first = len(q); f += [(first + i, first + (i + 1) % 16, loop[(i + 1) % 16], loop[i]) for i in range(16)]
    o = kit.mesh('switch', np.concatenate([p.at(q, h), p.at(q[loop], 0)]).tolist(), f, 'in_picture', smooth=True); x0, y0, x1, y1 = kit.cabart.PLACES['switch_' + what]
    uv = np.concatenate([q, q[loop]]) / (2 * a, 2 * b) + .5; kit.uvs(o, np.stack([x0 + 1 + uv[:, 0] * (x1 - x0 - 2), kit.cabart.SIZE - (y1 - 1 - uv[:, 1] * (y1 - y0 - 2))], 1) / kit.cabart.SIZE)
    return kit.sharp(o, 45)


def build():
    body()
    gauges()
    screen_panel()
    switch_panel()
    console()
    side_console()
    glovebox()


def body():
    k = np.linspace(0, 1, 9); top = deck(k); S = SECTIONS; lip = curve(S[:, 2], S[:, 2] + (S[:, 2] - deck([.9])[:, 0]) * .12 - (0, 0, .004), S[:, 2] * .72 + S[:, 3] * .28 - (0, 0, .008), np.linspace(0, 1, 4))
    sheet('dash_top', top, 'in_top', flip=True)
    kit.turned('dash_dome', (5.83, .640, 1.798), [(.034, 0), (.034, .012), (.030, .016), (.030, .026), (.024, .042), (.012, .051), (0, .053)], 'in_gloss', 1, 20, axis=(0, 0, 1))      # light sensor
    q = deck([.30, .50])[14 * STEPS - 2:14 * STEPS + 3]; e, g = q[-1, 0] - q[0, 0], q[2, 1] - q[2, 0]; n = np.cross(e, g); P = Plane(q[2].mean(0), n * np.sign(n[2]), e); slab('dash_cap', P, rounded([(-.036, -.017), (.036, -.017), (.036, .017), (-.036, .017)], .0165, 6), -.004, .004, 'in_black', .002)
    sheet('dash_lip', np.concatenate([lip, S[:, 3:4]], 1), 'in_top', flip=True)
    # the dark gap between the dashboard and the windscreen, with the outlets for the air
    out = S[:, 0].copy(); glass = np.array([shell.point(np.sign(y) * shell.on_front(abs(y), 1.585)[0, 0], 1.585, -.012)[0] if x > 5.70 and abs(y) < 1.19 else (x, 1.24, 1.74) for x, y, z in out])
    sheet('dash_gap', np.stack([glass, out * .5 + glass * .5 - (0, 0, .012), out], 1), 'in_deep', flip=True)
    n = lambda a, b, m: a[:, None] + (b - a)[:, None] * np.linspace(0, 1, m)[None, :, None]
    sheet('dash_front', n(S[:, 3], S[:, 4], 7), 'in_black', flip=True)
    low = np.concatenate([n(S[:, 4], S[:, 8], 3), n(S[:, 8], S[:, 5], 4)[:, 1:], curve(S[:, 5], S[:, 5] * .3 + S[:, 6] * .7, S[:, 6], np.linspace(0, 1, 4))[:, 1:], n(S[:, 6], S[:, 7], 4)[:, 1:]], 1)
    sheet('dash_low', low, 'in_grey', 35, flip=True)
    # lid of the box in the upper side with its silver handle, and the line around it
    run = np.arange(len(S)); at = lambda y, k: (lambda q: np.stack([np.interp(y, S[:, 1, 1], q[:, j]) for j in range(3)], 1))(deck([k])[:, 0]) if np.isscalar(k) else np.concatenate([at(np.array([a]), b) for a, b in zip(y, k)])
    o = even(rounded([(-.42, .60), (-.30, .90), (.18, .86), (.27, .62), (.16, .34), (-.36, .36)], [.05, .05, .05, .05, .05, .05]), .012); c = np.concatenate([o, o[:1]]); a, b = (offset(c, d)[:-1] for d in (.0016, -.0016)); up = (0, 0, .0016)
    i = np.arange(len(o)); j = (i + 1) % len(o); kit.mesh('dash_lid', np.concatenate([at(*a.T) + up, at(*b.T) + up]).tolist(), np.stack([i, i + len(o), j + len(o), j], 1).tolist(), 'in_deep')
    q = at(np.array([-.075]), .70)[0]; e = at(np.array([-.075, -.075]), np.array([.62, .78])); side = at(np.array([-.12]), .70)[0] - at(np.array([-.03]), .70)[0]; grip = Plane(q, np.cross(side, e[0] - e[1]), side)
    slab('dash_handle', grip, box(.043, .013, .010), -.004, .0035, 'in_silver', .002); slab('dash_handle_hole', grip, box(.024, .006, .005, (.004, -.002)), .002, .0042, 'in_deep', .0005)


def gauges():
    P = GAUGE
    slab('cluster', P, rounded([(-.194, .020), (-.150, .088), (.150, .088), (.194, .020), (.168, -.066), (.050, -.090), (-.050, -.090), (-.168, -.066)], .025), -.030, .004, 'in_gloss', .004)
    made = []
    for side, what in ((-1, 'gauge_l'), (1, 'gauge_r')):
        c = (side * .1085, 0); made.append(knob('ring', P, c, [(.0700, -.004), (.0700, .010), (.0682, .0165), (.0650, .0185), (.0622, .0165), (.0608, .0098)], 'in_silver', 44)); picture('gauge', P, .0610, .0610, what, 'in_lit', c, .0100)      # the front of the dashboard stands up to 9 mm over the plane there
        bar = [(side * .120, .0672), (side * .070, .0700), (side * .048, .0735), (0, .0735)]; low = [(side * .114, -.0680), (side * .058, -.0725), (side * .042, -.0790), (0, -.0790)]
        for line in (bar, low):
            c = np.array(line, float); made.append(slab('bar', P, np.concatenate([c + (0, .0032), (c - (0, .0032))[::-1]]), .002, .0130, 'in_silver', .002))
    kit.join('cluster_rings', made)
    picture('gauge_lcd', P, .0290, .0470, 'lcd', 'in_lit', (0, .004), .0062); picture('gauge_warnings', P, .062, .0085, 'warning_strip', 'in_lit', (0, .0845), .0060); picture('gauge_keys', P, .044, .0052, 'cluster_keys', 'in_picture', (0, -.0862), .0058)
    for y, x, z in ((.248, -.014, .026), (-.244, -.026, .016)):                          # round outlets on both sides
        A = Plane(np.array(s.GAUGES) + (x - .012, y, z), P.n + (0, -y * .8, 0), (0, -1, 0)); vent(A, .0320)


def vent(P, r, material='in_silver', n=36, blade='in_black'):
    knob('vent_ring', P, (0, 0), [(r, -.004), (r, .004), (r * .97, .0062), (r * .90, .0062), (r * .86, 0)], material, n)
    knob('vent_hole', P, (0, 0), [(r * .88, .0005), (0, 0)], 'in_deep', n // 2)
    for v in (-.42, 0, .42):                         # blades that look up a little
        w = (r * .84) * (1 - v * v) ** .5; q = np.array([(-w, v * r - r * .10), (w, v * r - r * .10), (w, v * r + r * .10), (-w, v * r + r * .10)]); kit.mesh('vent_blade', P.at(q, [.0042, .0042, .0012, .0012]).tolist(), [(0, 1, 2, 3)], blade)


def screen_panel():
    P = SCREEN; slab('screen_panel', P, offset(np.concatenate([SCREEN_FRAME, SCREEN_FRAME[:1]]), .004)[:-1], -.012, .003, 'in_black', .002); rim('screen_frame', P, SCREEN_FRAME, .0068, -.006, .0085, 'in_silver')
    D = P.part(.034, .004, -10.5)                                                       # the unit with the screen
    slab('screen_unit', D, box(.1365, .0985, .006), 0, .0085, 'in_gloss', .002); picture('screen', D, .1080, .0830, 'screen', 'in_lit', (.021, .002), .0092); picture('screen_keys', D, .0085, .0420, 'keys', 'in_picture', (-.1125, .002), .0092)
    for v in (.068, -.066):
        knob('screen_knob', D, (-.1125, v), [(.0125, .006), (.0125, .0165), (.0118, .0205), (.0100, .0215), (0, .0215)], 'in_black', 28); knob('screen_knob_ring', D, (-.1125, v), [(.0136, .006), (.0136, .0105), (.0126, .0115), (.0124, .0110)], 'in_chrome', 28)
    slab('screen_slot', P.part(.244, -.010, -12), box(.030, .056, .005), 0, .0045, 'in_gloss', .001); slab('screen_slot_hole', P.part(.244, -.010, -12), box(.022, .047, .003), 0, .0052, 'in_deep', .0005)
    lock = P.part(.196, -.105); knob('screen_plug', lock, (0, 0), [(.0150, 0), (.0150, .007), (.0130, .009), (.0118, .009), (.0112, .006), (0, .006)], 'in_black', 28); knob('screen_plug_ring', lock, (0, 0), [(.0085, .0060), (.0085, .0095), (.0070, .0095), (.0068, .0060)], 'in_silver', 24)
    plate = lambda q, a, b: slab('switch_plate', q, box(a, b, .003), 0, .0045, 'in_gloss', .001); made = []
    for (u, v), names in (((-.158, .110), ('outfire', 'brake')), ((-.184, .038), ('lamp', 'key', 'lampnight')), ((-.230, -.030), ('light', 'lightdown', None, 'door1', 'open'))):
        q = P.part(u, v, -13); plate(q, .0125 * len(names) + .003, .0285)
        made += [switch(q, (i - (len(names) - 1) / 2) * .0245, 0, w) for i, w in enumerate(names) if w]
    kit.join('screen_switches', made); q = P.part(-.262, .040, -13); slab('sos', q, rounded([(-.022, .014), (-.022, -.006), (-.010, -.016), (.010, -.016), (.022, -.006), (.022, .014)], .004, 4), 0, .013, 'in_black', .002)
    slab('sos_key', q, box(.0085, .0085, .002, (0, .001)), .010, .0145, 'in_gloss', .001)


def switch_panel():
    P = SWITCH; c = np.concatenate([SWITCH_FRAME, SWITCH_FRAME[:1]]); slab('switch_case', P, offset(c, -.020)[:-1], -.085, -.002, 'in_top', .010); slab('switch_panel', P, offset(np.concatenate([SWITCH_FRAME, SWITCH_FRAME[:1]]), .004)[:-1], -.012, .003, 'in_black', .002); rim('switch_frame', P, SWITCH_FRAME, .0068, -.006, .0085, 'in_silver'); made = []
    rows = [((.206, .025), ('abs', 'heatwin', 'fan', None, 'bell', None, None)), ((.113, .050), ('engine', 'horn', None, 'battery', None, None, 'mirror')), ((.043, .058), ('hazard', 'washer', 'busopen', 'cruise', 'cruise+', 'TV', 'TV')), ((-.029, .048), ('fuel', 'cruise', 'cruise+', 'coil', 'bus', 'busopen'))]
    W = .0335
    for (u, v), names in rows:                                                          # the rows run downwards
        d = np.array((.030, -.150)); d /= np.linalg.norm(d); q = P.part(u, v, np.degrees(np.arctan2(d[1], d[0]))); n = len(names); c = (n - 1) / 2 * W
        slab('switch_plate', P.part(*(np.array((u, v)) + d * c), np.degrees(np.arctan2(d[1], d[0]))), box(W / 2 * n + .003, .0300, .003), 0, .0045, 'in_gloss', .001); made += [switch(q, i * W, 0, w, .0148, .0255) for i, w in enumerate(names) if w]
    kit.join('panel_switches', made); q = P.part(-.098, .022); slab('mirror_plate', q, box(.021, .021, .006), 0, .0055, 'in_gloss', .001); knob('mirror_knob', q, (0, 0), [(.0140, .004), (.0135, .014), (.0105, .019), (.0095, .026), (.0080, .028), (0, .0285)], 'in_black', 28)


def console():
    """The gear lever with its boot, the compartment, the climate unit, the cup holder, and the recorder below."""
    P = SHELF; T = P.part(0, 0, -14); there = lambda u, v: (u * np.cos(np.radians(14)) - v * np.sin(np.radians(14)), u * np.sin(np.radians(14)) + v * np.cos(np.radians(14)))
    boot = even(turned_left(rounded([(-.340, .166), (-.140, .130), (-.176, -.028), (-.262, -.030), (-.326, .035)], [.02, .012, .015, .045, .045])), .016); lift = .006
    rim('boot_frame', P, boot, .0058, lift - .010, lift + .006, 'in_silver'); slab('boot_floor', P, offset(np.concatenate([boot, boot[:1]]), .004)[:-1], -.004, lift, 'in_deep', .001)
    # leather boot: rings from the frame to the lever, with folds
    c = np.array((-.236, .064)); foot = P.at(c, lift)[0]; top = foot + np.array((-.055, .000, .118)); n = len(boot); a = np.arange(n) * 2 * np.pi / n; rings = []
    for k in np.linspace(0, 1, 12):
        r = (1 - k) ** 1.35; fold = 1 + .09 * np.sin(5 * a + 6 * k) * np.sin(np.pi * k) + .07 * np.sin(np.pi * k * 3) * np.sin(np.pi * k); base = P.at(c + (boot - c) * .95, lift)
        small = foot + .013 * (np.cos(a)[:, None] * P.u + np.sin(a)[:, None] * P.v); start = np.arctan2(*(boot[0] - c)[::-1]); small = foot + .013 * (np.cos(a + start)[:, None] * P.u + np.sin(a + start)[:, None] * P.v)
        rings.append((foot + (base - foot) * (r * fold)[:, None]) + (small - foot) * (1 - r) + (top - foot) * k ** .92 + (0, 0, .012 * np.sin(np.pi * k)))
    o = np.array(rings); m = len(o); kit.mesh('gear_boot', o.reshape(-1, 3).tolist(), [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(m - 1) for j in range(n)], 'in_leather', smooth=True)
    axis = (top - foot) / np.linalg.norm(top - foot); kit.turned('gear_lever', top, [(.0105, -.010), (.0105, .038), (.0135, .042), (.0135, .050), (.0100, .053)], 'in_chrome', 1, 24, axis=axis)
    grip = top + axis * .050; kit.turned('gear_knob', grip, [(.0120, 0), (.0135, .015), (.0190, .034), (.0245, .055), (.0262, .070), (.0245, .083), (.0195, .0905), (.0175, .0910)], 'in_leather', 1, 32, axis=axis)
    H = Plane(grip + axis * .0905, axis, (0, -1, 0)); knob('gear_ring', H, (0, 0), [(.0215, -.003), (.0205, .0015), (.0180, .0025), (.0172, .0010)], 'in_chrome', 32); picture('gear_plan', H, .0130, .0130, 'knob', h=.0012); knob('gear_cap', H, (0, 0), [(.0178, 0), (0, .0006)], 'in_gloss', 32)
    # openings and units
    C = P.part(-.027, .043, -14); rim('box_frame', C, box(.096, .031, .004), .0035, -.002, .0045, 'in_silver'); slab('box_hole', C, box(.094, .029, .003), -.002, .0012, 'in_deep', .0005)
    U = P.part(-.054, -.036, -14); slab('climate_unit', U, box(.1000, .0330, .004), -.004, .0050, 'in_gloss', .001); picture('climate', U, .0980, .0310, 'climate', h=.0056)
    for u in (-.0670, .0680):
        knob('climate_knob', U, (u, 0), [(.0150, .004), (.0150, .016), (.0140, .0185), (0, .0185)], 'in_black', 28); knob('climate_ring', U, (u, 0), [(.0165, .004), (.0165, .009), (.0152, .0105), (.0148, .009)], 'in_chrome', 28)
    cup(P.part(.128, .040), .033)
    F = Plane((5.312, .000, 1.150), (-1, .04, .06), (0, -1, 0)); slab('recorder', F, box(.092, .027, .003), -.03, .010, 'in_gloss', .001); picture('recorder_front', F, .0900, .0255, 'recorder', h=.0106); slab('console_slot', F.part(.005, .062), box(.095, .016, .004), -.03, .008, 'in_deep', .001)


def cup(P, r):
    knob('cup_ring', P, (0, 0), [(r * 1.18, -.006), (r * 1.18, .003), (r * 1.12, .0052), (r * 1.02, .0045), (r, .002), (r * .97, -.050)], 'in_black', 36); knob('cup_floor', P, (0, 0), [(r * 1.02, .0018), (0, .0018)], 'in_deep', 24)


def side_console():
    """The long tray between the driver's seat and the wall: two cup holders, a slot, the parking brake."""
    x = np.array([4.42, 4.46, 4.60, 4.80, 5.00, 5.20, 5.36, 5.50]); z = np.array([1.445, 1.452, 1.455, 1.458, 1.462, 1.470, 1.480, 1.490]); rows = []
    for a, b in zip(x, z):
        edge = np.interp(a, [4.42, 4.9, 5.2, 5.5], [.995, .990, .985, .975]); rows.append([(a, 1.215, b + .035), (a, 1.190, b + .010), (a, 1.170, b + .001), (a, 1.10, b), (a, edge + .030, b - .002), (a, edge + .008, b - .010), (a, edge, b - .032), (a, edge - .004, 1.30), (a, edge + .010, 1.02)])
    sheet('side_console', np.array(rows), 'in_light', 30); top = lambda a, y: Plane((a, y, np.interp(a, x, z)), (-.02, 0, 1), (0, -1, 0))
    for a in (4.62, 4.735):
        cup(top(a, 1.095), .036)
    q = top(4.985, 1.125); rim('tray_frame', q, box(.028, .100, .004), .0035, -.002, .0055, 'in_silver'); slab('tray_hole', q, box(.026, .098, .003), -.002, .0034, 'in_deep', .0005)
    q = top(5.14, 1.055); slab('brake_plate', q, box(.034, .060, .006), 0, .005, 'in_gloss', .001); slab('brake_lever', Plane(q.at((0, .012), .004)[0], (-.5, 0, 1), (0, -1, 0)), box(.011, .034, .008), 0, .020, 'in_black', .006); kit.turned('brake_knob', q.at((0, -.026), .034)[0], [(.0100, -.022), (.0135, -.006), (.0150, .006), (.0120, .016), (0, .019)], 'in_black', 1, 24, axis=(-.7, 0, 1))
    red = Plane((5.505, .955, 1.405), (-.35, -.93, .15), (.93, -.35, 0)); knob('stop_ring', red, (0, 0), [(.0230, -.010), (.0230, .004), (.0200, .007), (.0160, .007)], 'in_yellow', 28); knob('stop_knob', red, (0, 0), [(.0100, 0), (.0110, .012), (.0165, .015), (.0170, .022), (.0130, .026), (0, .027)], 'in_red', 28)
    picture('side_speaker', Plane((5.400, .9560, 1.350), (0, -1, .02), (1, 0, 0)), .045, .045, 'speaker')


def glovebox():
    """What stands on the grey front at the door: the lid with its lock, the silver spear with a round outlet, the long black handle at the door."""
    y = np.linspace(-1.165, -.42, 40); S = SECTIONS; face = lambda y, z: np.array([[np.interp(b, S[:, 5, 1], [np.interp(c, q[[7, 6, 5, 4], 2], q[[7, 6, 5, 4], 0]) for q in S]), b, c] for b, c in zip(np.atleast_1d(y), np.atleast_1d(z))])
    o = even(rounded([(-1.120, 1.540), (-.720, 1.540), (-.600, 1.440), (-.600, 1.285), (-1.120, 1.285)], [.03, .05, .05, .04, .04]), .012); c = np.concatenate([o, o[:1]]); a, b = (offset(c, d)[:-1] for d in (.0018, -.0018)); i = np.arange(len(o)); j = (i + 1) % len(o)
    kit.mesh('box_line', (np.concatenate([face(*a.T), face(*b.T)]) - (.0022, 0, 0)).tolist(), np.stack([i, j, j + len(o), i + len(o)], 1).tolist(), 'in_deep')
    at = lambda y, z: Plane(face(y, z)[0], (-1, 0, .06), (0, -1, 0))
    catch = at(-.870, 1.485); slab('box_catch', catch, box(.026, .015, .003), 0, .004, 'in_silver', .001); slab('box_catch_hole', catch.part(.013, 0), box(.010, .010, .002), 0, .0048, 'in_deep', .0005); knob('box_lock', at(-.690, 1.575), (0, 0), [(.0130, 0), (.0130, .008), (.0100, .012), (0, .012)], 'in_black', 24)
    slab('side_catch', Plane((5.640, -.440, 1.500), (-.90, -.35, .20), (.35, -.9, 0)), box(.011, .030, .004), -.01, .003, 'in_silver', .001)
    spear = at(-.93, 1.612); slab('spear', spear, rounded([(-.230, -.004), (-.230, .004), (.110, .013), (.150, .026), (.206, .026), (.206, -.026), (.150, -.026), (.110, -.013)], [.003, .003, .03, .02, .025, .025, .02, .03], 6), -.006, .007, 'in_silver', .003); vent(spear.part(.178, 0, 0, .008), .019)
    tube = lambda name, p, r, material: pipe(name, p, r, material)
    tube('door_grip', [(5.735, -1.135, 1.600), (5.665, -1.140, 1.605), (5.650, -1.145, 1.560), (5.650, -1.150, 1.330), (5.665, -1.150, 1.285), (5.735, -1.150, 1.290)], .0125, 'in_black')


def pipe(name, places, r, material, radius=.03, sides=12):
    """A round bar through places in space, with round bends."""
    p = [np.asarray(q, float) for q in places]; line = join(p[0], *(corner(p[i - 1], p[i], p[i + 1], min(radius, .45 * np.linalg.norm(p[i] - p[i - 1]), .45 * np.linalg.norm(p[i + 1] - p[i])), 7) for i in range(1, len(p) - 1)), p[-1])
    d = np.gradient(line, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); u = np.cross(d[0], (0, 0, 1) if abs(d[0][2]) < .9 else (1, 0, 0)); a = np.arange(sides) * 2 * np.pi / sides; v = []
    for q, e in zip(line, d):
        u = u - e * (u @ e); u /= np.linalg.norm(u); w = np.cross(e, u); v.append(q + r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w))
    n = len(line); return kit.sharp(kit.mesh(name, np.concatenate(v).tolist(), [(i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j) for i in range(n - 1) for j in range(sides)] + [tuple(range(sides))[::-1], tuple(range((n - 1) * sides, n * sides))], material, smooth=True), 50)
