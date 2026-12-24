"""The two windscreen wipers: a round cap on the shaft, an arm that gets thinner and bends, and a flat blade. Places are (s, t) on the body; read from photos,
as are the shapes."""
import numpy as np

import kit
import shell
from skin import ramp

#        shaft          bend            holder of the blade  blade from      to
WIPERS = {'left': ((.930, 1.475), (.407, 1.764), (.090, 1.774), (.632, 1.771), (-.372, 1.758)), 'right': ((-.930, 1.475), (-.410, 1.672), (-.150, 1.644), (-.690, 1.668), (.262, 1.606))}
#                 along the arm (0 to 1), half its width, its lower and its upper side over the glass
ARM = np.array([(0, .0250, .012, .047), (.115, .0255, .014, .050), (.118, .0235, .014, .047), (.150, .0245, .014, .049), (.30, .0210, .019, .047), (.47, .0135, .027, .044), (.50, .0095, .029, .043), (.60, .0085, .029, .040), (.95, .0080, .026, .036), (1, .0080, .024, .033)])
BLADE = np.array([(0, .0030, .006, .010), (.012, .0055, .006, .013), (.08, .0060, .006, .015), (.082, .0072, .006, .017), (.24, .0076, .006, .019), (.242, .0090, .006, .0205), (.46, .0098, .006, .023), (.54, .0098, .006, .023), (.758, .0090, .006, .0205), (.76, .0076, .006, .019),
                  (.918, .0072, .006, .017), (.92, .0060, .006, .015), (.988, .0055, .006, .013), (1, .0030, .006, .010)])
PROFILE = [(1, 0), (1, .62), (.93, .84), (.70, .97), (.30, 1), (-.30, 1), (-.70, .97), (-.93, .84), (-1, .62), (-1, 0)]
BASE = -.004                                        # the glass lies this far inside the body surface


def sweep(name, path, table, material, step=.02, angle=40):
    """A bar along a line of (s, t) places; table: see ARM. The rows of the table become edges of the mesh."""
    path = np.asarray(path, float); run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))]); at = np.unique(np.concatenate([np.linspace(0, 1, int(run[-1] / step)), table[:, 0], run / run[-1]]).round(6))
    c = np.stack([np.interp(at * run[-1], run, v) for v in path.T], 1); d = np.gradient(c, at, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); half, low, high = (np.interp(at, table[:, 0], table[:, k]) for k in (1, 2, 3))
    a, b = np.array(PROFILE).T; s = c[:, :1] - d[:, 1:] * half[:, None] * a; t = c[:, 1:] + d[:, :1] * half[:, None] * a; lift = BASE + low[:, None] + (high - low)[:, None] * b
    p = shell.point(s.ravel(), t.ravel(), lift.ravel()); m, n = len(a), len(at); f = [(i * m + j, (i + 1) * m + j, (i + 1) * m + (j + 1) % m, i * m + (j + 1) % m)[::-1] for i in range(n - 1) for j in range(m)]
    return kit.sharp(kit.mesh(name, p.tolist(), [*f, tuple(range(m))[::-1], tuple(range((n - 1) * m, n * m))], material, smooth=True), angle)


def soft_bend(a, b, c, radius=.045, n=9):
    a, b, c = map(np.array, (a, b, c)); u, v = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b); k = np.linspace(0, 1, n)[:, None]
    return np.concatenate([[a], b + u * radius * (1 - k) ** 2 + v * radius * k ** 2, [c]])


def tube(name, places, radius, material, sides=7):
    """A thin hose through places in space."""
    p = np.asarray(places, float); d = np.gradient(p, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); u = np.cross(d, (1., 0, 0)); u /= np.linalg.norm(u, axis=1, keepdims=True); w = np.cross(d, u); a = np.arange(sides) * 2 * np.pi / sides
    v = (p[:, None] + radius * (u[:, None] * np.cos(a)[None, :, None] + w[:, None] * np.sin(a)[None, :, None])).reshape(-1, 3); n = len(p)
    return kit.mesh(name, v.tolist(), [(i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j) for i in range(n - 1) for j in range(sides)], material, smooth=True)


def wiper(name, shaft, bend, hold, start, end):
    normal = shell.normal(*shaft)[0]; made = []
    disc = lambda part, profile, material='plastic_black': kit.turned(f'{name}_{part}', shell.point(*shaft, BASE)[0], profile, material, 1, 48, axis=normal)
    made.append(disc('foot', [(.044, -.002), (.044, .004), (.041, .0075), (.030, .0095), (.030, .013), (0, .013)]))
    made.append(disc('head', [(.0245, .010), (.0275, .014), (.0275, .043), (.0262, .0465), (.0225, .0490), (.0160, .0492), (.0155, .0484), (.0148, .0484), (.0142, .0496), (.0100, .0508), (0, .0512)]))
    made.append(sweep(f'{name}_arm', soft_bend(shaft, bend, hold), ARM, 'plastic_black'))
    made.append(sweep(f'{name}_blade', [np.array(start) + (np.array(end) - start) * k for k in np.linspace(0, 1, 26)], BLADE, 'plastic_black', .05))
    along = np.array(end, float) - start; along /= np.linalg.norm(along); h = np.array(hold); grip = np.array([(0, .012, .010, .029), (.08, .0165, .010, .034), (.5, .0175, .010, .0385), (.92, .0165, .010, .034), (1, .012, .010, .029)])
    made.append(sweep(f'{name}_holder', [h - along * .027, h, h + along * .027], grip, 'plastic_black', .02, 30))
    kit.join(f'wiper_{name}', made)
    rubber = np.array([(0, .0018, .0005, .008), (1, .0018, .0005, .008)]); sweep(f'wiper_rubber_{name}', [np.array(start) + (np.array(end) - start) * k for k in np.linspace(.008, .992, 14)], rubber, 'shadow_black', .08)
    # the hose of the washer comes out at the foot, runs around the shaft and disappears under the arm
    way = 1 if shaft[0] > 0 else -1; a = np.linspace(-np.radians(125), np.radians(38), 22); r = .034 + .037 * ramp(a[0], a[0] + 1.0, a) - .031 * ramp(-.5, a[-1], a); lift = np.interp(a, [a[0], a[0] + .35, a[-1]], [.006, .010, .022])
    tube(f'wiper_hose_{name}', shell.point(shaft[0] + way * r * np.cos(a), shaft[1] + r * np.sin(a), BASE + lift), .0036, 'rubber')


def build():
    for name, places in WIPERS.items():
        wiper(name, *places)
