"""Parts on the engine cover and the rear bumper: the two grilles, the chrome handle above the plate, the black door handle, the exhaust, parking sensors, the rear camera
and the two round frames in the rear window."""
import numpy as np

import kit
import shell
from body import cover, cover_sheet
from grilles import folded_sheet
from kit import turned
from lines import END, even, rounded
from panels import EXHAUST, GRILLE, rear_panel
from skin import distance, offset, patch, ramp, strip

def grille(sign):
    """On the left the folded sheet is full of small holes, drawn in the page (HOLES in page/hangar.js); on the right it is closed."""
    folded_sheet(f'rear_grille_{sign}', GRILLE, cover_sheet, 1.216, 'paint_blue_mesh' if sign > 0 else 'paint_blue', sign, columns=14)


def chrome_handle():
    """A bar above the plate: it comes out quickly to a nearly flat face down to a lip, and both ends bend back to the body. The lower half is darkened with a sharp edge,
    like chrome that mirrors the sky and the ground: the hangar is light all around."""
    half, n = .330, 32
    bend = 1 - (1 - np.cos(np.linspace(0, np.pi / 2, 11))) * .034 / half; u = np.unique(np.concatenate([-bend, np.linspace(-bend[-1], bend[-1], n), bend]).round(6)); from_end = (1 - np.abs(u)) * half; out = np.sqrt(np.clip(1 - (1 - np.clip(from_end / .034, 0, 1)) ** 2, 0, 1))            # the ends come out of the body in a quarter circle
    top = 1.5335 - .006 * u ** 2 - .012 * (1 - out) ** 1.5; low = 1.4850 - .0015 * u ** 2
    # across the bar, from the top at the body over the face to the lip and back below: how far down (0 to 1) and how far out
    a = np.sort(np.append(np.linspace(0, np.pi / 2, 17), [1.055, 1.060])); face = np.stack([1 - np.cos(a) ** .75, np.sin(a) ** .75], 1) * (.90, .046)
    across = np.concatenate([[(0, -.030)], face, [(.95, .0462), (.985, .0452), (1, .0432), (.985, .0410), (.93, .036), (.90, -.035)]])
    t = top[:, None] + (low - top)[:, None] * across[None, :, 0]; away = np.where(across[None, :, 1] > 0, across[None, :, 1] * (.02 + .98 * out[:, None]), across[None, :, 1])
    x = np.repeat(END + u[:, None] * half, len(across), 1); base = cover_sheet(END - np.abs(x - END).ravel(), t.ravel())
    p = shell.point(x.ravel(), t.ravel(), base + away.ravel()); m = len(across); i, j = (v.ravel() for v in np.meshgrid(np.arange(len(u) - 1), np.arange(m - 1), indexing='ij'))
    faces = np.stack([i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j], 1)
    value = np.concatenate([[1], np.where(a < 1.0575, 1, .03 + .25 * np.clip((a - 1.06) / .51, 0, 1) ** 2), [.6, .9, .9, .5, .15, .1]])
    kit.tone(kit.sharp(kit.mesh('rear_handle', p.tolist(), faces.tolist(), 'chrome_soft', smooth=True), 40), p, np.tile(value, len(u)))


def door_handle():
    """The black handle that opens the engine cover: a round frame around a hollow, with a grip across it."""
    z = .9725; w, h = .1040, .0660; o = rounded([(END - w, z - h), (END + w, z - h), (END + w, z + h), (END - w, z + h)], [.058] * 4)
    k = np.linspace(0, 2 * np.pi, 240, endpoint=False); power = lambda a, b, n: even(np.stack([END + a * np.sign(np.cos(k)) * np.abs(np.cos(k)) ** (2 / n), z + b * np.sign(np.sin(k)) * np.abs(np.sin(k)) ** (2 / n)], 1), .0055)
    o, hollow = power(w, h, 2.7), power(w - .021, h - .015, 2.6); edge, inner = (np.concatenate([q, q[:1]]) for q in (o, hollow))

    def lift(x, t):
        d = distance(edge, x, t); depth = (np.abs(x - END) / (w - .021)) ** 2.6 + (np.abs(t - z) / (h - .015)) ** 2.6 < 1
        flange = .0125 * np.sqrt(np.clip(1 - (1 - np.clip(d / .010, 0, 1)) ** 2, 0, 1))
        return cover(x, t) + .001 + flange - .0100 * depth * ramp(0, .012, distance(inner, x, t))
    rows = [(c, d, offset(c, d)[:-1]) for c, all_d in ((edge, (.0008, .0022, .0045, .0075, .0105)), (inner, (0, .003, .006, .009, .012))) for d in all_d]            # along the rim and down into the hollow
    made = [patch('rear_door_handle', o, 'plastic_black', lift, step=.010, flange=.01, h=1.5e-3, extra=np.concatenate([q[distance(c, *q.T) > .97 * d - 1e-9] for c, d, q in rows]))]
    grip = np.stack([END + np.linspace(-.079, .079, 30), z - .004 + .004 * np.linspace(-1, 1, 30) ** 2], 1)
    made.append(strip('rear_door_grip', grip, .0165, .0150, 'plastic_black', lambda x, t: cover(x, t) + .0025, step=.005))
    kit.join('rear_door_handle', made)


def exhaust():
    x, y, z = EXHAUST; at = (-6.150, y, z - .012); axis = (-1, 0, -.06)
    turned('exhaust', at, [(.0670, -.42), (.0670, -.002), (.0662, -.0004), (.0648, 0), (.0634, -.0006), (.0628, -.0030)], 'exhaust', 1, 64, axis=axis)
    turned('exhaust_inside', at, [(.0628, -.0030), (.0620, -.30), (0, -.30)], 'shadow_black', 1, 64, axis=axis)
    p = shell.point(-13.573, .552, -.070)[0]; turned('exhaust_back', p, [(.12, 0), (0, 0)], 'shadow_black', 1, 32, axis=shell.normal(-13.573, .552)[0])


def sensors():
    made = []
    for s in (13.184, 13.945, -13.184, -13.945):
        t = .644 if abs(s) < 13.5 else .672; p, n = shell.point(s, t)[0], shell.normal(s, t)[0]
        made.append(turned(f'sensor_{s}', p, [(.0150, -.02), (.0150, .0012), (.0144, .0020), (.0118, .0024), (.0108, .0020), (.0102, .0004), (.0092, .0004), (.0088, .0022), (.0080, .0028), (0, .0032)], 'paint_blue', 1, 28, 50, axis=n))
    kit.join('rear_sensors', made)


def window():
    """Chrome rings in the lower corners of the rear window, and the camera above it."""
    rings, glass = [], []
    for s in (13.500, -13.500):
        t = 2.736; n = shell.normal(s, t)[0]; p = shell.point(s, t, float(rear_panel(np.array([13.5]), np.array([t]))[0]))[0]
        rings.append(turned(f'window_ring_{s}', p, [(.0470, -.01), (.0470, .002), (.0458, .0052), (.0430, .0070), (.0395, .0066), (.0365, .0046), (.0350, .0020), (.0350, -.004)], 'chrome', 1, 54, axis=n))
        glass.append(turned(f'window_knob_{s}', p, [(.0352, .0006), (.0300, .0022), (.0150, .0036), (0, .0040)], 'lamp_dark', 1, 48, axis=n))
    kit.join('window_rings', rings); kit.join('window_knobs', glass)
    p, n = shell.point(END, 3.385, -.02)[0], shell.normal(END, 3.385)[0]
    turned('rear_camera', p, [(.036, -.02), (.036, .020), (.034, .030), (.028, .038), (.017, .0415), (0, .042)], 'plastic_gloss', 1, 40, axis=n)
    q = p + n * .030 + np.array((-.0115, 0, -.0266)); axis = (-.75, 0, -.66)
    turned('rear_camera_eye', q, [(.0125, -.01), (.0125, .0035), (.0112, .0048), (.0100, .0040), (.0095, .0026), (0, .0060)], 'panel_black', 1, 32, axis=axis)


def build():
    grille(1); grille(-1); chrome_handle(); door_handle(); exhaust(); sensors(); window()
