"""Everything small on the sides: the oval handles of the luggage doors with their orange lights, grips, door locks, windows of the driver's sleeping place, studs, turn signals, reflectors,
stickers, emergency buttons, lettering and the two grilles. The openings behind them are cut in panels.py. Places and shapes from photos.

Local places (a, b) are metres to the right and up for someone who looks at the part, on both sides of the bus.
"""
import numpy as np

import kit
import shell
from body import body, side_grille_hollow
from grilles import folded_sheet
from letters import badge, text
from lines import spaced
from panels import box, CABIN_WINDOWS, GRILLE_TURN, HANDLES, LOCKS, oval, PLATES, PULLS, SIDE_GRILLES
from skin import banded, distance, ribbon, to_object

# (s, t) of the studs that hold the panels, of the turn signals, and of the reflectors
STUDS = [(1.651, .456), (2.154, .456), (2.949, 1.336), (4.136, 1.336), (4.290, .612), (4.796, .612), (9.277, 1.341), (10.488, 1.341), (10.802, .601), (11.515, .601), (11.666, .601), (12.790, .596),
         (-12.790, .596), (-11.676, .600), (-11.526, .600), (-10.817, .600), (-10.513, 1.330), (-9.302, 1.330), (-4.807, .606), (-4.306, .606), (-4.159, 1.334), (-2.971, 1.334)]
SIGNALS = [(2.596, 1.027), (11.192, .982), (-11.188, .970), (-2.608, 1.026)]
REFLECTORS = [(2.599, .673), (11.191, .664), (12.784, .661), (-12.780, .652), (-11.173, .653), (-2.609, .667)]
# the hollows in the plates, from the middle
HANDLE_HOLLOW, PULL_HOLLOW, LOCK_SLOT, LOCK_DIAL, CABIN_HOLLOW = oval(.059, .0505, 2.7, (-.002, .003), 60), spaced(box(.0510, .0235, .012, (0, .002)), .02), spaced(box(.0165, .0400, .006, (-.0405, 0)), .02), oval(.0425, .0425, 2, (.0350, 0), 48), spaced(box(.150, .056, .054), .03)
EXITS = [(5.011, 3.090), (9.970, 3.107), (-9.965, 3.100), (-5.015, 3.079)]


def piece(name, at, outline, material, height, holes=(), step=.02, rows=(), flange=0.0, h=4e-4):
    """A small piece at the place at; height is a number or a function of the local place: metres out of the body. rows: distances from the edges where it bends; holes: outlines with their own rows."""
    v, f = banded(outline, (0, *rows), holes, step=step); a, b = v.T; up = height if callable(height) else (lambda a, b: np.full(len(a), float(height)))
    place = lambda a, b: shell.point(at[0] + a, at[1] + b, up(a, b)); n = np.cross(place(a + h, b) - place(a - h, b), place(a, b + h) - place(a, b - h)); n /= np.linalg.norm(n, axis=1, keepdims=True)
    return to_object(name, place(a, b), n, shell.point(at[0] + a, at[1] + b), shell.normal(at[0] + a, at[1] + b), f, material, flange)


def closed(o):
    return np.concatenate([o, o[:1]])


def edge(outline, a, b, radius):
    """From 0 at the outline to 1 at the distance radius inside it, like a quarter circle."""
    return np.sqrt(np.clip(1 - (1 - np.clip(distance(closed(outline), a, b) / radius, 0, 1)) ** 2, 0, 1))


def bowl(name, at, outline, levels, material='plastic_black', step=.02):
    """A hollow: the outline again and again, smaller and deeper. levels: (size, height)."""
    o = np.asarray(outline); c = (o.max(0) + o.min(0)) / 2; n = len(o); rings = [c + (o - c) * k for k, _ in levels]; p = np.concatenate([shell.point(*(r + at).T, z) for r, (_, z) in zip(rings, levels)])
    f = [(i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n)[::-1] for i in range(len(levels) - 1) for j in range(n)]
    q = np.roll(o, -1, 0)
    if (o[:, 0] * q[:, 1] - q[:, 0] * o[:, 1]).sum() < 0:
        f = [q[::-1] for q in f]
    last = list(range((len(levels) - 1) * n, len(levels) * n)); normal = shell.normal(*at)[0]; a, b, d = (p[last[k]] for k in (0, n // 3, 2 * n // 3))
    return kit.sharp(kit.mesh(name, p.tolist(), [*f, tuple(last if np.cross(b - a, d - a) @ normal > 0 else last[::-1])], material, smooth=True), 50)


def handle(at):
    """A black plate with a hollow for the hand; the grip lies across it and carries an orange light. A small cap covers the keyhole."""
    plate = PLATES['handle']; grip = oval(.0890, .0208, 4.0, (0, -.0100)); light = spaced(box(.0675, .0125, .0122, (0, -.0100)), .02)
    k = np.radians(np.linspace(-62, 178, 18)); cap = np.concatenate([np.stack([.0690 + .0115 * np.cos(k), -.0370 + .0115 * np.sin(k)], 1), [(.0470, -.0500), (.0480, -.0520), (.0500, -.0525)]])      # like a drop
    face = lambda a, b: .0015 + .0095 * edge(plate, a, b, .0105) + .0015 * (1 - (a / .106) ** 2 - (b / .0635) ** 2) - .0050 * (1 - edge(HANDLE_HOLLOW, a, b, .0090))
    up = lambda a, b: .0125 + .0055 * edge(grip, a, b, .0060)
    black = [piece('handle_plate', at, plate, 'plastic_black', face, ((HANDLE_HOLLOW, (0, .0010, .003, .006, .009)),), .02, (.0010, .003, .006, .0100), .002), bowl('handle_bowl', at, HANDLE_HOLLOW, [(1, .0055), (.965, -.004), (.90, -.017), (.76, -.025), (.45, -.028)]),
             piece('handle_grip', at, grip, 'plastic_black', up, (), .02, (.0008, .0024, .0045), .012), piece('handle_cap', at, cap, 'plastic_black', lambda a, b: .0098 + .0040 * edge(cap, a, b, .003), (), .01, (.0008, .0022), .004)]
    return dict(black=black, prism=[piece('handle_light', at, light, 'lamp_orange_prism', lambda a, b: .0178 + .0022 * edge(light, a, b, .0022), (), .02, (.0006, .0016), .003)], led=[piece('handle_led', at, box(.0085, .0058, .0015, (0, -.0100)), 'lamp_amber', .0202)], seat=[piece('handle_dot', at, oval(.0015, .0015, 2, (0, -.0100), 10), 'shadow_black', .0205)])


def pull(at):
    """A small grip: a frame with rounded ends around a hollow, with a lip below."""
    plate = PLATES['pull']; lip = box(.0370, .0060, .0040, (0, -.0165))
    face = lambda a, b: .0010 + .0080 * edge(plate, a, b, .0075) - .0035 * (1 - edge(PULL_HOLLOW, a, b, .0040))
    return dict(black=[piece('pull_plate', at, plate, 'plastic_black', face, ((PULL_HOLLOW, (0, .0010, .0024, .0040)),), .02, (.0010, .0028, .0055), .002), bowl('pull_bowl', at, PULL_HOLLOW, [(1, .0050), (.98, -.012), (.93, -.024), (.80, -.027)]),
                       piece('pull_lip', at, lip, 'plastic_black', lambda a, b: .0030 + .0025 * edge(lip, a, b, .0025), (), .02, (.0008,), .014)])


def lock(at):
    """The lock of a passenger door: a plate with a slot for the fingers and a round dial with a wing to turn."""
    plate = PLATES['lock']; dial = oval(.0335, .0335, 2, (.0350, 0), 40); hub = oval(.0140, .0140, 2, (.0350, 0), 28); wing = np.array(box(.0085, .0350, .0060)); turn = np.radians(-9)
    wing = wing @ np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]]) + (.0350, 0)
    face = lambda a, b: .0010 + .0085 * edge(plate, a, b, .0060) - .0025 * (1 - edge(LOCK_SLOT, a, b, .0030)) - .0030 * (1 - edge(LOCK_DIAL, a, b, .0045))
    return dict(black=[piece('lock_plate', at, plate, 'plastic_black', face, ((LOCK_SLOT, (0, .0010, .0030)), (LOCK_DIAL, (0, .0014, .0045))), .02, (.0010, .0026, .0056), .002), bowl('lock_slot', at, LOCK_SLOT, [(1, .0063), (.98, -.010), (.92, -.022), (.80, -.024)]),
                       bowl('lock_ring', at, LOCK_DIAL, [(1, .0058), (.97, 0), (.93, -.006), (.70, -.007)]), piece('lock_dial', at, dial, 'plastic_black', lambda a, b: .0010 + .0070 * edge(dial, a, b, .0040), (), .02, (.0010, .0028), .008),
                       piece('lock_wing', at, wing, 'plastic_black', lambda a, b: .0120 + .0080 * edge(wing, a, b, .0040), (), .02, (.0010, .0026), .012), piece('lock_hub', at, hub, 'plastic_black', lambda a, b: .0185 + .0040 * edge(hub, a, b, .0040), (), .02, (.0010, .0026), .010)])


def cabin_window(at):
    """The small window of the driver's sleeping place: a wide frame, the glass deep in it and two latches below."""
    frame = PLATES['cabin']; pane = box(.1470, .0530, .0510)
    face = lambda a, b: .0010 + .0090 * edge(frame, a, b, .0100) - .0030 * (1 - edge(CABIN_HOLLOW, a, b, .0060))
    latches = [piece('cabin_latch', at, box(.0140, .0050, .0020, (x, -.0440)), 'plastic_black', lambda a, b: .0000, (), .02, (), .018) for x in (-.080, .080)]
    return dict(black=[piece('cabin_frame', at, frame, 'plastic_black', face, ((CABIN_HOLLOW, (0, .0014, .0036, .0060)),), .03, (.0012, .0035, .0065, .0098), .002), bowl('cabin_bowl', at, CABIN_HOLLOW, [(1, .0063), (.995, -.004), (.985, -.0195), (.93, -.0200)]), *latches], glass=[piece('cabin_glass', at, pane, 'glass_dark', -.0180, (), .05)])


def stud(at):
    """A quarter-turn stud: a round steel head with a slot, in a dark seat."""
    p, n = shell.point(*at, body(*(np.array([abs(v)]) for v in at))[0])[0], shell.normal(*at)[0]; high = lambda z: float((body(np.array([abs(at[0])]), np.array([at[1]]))[0])) + z; slot = box(.0085, .0014, .0010)
    return dict(steel=[kit.turned('stud', p, [(.0150, -.002), (.0150, .0022), (.0142, .0036), (.0115, .0052), (.0070, .0062), (0, .0066)], 'chrome', 1, 26, 60, axis=n)], seat=[kit.turned('stud_seat', p, [(.0172, -.002), (.0172, .0008), (.0150, .0010)], 'shadow_black', 1, 26, axis=n),
                piece('stud_slot', at, slot @ np.array([[.86, .5], [-.5, .86]]), 'shadow_black', high(.0070), (), .02)])


def signal(at):
    """The oval turn signal: an orange dome with a bright middle on a black seal."""
    seal, dome = oval(.0735, .0405, 2.1, n=56), oval(.0705, .0375, 2.1, n=56)
    lens = piece('signal_lens', at, dome, 'lamp_amber_prism', lambda a, b: .0040 + .0070 * edge(dome, a, b, .0060) + .0110 * np.clip(1 - (a / .0705) ** 2 - (b / .0375) ** 2, 0, 1) ** .8, (), .009, (.0008, .0022, .0042, .0070), .004)
    a, b = (v.ravel() for v in np.meshgrid(np.linspace(-.072, .072, 49), np.linspace(-.039, .039, 27))); r = np.hypot(a / .0705, b / .0375); bulb = np.exp(-((a / .020) ** 2 + (b / .012) ** 2)); ring = .12 * np.cos(r * 21)
    kit.tone(lens, shell.point(at[0] + a, at[1] + b, .015), np.clip(.80 + .75 * bulb + ring * (r < .82) - .34 * (r > .84), .3, 1.7))
    return dict(seal=[piece('signal_seal', at, seal, 'plastic_black', .0035, (), .05, (), .002)], lens=[lens])


def reflector(at):
    plate, inner, lamp = box(.0575, .0280, .0040), box(.0530, .0235, .0030), box(.0060, .0085, .0020)
    return dict(orange=[piece('reflector_edge', at, plate, 'lamp_amber', lambda a, b: .0040 + .0065 * edge(plate, a, b, .0030), ((inner, (0, .0010)),), .02, (.0008, .0020), .003), piece('reflector_lamp', at, lamp, 'lamp_amber', .0112, (), .02, (), .001)],
                prism=[piece('reflector_face', at, inner, 'lamp_amber_prism', .0102, (), .03)])


def label(at, a, b, lines, material, height, gap=1.55):
    """A white sticker with printed lines."""
    made = [text('label_text', line, (at[0], at[1] + ((len(lines) - 1) / 2 - i) * height * gap), height, material, LABEL + .0010) for i, line in enumerate(lines)]
    return dict(white=[piece('label', at, box(a, b, min(b * .25, .008)), 'sign_white', LABEL, (), .06)], **{material: made})


LABEL = .0012


def button(at):
    """The emergency button for a door: red, on a dark plate with a thin light edge."""
    plate, inner = spaced(box(.0400, .0400, .0050), .03), spaced(box(.0368, .0368, .0030), .03)
    return dict(edge=[piece('button_edge', at, plate, 'sign_white', .0040, ((inner, (0, .0008)),), .03, (.0008,), .002)], black=[piece('button_plate', at, inner, 'plastic_black', .0020, (), .04)],
                red=[kit.turned('button', shell.point(*at)[0], [(.0225, 0), (.0225, .0070), (.0210, .0098), (.0170, .0120), (.0090, .0132), (0, .0135)], 'lamp_red', 1, 36, 45, axis=shell.normal(*at)[0])])


def flap_lock(at):
    plate = box(.0100, .0150, .0030); return dict(black=[piece('flap_lock', at, plate, 'plastic_black', lambda a, b: .0010 + .0030 * edge(plate, a, b, .0025), (), .03, (.0008, .0018), .003)])


def washer(at):
    """The sign at the filler of the windscreen washer: a windscreen with two jets of water above it."""
    k = np.radians(np.linspace(44, 136, 16)); fan = lambda low, high, less: np.concatenate([np.stack([r * np.cos(a), r * np.sin(a) - .030], 1) for r, a in ((high, np.clip(k, k[0] + less / high, k[-1] - less / high)), (low, np.clip(k, k[0] + less / low, k[-1] - less / low)[::-1]))])
    half = np.radians(np.linspace(0, 180, 12)); jet = lambda x: ribbon(np.stack([x + .0062 * np.cos(half), .0185 + .0072 * np.sin(half)], 1), .0015)[::-1]
    return dict(white=[piece('washer_sign', at, fan(.0140, .0440, 0), 'sign_white', LABEL, ((fan(.0190, .0390, .0045), (0,)),), .03), *(piece('washer_jet', at, jet(x), 'sign_white', LABEL, (), .03) for x in (-.0078, .0078))])


def grilles():
    """Both are full of small holes, and a fold is darkest right under the edge of the one above."""
    folded_sheet('side_grille_left', SIDE_GRILLES[1], body, .5885, 'paint_matt_mesh', 1, .24, 8, .036)
    folded_sheet('side_grille_right', SIDE_GRILLES[-1] if GRILLE_TURN > 0 else SIDE_GRILLES[-1][::-1], lambda x, t: body(x, t) - side_grille_hollow(x, t), 1.7285, 'paint_matt_mesh', -1, .24, 5, .036)


def build():
    groups = {}
    for make, places in ((handle, HANDLES), (pull, PULLS), (lock, LOCKS), (cabin_window, CABIN_WINDOWS), (stud, STUDS), (signal, SIGNALS), (reflector, REFLECTORS), (button, [(-8.632, 1.471), (-2.710, 1.470)]), (washer, [(1.793, .694)]), (flap_lock, [(4.540, 1.291), (-4.540, 1.284), (11.052, .945), (-11.412, 1.238)])):
        for at in places:
            for kind, objects in make(at).items():
                groups.setdefault(kind, []).extend(objects)
    for at, *what in (*((at, .150, .029, ['EMERGENCY EXIT'], 'sign_red', .0205) for at in EXITS), ((4.440, 1.291), .050, .0190, ['DIESEL'], 'sign_red', .0170), ((-4.469, 1.284), .050, .0190, ['DIESEL'], 'sign_red', .0170),
                      ((10.980, .945), .035, .035, ['AdBlue'], 'sign_blue', .0115), ((-11.340, 1.238), .042, .030, ['ANTI-', 'FREEZE'], 'sign_blue', .0130),
                      *((at, .040, .040, ['EMERGENCY', 'DOOR', 'RELEASE'], 'sign_red', .0074) for at in ((-8.508, 1.470), (-2.591, 1.465)))):
        for kind, objects in label(at, *what).items():
            groups.setdefault(kind, []).extend(objects)
    for kind, objects in groups.items():
        by_material = {}
        for o in objects:
            by_material.setdefault(o.data.materials[0].name, []).append(o)
        for material, same in by_material.items():
            made = kit.join(f'side_{kind}_{material}', same)
            if kind == 'glass':
                kit.bright([made], .4)
    for name, left in (('left', 2.352), ('right', -2.722)):
        badge(f'side_letters_{name}', 'yutong', left, 2.306, lambda s, t: 0 * s - .003, .0045, 'sign_white')
    grilles()
