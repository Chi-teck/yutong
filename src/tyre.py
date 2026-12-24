"""The tyre: its profile, and tyre.png with the relief of its side and tread as a normal map. Run `python3 tyre.py` after changes in the relief.

The picture is the skin of the tyre, unrolled: to the right clockwise around the wheel as seen from outside, upwards from the bead over the side and the
tread to the inner shoulder. The lettering and ribs follow a photo of a Goodyear S200. Plain numpy, no Blender here.
"""
from pathlib import Path

import numpy as np

import sizes as s

PICTURE = Path(__file__).parent / 'tyre.png'
W, H = 4096, 1024                                    # pixels around the wheel and across the skin: about 0.6 mm each
GROOVES, GROOVE_HALF, GROOVE_DEEP = (-.076, -.026, .026, .076), .0062, .0125      # the four grooves of the tread

# (y, radius) from the outer bead to the shoulder; y counts outwards from the middle of the tyre
SIDE = np.array([(.104, .288), (.114, .296), (.1225, .306), (.1300, .320), (.1375, .340), (.1435, .365), (.1470, .395), (.1475, .420), (.1455, .448), (.1415, .472),
                 (.1372, .4865), (.1330, .4980), (.1270, .5075), (.1190, .5135)])


EDGE = ((.0078, 0), (GROOVE_HALF, .0012), (.0036, GROOVE_DEEP))      # one side of a groove: (distance from its middle, depth)


def crown(y):
    """Radius of the tread, a little round."""
    return s.TYRE_RADIUS - .0072 * np.abs(y / .118) ** 2.2


def profile():
    """(y, radius, distance along the skin) around the tyre. Distances ignore the depth of the grooves, so the picture runs straight over them."""
    top, along = [], []
    for g in sorted(GROOVES, reverse=True):
        for d, deep in EDGE:
            top.append((g + d, crown(g + d) - deep))
        for d, deep in EDGE[::-1]:
            top.append((g - d, crown(g - d) - deep))
    for y in (.108, .060, .042, 0, -.042, -.060, -.108):
        top.append((y, crown(y)))
    top = np.array(sorted(top, reverse=True)); inner = SIDE[[13, 11, 9, 7, 4, 0]] * (-1, 1)
    flat = np.concatenate([SIDE, np.stack([top[:, 0], crown(top[:, 0])], 1), inner]); run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(flat, axis=0).T))])
    return np.concatenate([SIDE, top, inner]), run


LENGTH = profile()[1][-4]                             # the picture ends on the inner shoulder; the rest of the inner side is plain


def at_radius(r):
    """Distance along the skin where the outer side has the radius r."""
    return np.interp(r, SIDE[:, 1], profile()[1][:len(SIDE)])


def relief():
    """Heights in millimetres for every pixel."""
    from PIL import Image, ImageDraw, ImageFont
    run = (np.arange(H)[::-1] + .5) / H * LENGTH; h = np.zeros((H, W)); radius = np.interp(run, profile()[1][:len(SIDE)], SIDE[:, 1])
    bold, plain = 'NotoSans-Black.ttf', 'LiberationSans-Bold.ttf'
    angle = (np.arange(W) + .5) / W * 360                                 # clockwise from the top
    side = run < at_radius(.5134)

    def rib(r, wide, high):
        h[:] += (high * np.exp(-((run - at_radius(r)) / (wide / 2000)) ** 2))[:, None]

    def between(a, b):
        return ((angle - a) % 360) < ((b - a) % 360)

    def stamp(picture, middle, r, high):
        """Presses a picture in millimetres x 5 into the side; its middle at the angle and radius."""
        w = int(round(picture.width / 5000 / (2 * np.pi * r) * W)); t = int(round(picture.height / 5000 / LENGTH * H))
        a = np.asarray(picture.resize((w, t), Image.LANCZOS), float) / 255 * high
        x = int(round((middle % 360) / 360 * W - w / 2)); y = int(round(H - at_radius(r) / LENGTH * H - t / 2)); cols = np.arange(x, x + w) % W
        h[y:y + t, cols] = np.where(np.abs(a) > .02 * abs(high), np.maximum(h[y:y + t, cols], a) if high > 0 else h[y:y + t, cols] + a, h[y:y + t, cols])

    def word(text, middle, r, tall, high=.55, font=plain, wide=1.0, outline=0, gap=0.0, slant=0.0):
        """tall: height of the capitals in millimetres; wide stretches the letters, outline leaves only their edge."""
        size = int(tall * 5 / .716); f = ImageFont.truetype(font, size); widths = [f.getlength(c) + gap * 5 for c in text]
        picture = Image.new('L', (int(sum(widths)) + size, int(size * 1.25))); d = ImageDraw.Draw(picture); x = size / 2
        for c, w in zip(text, widths):
            d.text((x, size * 1.0), c, 255, font=f, anchor='ls'); x += w
        if slant:
            picture = picture.transform(picture.size, Image.AFFINE, (1, slant, -slant * size * .65, 0, 1, 0), Image.BICUBIC)
        if outline:
            from PIL import ImageFilter
            thin = picture.filter(ImageFilter.MinFilter(int(outline * 10) | 1)); picture = Image.fromarray((np.asarray(picture, int) - (np.asarray(thin, int) * .72).astype(int)).clip(0, 255).astype('uint8'))
        stamp(picture.resize((int(picture.width * wide), picture.height), Image.LANCZOS), middle, r, high)

    def frame(a, b, r0, r1, high=.45, line=1.2, corner=6):
        """A rounded box from the angle a to b."""
        r = (r0 + r1) / 2; w, t = np.radians((b - a) % 360) * r * 5000, (at_radius(r1) - at_radius(r0)) * 5000
        picture = Image.new('L', (int(w) + 20, int(t) + 20)); ImageDraw.Draw(picture).rounded_rectangle((10, 10, 10 + w, 10 + t), corner * 5, outline=255, width=int(line * 5)); stamp(picture, (a + ((b - a) % 360) / 2), r, high)

    def wing(middle, r, size):
        """The small winged foot, only roughly."""
        p = Image.new('L', (int(size * 5), int(size * 5))); d = ImageDraw.Draw(p); k = size * 5 / 100
        for o in ([(5, 88), (28, 50), (60, 12), (52, 45), (88, 30), (66, 58), (86, 60), (50, 78), (30, 74), (14, 95)], [(56, 76), (78, 70), (96, 90), (74, 92)]):
            d.polygon([(x * k, y * k) for x, y in o], fill=255)
        stamp(p, middle, r, .5)

    # ribs around the whole tyre, from the bead to the shoulder
    for r, wide, high in ((.309, 1.6, .7), (.3155, 1.2, .5), (.330, 1.0, .30), (.3655, 1.2, .45), (.4185, 1.2, .45), (.4265, 1.3, .5), (.4350, 1.3, .5), (.4470, 1.3, .5)):
        rib(r, wide, high)
    h += (.9 / (1 + np.exp(-(run - at_radius(.4850)) / .0007)) * side)[:, None]                       # the step where the shoulder begins
    # fine lines across, on the band with the large letters
    band = (radius > .3675) & (radius < .4165) & side
    hatch = .40 * (np.sin(2 * np.pi * np.arange(W) / 4) > 0)
    h += band[:, None] * np.where(between(286, 353) | between(112, 202), hatch, 0)[None]
    clean = lambda a, b: np.ix_(band, between(a, b))
    word('S200', 338, .391, 34, 1.2, bold, 1.3, 0, 6); word('+', 2.5, .391, 27, .9, bold)
    h[clean(17, 32)] = 0; frame(17.5, 31, .372, .413, corner=20); frame(19, 29.5, .377, .408, .35, .8, 15); word('G', 24, .391, 15, .5, bold, 1.6)
    frame(36, 61, .3765, .409, corner=8)
    for a, b in ((67.5, 87), (276, 283.5)):
        frame(a, b, .372, .414, .4, 1.1, 1); wing((a + b) / 2, .393, 30)
    word('GOODYEAR', 157, .392, 35, 1.2, bold, 1.62, 0, 9)
    word('NATIONAL HIGHWAY', 243, .3995, 11, .5, gap=2.5); word('STEER / ALL POSITION', 243, .3825, 11, .5, gap=2.5)
    word('295/80R22.5', 8, .3475, 16, .6, bold, 1.15, gap=2); word('152/148M', 42, .3475, 11, .5, gap=2); word('TUBELESS', 73, .3475, 9, .45, gap=2); word('RADIAL  TUBELESS', 122, .3475, 10, .5, gap=3)
    word('UNISTEEL', 158, .3475, 10, .5, gap=2.5); word('REGROOVABLE', 188, .3475, 10, .5, gap=2); word('LOAD RANGE H  18PR', 222, .3475, 8, .45, gap=1.5)
    word('DOT  4B9H  JKHR  2222', 262, .3475, 8, .45, gap=2); word('MAX LOAD SINGLE 3550 KG AT 850 KPA COLD', 306, .3475, 5.5, .4, gap=.8)
    for a in (100, 147, 206, 285, 338):
        x = int(a / 360 * W); rows = (radius > .331) & (radius < .3645) & side; h[np.ix_(rows, np.arange(x, x + 2) % W)] += .4
    # small cuts in the ribs of the tread, at both sides of every groove
    across = SIDE_END + crown_run(.119) ; y = np.interp(run, across[::1], np.linspace(.119, -.119, len(across)))
    x = np.arange(W); tread = ~side
    for g in GROOVES:
        for sign in (1, -1):
            d = (y - g) * sign - GROOVE_HALF; cut = tread & (d > -.001) & (d < .011); lean = (d * 1000 / .8 * .45 * sign)[:, None]; pitch = W / 160
            wave = np.abs((x[None] + lean + (pitch / 2 if sign < 0 else 0)) % pitch - pitch / 2)
            h -= cut[:, None] * 1.5 * np.clip(1.4 - wave, 0, 1)
    return h


SIDE_END = profile()[1][len(SIDE) - 1]


def crown_run(half, n=400):
    """Distances along the tread from +half to -half, from the end of the side."""
    y = np.linspace(half, -half, n); return np.concatenate([[0], np.cumsum(np.hypot(np.diff(y), np.diff(crown(y))))])


def normal_map():
    from PIL import Image
    h = relief(); run = (np.arange(H)[::-1] + .5) / H * LENGTH; r = np.interp(run, profile()[1][:len(SIDE)], SIDE[:, 1], right=s.TYRE_RADIUS)
    k = np.array([.25, .5, .25]); h = sum(w * np.roll(h, d, 1) for w, d in zip(k, (-1, 0, 1))); h[1:-1] = k[0] * h[:-2] + k[1] * h[1:-1] + k[2] * h[2:]
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * 2000 * np.pi * r / W)[:, None]
    dy = -np.gradient(h, axis=0) / (1000 * LENGTH / H)
    n = np.stack([-dx, -dy, np.ones_like(h)], 2); n /= np.linalg.norm(n, axis=2, keepdims=True)
    Image.fromarray(np.uint8(np.round(n * 127 + 128).clip(0, 255))).save(PICTURE, optimize=True)
    return h


if __name__ == '__main__':
    from PIL import Image
    h = normal_map(); print(f'{PICTURE}: {PICTURE.stat().st_size / 1e6:.1f} MB, skin {LENGTH:.3f} m')
    light = np.gradient(h, axis=1) * -.35 + np.gradient(h, axis=0) * .35
    Image.fromarray(np.uint8((light * 200 + 110).clip(0, 255))).save(Path(__file__).parents[1] / 'build/tyre-relief.png')
