"""Draws cab.png, the printed and lit things in the cab: gauges, screens, symbols of the switches, signs. Run: python3 cabart.py
PLACES gives the box of each thing in the picture, in pixels from the top left; kit.picture() puts it on a flat piece."""
import math
from pathlib import Path

SIZE = 1024
PLACES = {'gauge_l': (0, 0, 256, 256), 'gauge_r': (256, 0, 512, 256), 'lcd': (512, 0, 672, 256), 'wheel_badge': (672, 0, 1024, 80), 'pad_l': (672, 80, 768, 176), 'pad_r': (768, 80, 864, 176),
          'knob': (864, 80, 960, 176), 'cluster_keys': (672, 176, 992, 208), 'warning_strip': (672, 208, 1024, 256), 'sign': (0, 256, 440, 456), 'sticker': (440, 256, 640, 416), 'monitor': (640, 256, 1008, 456),
          'screen': (0, 456, 512, 848), 'keys': (512, 456, 576, 716), 'climate': (576, 456, 1024, 586), 'recorder': (576, 586, 1024, 716), 'clock': (0, 848, 240, 928), 'blind_logo': (240, 848, 504, 1024), 'speaker': (0, 928, 96, 1024)}
#            symbols of the switches, in the order of the panels; ! at the start: a red switch
SWITCHES = ['abs', 'heatwin', 'fan', 'bell', 'engine', 'horn', 'battery', '!hazard', 'washer',
            'mirror', 'door1', 'door2', 'TV', 'fuel', 'cruise', 'cruise+', 'coil', 'bus',
            'busopen', 'outfire', '!brake', 'lamp', 'key', 'lampnight', 'light', 'lightdown', '!open']
CELL = (56, 100)
PLACES |= {'switch_' + n.strip('!'): (512 + i % 9 * CELL[0], 720 + i // 9 * CELL[1], 512 + i % 9 * CELL[0] + CELL[0], 720 + i // 9 * CELL[1] + CELL[1]) for i, n in enumerate(SWITCHES)}


def draw():
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    K = 4; face = lambda size, bold=False: ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf', int(size * K))
    sheet = Image.new('RGB', (SIZE, SIZE), (20, 21, 23)); white, grey, blue, red = (232, 236, 238), (150, 156, 160), (40, 170, 225), (225, 40, 30)

    class Tile:
        """One thing, drawn four times as large; coordinates are pixels of the finished picture."""
        def __init__(self, name, ground):
            self.name = name; x0, y0, x1, y1 = PLACES[name]; self.w, self.h = x1 - x0, y1 - y0; self.im = Image.new('RGB', (self.w * K, self.h * K), ground); self.d = ImageDraw.Draw(self.im)

        def __enter__(self): return self
        def __exit__(self, *e): sheet.paste(self.im.resize((self.w, self.h), Image.LANCZOS), PLACES[self.name][:2])
        def text(self, x, y, s, size, colour=white, bold=False, anchor='mm'): self.d.text((x * K, y * K), s, colour, face(size, bold), anchor)
        def line(self, p, colour=white, width=1.5): self.d.line([(x * K, y * K) for x, y in p], colour, max(1, int(width * K)), 'curve')
        def ring(self, x, y, r, colour=white, width=1.5, a0=0, a1=360): self.d.arc([(x - r) * K, (y - r) * K, (x + r) * K, (y + r) * K], a0, a1, colour, max(1, int(width * K)))
        def disc(self, x, y, r, colour): self.d.ellipse([(x - r) * K, (y - r) * K, (x + r) * K, (y + r) * K], colour)
        def box(self, x0, y0, x1, y1, fill=None, outline=None, width=1, radius=0): self.d.rounded_rectangle([x0 * K, y0 * K, x1 * K, y1 * K], radius * K, fill, outline, int(width * K))
        def poly(self, p, fill): self.d.polygon([(x * K, y * K) for x, y in p], fill)
        def fade(self, x0, y0, x1, y1, top, bottom):
            for y in range(int(y0 * K), int(y1 * K)):
                k = (y / K - y0) / (y1 - y0); self.d.line([(x0 * K, y), (x1 * K, y)], tuple(int(a + (b - a) * k) for a, b in zip(top, bottom)))

    def gauge(name, numbers, unit, red_from, value, small, small_value, small_unit):
        with Tile(name, (9, 10, 12)) as t:
            c = 128; turn = lambda k: math.radians(188 + 208 * k); at = lambda r, a: (c + r * math.cos(a), c + r * math.sin(a)); n = len(numbers) - 1
            t.disc(c, c, 126, (13, 14, 16)); t.ring(c, c, 100, (38, 41, 45), .8)
            for i in range(n * 5 + 1):
                k = i / (n * 5); a = turn(k); big = i % 5 == 0; t.line([at(120, a), at(103 if big else 111, a)], red if k >= red_from else white, 2.6 if big else 1.3)
            for i, v in enumerate(numbers): t.text(*at(86, turn(i / n)), str(v), 15)
            t.text(c, c - 44, unit, 12, grey)
            for i in range(9):
                a = math.radians(210 + 120 * i / 8); t.line([(c + 46 * math.cos(a), 192 + 46 * math.sin(a)), (c + (40 if i % 4 else 36) * math.cos(a), 192 + (40 if i % 4 else 36) * math.sin(a))], red if i > 6 else white, 1.4)
            for i, v in enumerate(small): a = math.radians(210 + 60 * i); t.text(c + 27 * math.cos(a), 192 + 27 * math.sin(a), v, 8)
            t.text(c, 214, small_unit, 9, grey); a = math.radians(210 + 120 * small_value); t.line([(c, 196), (c + 36 * math.cos(a), 192 + 36 * math.sin(a))], (240, 240, 240), 2.2)
            a = turn(value); s = (math.cos(a + math.pi / 2), math.sin(a + math.pi / 2)); p = at(104, a); q = at(-14, a)
            t.poly([(p[0] + s[0], p[1] + s[1]), (p[0] - s[0], p[1] - s[1]), (q[0] - 3.4 * s[0], q[1] - 3.4 * s[1]), (q[0] + 3.4 * s[0], q[1] + 3.4 * s[1])], (246, 246, 246)); t.disc(c, c, 14, (28, 30, 33)); t.disc(c, c, 11, (16, 17, 19))
    gauge('gauge_l', range(0, 40, 5), 'x100 r/min', .86, .0, ('0', '80', '120'), .35, '°C')
    gauge('gauge_r', range(0, 160, 20), 'km/h', .72, .0, ('16', '24', '32'), .62, 'V')

    with Tile('lcd', (4, 6, 10)) as t:
        t.fade(0, 0, 160, 256, (10, 22, 38), (3, 6, 10)); t.text(80, 16, '12:26', 13); t.text(18, 16, '⌂', 14, blue); t.text(142, 16, '⚙', 13)
        t.line([(12, 30), (148, 30)], (30, 70, 100), 1); t.text(34, 60, 'IFE', 11, grey); t.text(92, 60, '0.0', 17); t.text(136, 60, 'l/h', 9, grey)
        for i in range(9): t.box(30 + 12 * i, 78, 39 + 12 * i, 82, blue if i < 3 else (24, 60, 84))
        t.text(80, 104, 'Door closed', 12); t.line([(12, 122), (148, 122)], (30, 70, 100), 1)
        for y, k in ((142, 7), (166, 5)):
            t.text(26, y, 'E', 10, grey); t.text(136, y, 'F', 10, grey)
            for i in range(8): t.box(38 + 11 * i, y - 4, 47 + 11 * i, y + 4, blue if i < k else (24, 60, 84))
        t.text(80, 204, 'N', 32, white, True); t.text(8, 242, '7126 km', 10, anchor='lm'); t.text(152, 242, '787.0 km', 10, anchor='rm')
    with Tile('wheel_badge', (24, 25, 27)) as t:
        t.fade(0, 0, 352, 80, (34, 35, 38), (18, 19, 21)); t.text(176, 42, 'YUTONG', 46, (20, 20, 22), True); t.text(175, 40, 'YUTONG', 46, (214, 218, 222), True)
    for name, signs in (('pad_l', '✆▲▼◀▶'), ('pad_r', '✓+−◀▶')):
        with Tile(name, (22, 23, 25)) as t:
            t.box(6, 6, 90, 90, (30, 31, 34), (70, 73, 77), 1.2, 10); t.line([(8, 8), (34, 34)], (62, 65, 69)); t.line([(88, 8), (62, 34)], (62, 65, 69)); t.line([(8, 88), (34, 62)], (62, 65, 69)); t.line([(88, 88), (62, 62)], (62, 65, 69)); t.box(33, 33, 63, 63, (38, 40, 43), (80, 83, 87), 1.2, 5)
            for s, p in zip(signs, ((48, 48), (48, 20), (48, 76), (20, 48), (76, 48))): t.text(*p, s, 15)
    with Tile('knob', (18, 19, 21)) as t:
        for x in (22, 40, 58, 74): t.line([(x, 34), (x, 62)] if x < 74 else [(x, 48), (x, 62)], white, 2)
        t.line([(22, 48), (74, 48)], white, 2)
        for x, y, s in ((22, 24, '2'), (40, 24, '4'), (58, 24, '6'), (22, 73, '1'), (40, 73, '3'), (58, 73, '5'), (76, 73, 'R')): t.text(x, y, s, 13, white, True)
    with Tile('cluster_keys', (13, 14, 16)) as t:
        for i, s in enumerate('≡+−↵'): t.text(50 + 73 * i, 16, s, 18)
    with Tile('warning_strip', (8, 9, 11)) as t:
        for i, (s, c) in enumerate((('◀', (20, 60, 30)), ('P', red), ('⚠', (90, 60, 10)), ('☼', (20, 40, 80)), ('!', red), ('▶', (20, 60, 30)))): t.text(40 + 55 * i, 25, s, 22, c, True)
    with Tile('sign', (12, 12, 13)) as t:
        t.box(4, 4, 436, 196, None, (225, 228, 230), 2, 8); t.line([(236, 6), (236, 194)], white, 1.4); t.line([(6, 96), (434, 96)], white, 1.2); t.line([(82, 6), (82, 194)], white, 1.2); t.line([(159, 6), (159, 194)], white, 1.2); t.line([(366, 6), (366, 194)], white, 1.2)
        for x, s in ((43, '53'), (120, '0'), (197, '0')): t.text(x, 146, s, 44, white, True)
        for x, p in ((43, [(34, 26), (36, 56), (54, 56), (58, 80)]), (120, [(120, 32), (120, 58), (113, 82)]), (197, [(190, 30), (192, 54), (208, 54), (214, 74)])):
            t.disc(p[0][0], 22, 7, white); t.line(p, white, 7)
        t.line([(120, 58), (127, 82)], white, 7); t.line([(120, 38), (134, 28)], white, 4); t.ring(196, 66, 18, white, 3, 20, 230); t.line([(28, 40), (28, 66), (48, 66)], white, 3)
        for y, rows, v in ((50, ('MAXIMUM', 'LUGGAGE LOAD', '(KG)'), '800'), (146, ('MAXIMUM', 'OPERATING SPEED', '(KM/H)'), '100')):
            for i, s in enumerate(rows): t.text(301, y - 21 + 21 * i, s, 11.5)
            t.text(400, y, v, 20, white, True)
    with Tile('sticker', (238, 238, 232)) as t:
        t.box(0, 0, 200, 30, (240, 160, 30)); t.text(100, 16, '⚠ WARNING', 16, (20, 20, 20), True)
        for i in range(10): t.line([(12, 44 + 11 * i), (188 - (i * 37) % 60, 44 + 11 * i)], (90, 90, 90), 3)
    with Tile('monitor', (5, 6, 8)) as t:
        t.fade(0, 0, 368, 200, (14, 16, 20), (5, 6, 8)); t.text(184, 104, '12:26', 58); t.text(352, 18, 'Friday', 11, grey, anchor='rm')
    with Tile('screen', (10, 14, 20)) as t:
        for y in range(0, 270 * K): k = y / (270 * K); g = max(0, 1 - abs(k - .55) * 2.4); t.d.line([(0, y), (512 * K, y)], (int(30 + 34 * k + 20 * g), int(34 + 52 * k + 40 * g), int(44 + 66 * k + 60 * g)))
        t.text(28, 18, '⌂', 20); t.text(72, 18, '↶', 20); t.text(256, 18, 'Home', 14); t.text(486, 18, '✎', 18); t.text(256, 124, '12:26', 60); t.text(256, 176, '2026/12/25  Friday', 19); t.box(0, 222, 150, 258, (16, 22, 30)); t.text(72, 240, 'Radio: FM 102.5', 14.5); t.box(152, 222, 190, 258, (20, 140, 200)); t.text(171, 240, '♫', 20)
        t.fade(0, 270, 512, 392, (22, 26, 32), (12, 15, 19))
        for i, s in enumerate(('Media', 'Climate', 'Monitor', 'Phone', 'Connect')):
            x = 51 + 102 * i; t.line([(x + 51, 278), (x + 51, 384)], (44, 50, 58), 1); t.text(x, 370, s, 12.5)
            if i == 0: t.box(x - 26, 300, x + 26, 344, (24, 110, 190), None, 1, 4); t.box(x - 22, 306, x + 30, 348, (60, 170, 235), None, 1, 4)
            if i == 1: t.disc(x, 322, 27, (40, 160, 225)); t.text(x, 322, '❄', 34)
            if i == 2: t.disc(x, 322, 27, (120, 126, 134)); t.disc(x, 322, 21, (26, 30, 40)); t.disc(x, 322, 11, (50, 90, 160)); t.disc(x - 5, 316, 4, white)
            if i == 3: t.text(x, 324, '✆', 50, (40, 170, 230))
            if i == 4: t.box(x - 24, 302, x + 8, 334, None, (60, 190, 235), 5); t.box(x - 6, 314, x + 26, 346, None, (120, 130, 140), 5)
    with Tile('keys', (17, 18, 20)) as t:
        for i, s in enumerate(('⌂', '★', 'SD')): t.box(16, 14 + 80 * i, 48, 86 + 80 * i, (24, 25, 28), (62, 65, 70), 1.2, 6); t.text(32, 50 + 80 * i, s, 20 if i < 2 else 11, grey, i == 2)
    with Tile('climate', (15, 16, 18)) as t:
        t.box(3, 3, 445, 127, (17, 18, 20), (66, 69, 74), 1.5, 9); t.box(138, 22, 310, 60, (8, 14, 16)); t.text(224, 42, '22.5 °C   AUTO', 15, (110, 190, 200))
        for i, s in enumerate(('❄', '⌂', '☼', '≋')): t.box(138 + 44 * i, 70, 178 + 44 * i, 110, (23, 24, 27), (58, 61, 66), 1, 4); t.text(158 + 44 * i, 90, s, 17)
        for x in (70, 378): t.ring(x, 66, 48, grey, 2, 140, 270); t.ring(x, 66, 48, red if x < 100 else grey, 2, 270, 400)
        for x, s in ((24, 'min'), (118, 'max'), (332, '0'), (424, '4')): t.text(x, 108, s, 9, grey)
    with Tile('recorder', (19, 20, 22)) as t:
        t.box(3, 3, 445, 127, (20, 21, 23), (52, 55, 60), 1.5, 5); t.box(34, 34, 180, 96, (28, 62, 40)); t.text(107, 65, '12:26', 26, (110, 210, 120)); t.text(262, 40, 'MDVR', 24, grey, True); t.text(262, 74, 'REC   GPS   NET', 10, grey); t.ring(402, 52, 20, grey, 3); t.disc(402, 52, 12, (44, 46, 50)); t.line([(34, 108), (330, 108)], (70, 73, 78), 2)
    with Tile('clock', (8, 6, 7)) as t: t.text(120, 42, '12:26', 44, (255, 40, 30), True)
    with Tile('blind_logo', (24, 24, 25)) as t:
        for r in (100, 76, 52): t.ring(132, 118, r, (140, 142, 144), 13, 198, 342)
        t.text(132, 142, 'YUTONG', 40, (140, 142, 144), True)
    with Tile('speaker', (122, 116, 104)) as t:
        for i in range(8):
            for j in range(8): t.disc(6 + 12 * i, 6 + 12 * j, 4, (30, 29, 27))

    glyph = {'abs': 'ABS', 'heatwin': '▤', 'fan': '✣', 'bell': '♨', 'engine': '⚙', 'horn': '♪', 'battery': '⊟', 'hazard': '△', 'washer': '☂', 'mirror': '↔', 'door1': 'STOP', 'door2': 'STOP', 'TV': 'TV', 'fuel': '≈', 'cruise': '◔', 'cruise+': '◔+', 'coil': '≋', 'bus': '▭', 'busopen': '⊞',
             'brake': '✺', 'lamp': '☼', 'key': '♦', 'lampnight': '☾', 'light': '☀', 'lightdown': '▽', 'open': '▷'}
    for i, name in enumerate(SWITCHES):
        n = name.strip('!'); ground = (200, 32, 28) if name[0] == '!' else (27, 28, 31)
        with Tile('switch_' + n, ground) as t:
            if n == 'outfire':
                t.box(2, 2, 54, 98, (14, 15, 17), (70, 73, 78), 1.2, 4); t.text(28, 12, 'FIRE EXT.', 7, white, True); t.disc(34, 30, 5, (50, 200, 70)); t.disc(16, 48, 6, (220, 50, 80)); t.line([(24, 24), (38, 38), (30, 48)], white, 1.5); t.box(12, 74, 44, 92, None, white, 1.5, 2); t.text(28, 83, 'ENG', 10, white, True); continue
            light = tuple(min(255, int(c * 1.5 + 14)) for c in ground); t.fade(0, 0, 56, 60, light, ground); t.text(28, 70, glyph[n], 10 if len(glyph[n]) > 2 else 15 if len(glyph[n]) == 2 else 26, white, len(glyph[n]) > 1)
            if n in ('key', 'fan'): t.box(26, 12, 30, 26, white, None, 1, 2)
    sheet.save(Path(__file__).parent / 'cab.png', optimize=True)


def wood():
    """wood.png: a tile of 1.2 x 1.2 m of the floor, six planks wide; the planks run upwards in the picture."""
    import numpy as np
    from PIL import Image
    n, rng = 768, np.random.default_rng(5); f = np.stack(np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n), 2)

    def cloud(wide, long, power=1.0):
        a = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * np.hypot(f[..., 0] / wide, f[..., 1] / long + 1e-9).clip(.2) ** -power * np.exp(-(f[..., 0] / (wide * 4)) ** 2 - (f[..., 1] / (long * 4)) ** 2)).real
        return a / a.std()
    out = np.zeros((n, n, 3)); y, x = np.mgrid[:n, :n]; grain, streak, slow = cloud(60, 2.5, .6), cloud(90, 5, .3), cloud(8, 1.2)
    for i in range(6):
        for j in range(2):
            top = (i * 0.37 + j * .5) % 1 * n; here = (x // (n // 6) == i) & (((y - top) % n) < n // 2); shift = int(rng.integers(n)); tone = 1 + .24 * (rng.random() - .5)
            g = np.roll(grain, shift, 0) * .11 + np.roll(streak, shift, 0) * .07 + np.roll(slow, shift, 0) * .10; out[here] = (np.array([88, 52, 33]) * tone * (1 + g)[..., None])[here]
            edge = np.minimum((y - top) % n, (-(y - top)) % n); out[(edge < 1.5) & (x // (n // 6) == i)] *= .45
    out[(x % (n // 6)) < 2] *= .42
    Image.fromarray(np.uint8(out.clip(0, 255))).save(Path(__file__).parent / 'wood.png', optimize=True)


if __name__ == '__main__':
    draw()
    wood()
