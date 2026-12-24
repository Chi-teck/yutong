"""Draws fabric.png, the cover of the driver's seat, a tile of 0.36 x 0.36 m, and seat.png, that of the passengers' seats, a tile of 0.18 x 0.18 m; the lines run upwards in the pictures.
Run: python3 fabric.py"""
from pathlib import Path

import numpy as np

TILE = 0.36                          # metres
SEAT_TILE = 0.18
N, K = 512, 3                        # pixels of the tile; it is drawn K times as large


def draw():
    from PIL import Image
    n = N * K; mm = n / (TILE * 1000); y, x = (g / mm for g in np.mgrid[:n, :n].astype('f4')); size = TILE * 1000; turn = 2 * np.pi * y / size
    fine = (np.indices((n, n)).sum(0) // K % 4 < 2) ^ (np.indices((n, n))[1] // K % 4 < 2); out = np.where(fine[..., None], np.array([42, 39, 37.]), np.array([31, 29, 28.]))      # woven ground

    def line(at, half, colour, tick, share, slant=0.0, strength=1.0):
        """A stitched line around x = at(y), half its width wide (both in mm); tick: distance of the stitches, share: how much of it is thread."""
        nonlocal out
        d = (x - at + size / 2) % size - size / 2; k = np.clip((half - np.abs(d)) * mm / K + .5, 0, 1) * (((y + slant * d) % tick) < share * tick); out = out + (np.array(colour) - out) * (k * strength)[..., None]
    wave = lambda phase, a=1.0, b=.22: a * (np.sin(2 * turn + phase) + b * np.sin(4 * turn + 2 * phase + .6))
    for i in range(4):                                                                       # grey lines below the orange ones
        line(90 * i + 48 + 26 * wave(1.1 + 2.6 * i), 5.2, (84, 80, 78), 2.4, .5, .3); line(90 * i + 20 + 34 * wave(2.7 + 1.9 * i, 1, .1), .9, (92, 88, 85), 2.6, .6)
    for i in range(4):
        phase = np.pi * i; line(90 * i + 62 + 30 * wave(phase + 2.0, 1, .15), .95, (176, 106, 38), 2.9, .66); line(90 * i + 30 + 24 * wave(phase + 4.2, 1, .3), .8, (150, 92, 38), 2.9, .6)
        middle = wave(phase); slope = np.gradient(middle, axis=0); thick = np.clip(slope / np.abs(slope).max(), -.35, 1)      # broad where the line climbs to one side, as in the photos
        line(90 * i + 45 + 31 * middle, 2.4 + 2.3 * thick, (214, 134, 44), 4.4, .60, .75 * np.sign(1.0))
    small = out.reshape(N, K, N, K, 3).mean((1, 3))
    Image.fromarray(np.uint8(small.clip(0, 255))).quantize(48, Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert('RGB').save(Path(__file__).parent / 'fabric.png', optimize=True)


def draw_seat():
    """Short blue lines on a black weave."""
    from PIL import Image
    n = 320; mm = n / (SEAT_TILE * 1000); a, b = np.indices((n, n)); rng = np.random.default_rng(5); fine = (a % 4 < 2) ^ (b % 4 < 2); out = np.where(fine[..., None], np.array([44, 45, 48.]), np.array([33, 34, 37.]))
    for i in range(30):                                                                      # columns 6 mm apart
        x = 6 * i + 3 + rng.uniform(-.8, .8); y = rng.uniform(0, 30)
        while y < 172:
            long = rng.uniform(8, 21); k = np.clip((.80 - np.abs(b / mm - x)) * mm + .5, 0, 1) * ((a / mm > y) & (a / mm < min(y + long, 178))) * (.72 + .28 * (a % 6 < 4)); colour = np.array([30, 128, 214.]) if rng.random() < .7 else np.array([40, 92, 200.])
            out += (colour - out) * k[..., None]; y += long + rng.uniform(14, 58)
    Image.fromarray(np.uint8(out.clip(0, 255))).quantize(48, Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert('RGB').save(Path(__file__).parent / 'seat.png', optimize=True)


if __name__ == '__main__':
    draw()
    draw_seat()
