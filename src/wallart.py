"""Two pictures for the hangar, made once from three CC0 photos of polyhaven.com: python3 wallart.py SOURCE_DIR
They are derelict_airfield_02 (Alexander Scholten), painted_concrete_02 (Rob Tuytel) and scuffed_cement (Dario Barresi, Dimitrios Savva).
SOURCE_DIR holds the first one as yard.hdr, and in maps/ the pictures of the other two, named as below.

surface.webp a tile that repeats without a seam: in red the tone of painted concrete, in green its relief, in blue scuffs and smears
yard.webp    what is behind the panes: a panorama from LOW to HIGH degrees above the horizon, soft, as it is out of focus
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
LOW, HIGH, BRIGHTEST = -20, 50, 4.0        # also in page/hangar.js
TILE = 1024


def blurred(a, across, down=None):
    """Gaussian blur of an array that repeats at its edges, sizes in pixels."""
    fy, fx = np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing='ij')
    soft = np.exp(-2 * np.pi ** 2 * ((fx * across) ** 2 + (fy * (across if down is None else down)) ** 2))
    return np.fft.ifft2(np.fft.fft2(a, axes=(0, 1)) * (soft if a.ndim == 2 else soft[..., None]), axes=(0, 1)).real


def channel(path, wide, strength):
    """Grey picture around 0.5 without its large light and dark areas, which would show as a repeating pattern."""
    a = np.asarray(Image.open(path).convert('F').resize((TILE, TILE), Image.LANCZOS), float)
    a = a - .75 * blurred(a, wide)
    return np.clip(.5 + strength * (a - a.mean()) / a.std(), 0, 1)


def hdr(path):
    """Radiance .hdr file as an array."""
    data = Path(path).read_bytes(); start = data.index(b'\n\n') + 2; end = data.index(b'\n', start)
    h, w = (int(x) for x in data[start:end].split()[1::2]); raw = np.frombuffer(data, 'u1', offset=end + 1); out = np.empty((h, 4, w), 'u1'); at = 0
    for y in range(h):
        at += 4
        for c in range(4):
            x = 0
            while x < w:
                n = int(raw[at])
                if n > 128:
                    out[y, c, x:x + n - 128] = raw[at + 1]; x += n - 128; at += 2
                else:
                    out[y, c, x:x + n] = raw[at + 1:at + 1 + n]; x += n; at += n + 1
    return out[:, :3].transpose(0, 2, 1) * np.exp2(out[:, 3].astype(float) - 136)[..., None]


if __name__ == '__main__':
    source = Path(sys.argv[1])
    tile = np.stack([channel(source / 'maps/painted_concrete_02-Diffuse.jpg', 90, .15), channel(source / 'maps/painted_concrete_02-Displacement.jpg', 60, .15),
                     channel(source / 'maps/scuffed_cement-Rough.jpg', 90, .16)], 2)
    Image.fromarray(np.uint8(tile * 255)).save(HERE / 'surface.webp', quality=82, method=6)
    yard = hdr(source / 'yard.hdr'); h, w = yard.shape[:2]
    yard = np.minimum(yard, np.percentile(yard, 99)); yard = blurred(yard, w / 360 * .42)
    yard = yard[round(h * (90 - HIGH) / 180):round(h * (90 - LOW) / 180)]
    grey = yard.mean(2, keepdims=True); yard = np.maximum(grey + (yard - grey) * .42, 1e-4)      # paler, as seen from a lit room
    yard = (yard / np.median(yard[:len(yard) // 2])) ** .56 * 2.7; yard = np.where(yard > 2, 2 + (yard - 2) * 1.7, yard); yard = np.maximum(yard, .25)                                # the sky about twice as bright as a white wall
    yard = yard * (.93, 1, 1.04)                                                                # cooler than the lamps in the hangar
    out = np.clip(yard / BRIGHTEST, 0, 1) ** (1 / 2.2) * 255
    Image.fromarray(np.uint8(out)).resize((2048, 2048 * out.shape[0] // out.shape[1]), Image.LANCZOS).save(HERE / 'yard.webp', quality=80, method=6)
