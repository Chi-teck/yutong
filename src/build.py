"""Builds ../dist/yutong.html: python3 build.py [page|light]

page    the bus is not modelled again, only the page is rebuilt, with the bus.glb of the last build
light   works out the light of the hangar again, with the shadow of the bus.blend of the last build: after changes in hangar.py or in the outline of the bus
"""
import base64
import gzip
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
WORK = HERE.parent / 'build'
OUT = HERE.parent / 'dist/yutong.html'
PACKAGES = HERE.parent / 'node_modules'


def blender(log, *args):
    log = WORK / log
    done = subprocess.run(['blender', '--background', *map(str, args)], stdout=log.open('w'), stderr=subprocess.STDOUT)
    if done.returncode:
        sys.exit(f'Blender failed, see {log}:\n' + '\n'.join(log.read_text().splitlines()[-15:]))


def light_picture(name, quality):
    """The light on the floor or on the walls, as hangar.py worked it out, as a picture."""
    light = np.load(WORK / f'{name}.npy')
    light = np.clip(light / 1.8, 0, 1)                                           # 1.8 is also in page/hangar.js
    grey = light.mean(-1, keepdims=True); light = grey + (light - grey) * np.clip(grey / .03, 0, 1)      # the picture format turns the darkest corners blue
    light = np.where(light <= .0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - .055) * 255
    Image.fromarray(np.uint8(light + np.random.default_rng(1).random(light.shape))).save(WORK / f'{name}.webp', quality=quality, method=6)


def detail_picture():
    """detail.webp: a tile of 4 x 4 m with the unevenness of concrete, in red the tone, in green the wear of paint, in blue the polish."""
    n, rng = 1024, np.random.default_rng(3)
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n)); f[0, 0] = 1

    def cloud(power, low, high):
        """Noise without a seam at the edges of the tile, with details between two sizes, given as waves in a tile."""
        a = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * f ** -power * (f > low) * np.exp(-(f / high) ** 2)).real
        return a / a.std()

    grains = np.clip(cloud(0, 90, 330) - 2.1, 0, 2)                              # small dark stones in the concrete
    tile = np.stack([.5 + .10 * cloud(1.5, 1, 400) + .05 * cloud(.3, 60, 400) - .35 * grains, .5 + .16 * cloud(1.1, 2, 400), .5 + .17 * cloud(1.6, 1, 60)], 2)
    Image.fromarray(np.uint8(np.clip(tile, 0, 1) * 255)).save(WORK / 'detail.webp', quality=85, method=6)


def rounded(glb):
    """The model with its points rounded to 1/8 mm and its normals to 1/2048: nobody sees it, but the page packs 4 MB smaller."""
    data = bytearray(Path(glb).read_bytes()); size = int.from_bytes(data[12:16], 'little'); info = json.loads(data[20:20 + size])
    for part in (part for mesh in info['meshes'] for part in mesh['primitives']):
        for name, steps in (('POSITION', 8192), ('NORMAL', 2048)):
            a = info['accessors'][part['attributes'][name]]; start = info['bufferViews'][a['bufferView']].get('byteOffset', 0) + a.get('byteOffset', 0)
            v = np.frombuffer(data, '<f4', 3 * a['count'], 28 + size + start); v[:] = np.round(v * steps) / steps
    return bytes(data)


def pack(glb, out=OUT):
    done = subprocess.run([PACKAGES / '.bin/esbuild', 'page/main.js', '--bundle', '--minify', '--format=iife', '--target=es2022', '--legal-comments=eof'],
                          cwd=HERE, stdout=subprocess.PIPE, text=True)
    if done.returncode:
        sys.exit('The page is not built, see the error above')
    script = f"/*\nthree.js\n\n{(PACKAGES / 'three/LICENSE').read_text()}*/\n{done.stdout}".replace('</script', '<\\/script')
    text = lambda data: base64.b64encode(data).decode()
    parts = {name: text(gzip.compress(data, 9, mtime=0)) for name, data in (('BUS', rounded(glb)), ('HANGAR', (WORK / 'hangar.bin').read_bytes()))}
    parts |= {name: 'data:image/webp;base64,' + text((folder / f'{name.lower()}.webp').read_bytes())
              for folder, names in ((WORK, ('FLOOR', 'WALLS', 'DETAIL')), (HERE, ('SURFACE', 'YARD'))) for name in names}
    page = (HERE / 'page/index.html').read_text()
    for name, content in {**parts, 'SCRIPT': script}.items():
        page = page.replace(f'/*{name}*/', content)                              # not a pattern: the script holds backslashes
    Path(out).write_text(page)
    links = {u for u in re.findall(r'(?:https?|wss?)://[^\s"\'`<>)\\]+', script + (HERE / 'page/index.html').read_text()) if not u.startswith('http://www.w3.org/')}
    print(f'{out}: {len(page) / 1e6:.1f} MB (' + ', '.join(f'{n.lower()} {len(c) / 1e6:.1f}' for n, c in {**parts, 'SCRIPT': script}.items()) + f'); links: {sorted(links) or "none"}')


if __name__ == '__main__':
    what = sys.argv[1:]
    if what not in ([], ['page'], ['light']):
        sys.exit(__doc__)
    if not PACKAGES.exists():
        sys.exit('The npm packages are missing, run "task install" first')
    WORK.mkdir(exist_ok=True); OUT.parent.mkdir(exist_ok=True)
    if what not in (['page'], ['light']):
        blender('blender.log', '--factory-startup', '--python-exit-code', '1', '--python', HERE / 'bus.py', '--', 'glb', WORK / 'bus.glb')
    light = WORK / 'floor.webp'                                                  # written last, so it is only there when all of the hangar is finished
    if what == ['light'] or not light.exists():
        light.unlink(missing_ok=True)
        blender('hangar.log', '--factory-startup', WORK / 'bus.blend', '--python-exit-code', '1', '--python', HERE / 'hangar.py', '--', WORK)
        light_picture('walls', 92); detail_picture(); light_picture('floor', 92)
    pack(WORK / 'bus.glb')
    if newer := [name for name in ('hangar.py', 'things.py', 'shapes.py') if (HERE / name).stat().st_mtime > light.stat().st_mtime]:
        print(f'The page still has the old hangar: {", ".join(newer)} changed after it was made. Run "task build:light" to make it again.')
