"""Pictures of the finished page from the cameras of the photos, taken in Chrome with the network off.

python3 shoot.py OUT_DIR [LS,RS,F,B,FR,FL,RR,RL]     also prints console messages and the time to draw one frame
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import measure

HERE = Path(__file__).parent


def cli(*args):
    # One browser per process, so that several of these scripts can run at the same time
    said = subprocess.run(['playwright-cli', f'-s=yutong-{os.getpid()}', *map(str, args)], cwd=HERE.parent / 'build', check=True, capture_output=True, text=True).stdout
    if said.startswith('### Error'):                                             # it reports success all the same
        sys.exit(said)
    return said


def three(v):
    """Bus axes to the axes of the page."""
    return [float(v[0]), float(v[2]), -float(v[1])]


FRAME = '''(() => { const { renderer, draw } = view, gl = renderer.getContext(), pixel = new Uint8Array(4), times = [];
  for (let i = 0; i < 30; i++) { const t = performance.now(); draw(); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel); times.push(performance.now() - t); }
  const { calls, triangles } = renderer.info.render;
  return `${times.sort((a, b) => a - b)[15].toFixed(1)} ms a frame, ${calls} draw calls, ${triangles} triangles (shadows counted)`; })()'''


def open_page(page):
    cli('open', '--config', HERE / 'page/browser.json')
    cli('goto', Path(page).resolve().as_uri())
    # The canvas is window.view until the page puts its own object there
    cli('run-code', '''async page => {
        await page.waitForFunction(() => window.view.renderer || document.querySelector('#message[role=alert]'), null, { timeout: 120000 });
        const failed = await page.evaluate(() => document.querySelector('#message[role=alert]')?.textContent);
        if (failed) throw new Error(`The page is broken: ${failed}`); }''')


if __name__ == '__main__':
    out, *rest = sys.argv[1:]
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    photos = json.loads((HERE / 'photos.json').read_text())
    try:
        open_page(HERE.parent / 'dist/yutong.html')
        names = (rest[0] if rest else 'LS,RS,F,B,FR,FL,RR,RL').split(',')
        shots = []
        for name in names:
            p = photos[name]
            _, down, forward = measure.rotation(*p['yaw_pitch_roll'])
            shots.append({'path': str(out / f'page-{name}.png'), 'fov': 2 * math.degrees(math.atan(measure.H / 2 / p['focal_px'])),
                          'position': three(p['position']), 'up': three(-down), 'at': three([a + b for a, b in zip(p['position'], forward)])})
        # One call for all pictures: starting playwright-cli takes about a second each time
        cli('run-code', '''async page => {
            await page.screenshot({ path: %s });
            await page.setViewportSize({ width: %d, height: %d });
            await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));   // the page reacts to its new size
            for (const shot of %s) {
              await page.evaluate(({ fov, position, up, at }) => {
                const { renderer, camera, drawStill } = view;
                renderer.setAnimationLoop(null);
                document.getElementById('bottom').hidden = true;
                camera.fov = fov; camera.updateProjectionMatrix();
                camera.position.set(...position); camera.up.set(...up); camera.lookAt(...at);
                drawStill();
              }, shot);
              await page.screenshot({ path: shot.path });
            } }''' % (json.dumps(str(out / 'page.png')), measure.W, measure.H, json.dumps(shots)))
        print(cli('--raw', 'eval', FRAME).strip())
        print(cli('--raw', 'console').strip())
        print('Network:', cli('--raw', 'network').strip() or 'none')
    finally:
        cli('close')
