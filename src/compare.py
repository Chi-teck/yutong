"""Renders of the bus from the cameras of the photos, to compare with the pictures of the page by shoot.py.

python3 compare.py OUT_DIR [LS,RS,F,B,FR,FL,RR,RL] [parts]     draws the model with Blender
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


if __name__ == '__main__':
    out, *rest = sys.argv[1:]
    out = Path(out).resolve()
    names = rest[0] if rest else 'LS,RS,F,B,FR,FL,RR,RL'
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(['blender', '--background', '--factory-startup', '--python-exit-code', '1', '--python', HERE / 'bus.py', '--', 'render', out,
                    names, *rest[1:]], check=True, stdout=open(out / 'blender.log', 'w'), stderr=subprocess.STDOUT)
