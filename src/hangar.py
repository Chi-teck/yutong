"""The hangar and its light, worked out once and stored with the page. Started by "build.py light", not by hand.

blender --background BUS.blend --python hangar.py -- OUT_DIR

Nothing in the hangar moves, so Cycles works out the light in advance, with the bus standing inside:
hangar.bin   every point of the hangar with its colour, its surface and the light that falls on it, see write()
floor.npy    light that falls on the floor, with the shadow of the bus; 1 is a white sheet that looks white
walls.npy    the same for the four walls, one above the other, see light_on_walls()
Everything is made of patches (shapes.py) that keep their own points, so colours have sharp borders. Flat parts of a wall take their light
from the picture of that wall, everything else has it stored at its points. The things at the walls are made in things.py; at_walls in build() says where they stand. Bus axes, metres.
"""
import sys
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE)]
sys.dont_write_bytecode = True
from mathutils.kdtree import KDTree

import things
from shapes import GLOW, KINDS, add, beam, block, face, grid, lathe, linear, look, patches, placed, rbox, surface, text

LENGTH, WIDTH = 24.0, 19.0             # half sizes; page/hangar.js has the same numbers
EAVES, RIDGE, CHORD = 11.0, 12.6, 10.0 # height of the roof at the walls and in the middle, lower edge of the trusses
BAY = 6.0                              # between two columns along the hangar
END_BAY = 2 * WIDTH / 6                # the same along the end walls
FLOOR_ALBEDO = 0.34
BAND = 2.2                             # height of the dark band on the walls
PIXELS = 32                            # of the floor picture for a metre
WALL_PIXELS = 48                       # the same for the walls
WALL_HEIGHTS = (11.25, 11.25, 12.75, 12.75)     # of the four walls in their picture: left, right, front, back; also in page/hangar.js

rng = np.random.default_rng(7)


# ---- the four walls. A wall works in (u along the wall, d into the hangar, z)

class Wall:
    def __init__(self, axis, sign, number):
        self.axis, self.sign, self.number, self.doors = axis, sign, number, []        # doors: their middles along the wall

    def at(self, u, d, z):
        return (u, self.sign * (WIDTH - d), z) if self.axis == 'y' else (self.sign * (LENGTH - d), u, z)

    def flat(self, u0, u1, z0, z1, d, colour, step=.6, **k):
        p = np.array(self.at(u0, d, z0)); face(p, np.array(self.at(u1, d, z0)) - p, np.array(self.at(u0, d, z1)) - p, colour, step, towards=(0, 0, 5), **k)

    def sheet(self, u0, u1, line, colour, shade=1.0, turned=False):
        """A folded sheet that takes its light from the picture of the wall: line is a list of (height, depth) from the bottom up, or from left to right if turned.
        Pieces that lie deeper or at an angle are only shown: they are too small for the light calculation, which gets a flat sheet behind them."""
        across = np.array([u0, u1]); front = max(d for _, d in line)
        for (a, d0), (b, d1) in zip(line, line[1:]):
            deep = d0 != d1 or d0 < front - 1e-6
            P = [[self.at(u, d, z) if not turned else self.at(z, d, u) for u in across] for z, d in ((a, d0), (b, d1))]
            with surface(wall=self.number, scene='page' if deep else 'both'):
                grid(P, colour, towards=(np.array(P).mean((0, 1)) + np.subtract(self.at(0, 1, 0), self.at(0, 0, 0))), shade=shade * (.45 if d0 == d1 and deep else .8 if deep else 1))
        ends = (line[0][0], line[-1][0]); low = min(d for _, d in line)
        if low < front - 1e-6:
            with surface(wall=self.number, scene='light'):
                self.flat(*((u0, u1) if not turned else ends), *(ends if not turned else (u0, u1)), low - .001, colour, 9)

    def block(self, u, d, z, colour, step=1.0, skip=''):
        a, b = self.at(u[0], d[0], z[0]), self.at(u[1], d[1], z[1]); block(*zip(a, b), colour, step, skip)

    def panels(self, u0, u1, z0, z1):
        """Sandwich panels, one metre high, with a groove between them, above a dark painted concrete base with a steel edge and a kerb."""
        if z0 < BAND:
            with surface(kind='plinth'):
                cuts = [c for c in np.arange(-24 + 1.5, 24, 3) if u0 + .3 < c < u1 - .3]; ends = [u0, *cuts, u1]
                for i, (a, b) in enumerate(zip(ends, ends[1:])):
                    line = ([(a, .012), (a + .008, .03)] if i else [(a, .03)]) + ([(b - .008, .03), (b, .012)] if i < len(cuts) else [(b, .03)])
                    self.sheet(z0, BAND, line, 'plinth', rng.uniform(.95, 1.04), turned=True)
                ends = [u0, *(e for u in self.doors if u0 < u < u1 for e in (u - .56, u + .56)), u1]
                for a, b in zip(ends[::2], ends[1::2]):
                    self.block((a, b), (.03, .06), (0, .11), 'kerb', .8, '-z')
            with surface(kind='steel'):
                self.block((u0, u1), (.0, .055), (BAND, BAND + .035), 'edge', .8)
            z0 = BAND + .03
        with surface(kind='sheet'):
            for z in np.arange(np.floor(z0 + 1e-6), z1 - 1e-6):
                a, b = max(z, z0), min(z + 1, z1)
                low = [(z, -.012), (z + .003, -.012), (z + .013, 0)] if z >= z0 else [(a, 0)]
                high = [(z + .987, 0), (z + .997, -.012), (z + 1, -.012)] if z + 1 <= z1 else [(b, 0)]
                self.sheet(u0, u1, low + high, 'wall', rng.uniform(.955, 1.0))

    def window(self, u0, u1, z0, z1, d, across, up, kind='window', bar=.07, front=.05):
        """Panes with the yard behind them, in a dark frame with black seals."""
        us, zs = np.linspace(u0, u1, across + 1), np.linspace(z0, z1, up + 1)
        for a, b in zip(us, us[1:]):
            for c, e in zip(zs, zs[1:]):
                with surface(kind='pane'):
                    self.flat(a, b, c, e, d, 'white', 9, glow=kind, shade=rng.uniform(.95, 1.0))
                with surface(kind='rubber'):
                    h = bar / 2
                    for q in ((a + h, a + h + .009, c + h, e - h), (b - h - .009, b - h, c + h, e - h), (a + h, b - h, c + h, c + h + .009), (a + h, b - h, e - h - .009, e - h)):
                        self.flat(*q, d + .008, 'black', 9)
        with surface(kind='steel'):
            for u in us:
                self.block((u - bar / 2, u + bar / 2), (d - .02, front), (z0 - bar / 2, z1 + bar / 2), 'frame', .4)
            for z in zs:
                self.block((u0, u1), (d - .02, front - .004), (z - bar / 2, z + bar / 2), 'frame', .4)

    def recess(self, u0, u1, z0, z1, deep):
        """The sides of an opening in the wall, and a sill of folded sheet."""
        for u, turn in ((u0, 1), (u1, -1)):
            grid([[self.at(u, d, z) for z in np.linspace(z0, z1, 5)] for d in (-deep, 0)], 'wall', towards=self.at(u + turn, 0, (z0 + z1) / 2))
        grid([[self.at(u, d, z1) for u in np.linspace(u0, u1, 9)] for d in (-deep, 0)], 'wall', towards=self.at((u0 + u1) / 2, 0, z0))
        with surface(kind='steel'):
            self.block((u0 - .04, u1 + .04), (-deep, .045), (z0 - .03, z0), 'cabinet', .6)

    def lathe(self, profile, u, d, z, colour, **k):
        """A round body lying along the wall."""
        lathe(profile, self.at(u, d, z), colour, 'x' if self.axis == 'y' else 'y', **k)

    def knob(self, profile, u, d, z, colour, **k):
        """A round body that sticks out of the wall."""
        lathe([(r, -self.sign * h) for r, h in profile], self.at(u, d, z), colour, self.axis, **k)

    def gate(self, u, number, half=2.3, high=5.0):
        """A sectional gate seen from inside: steel sections with ribs, four glazed rows, hinges, rollers in rails, the shaft with its springs, a motor and its control box; two bollards and a sign."""
        part = high / 8; back = -.06
        for i in range(8):
            z = i * part
            if 2 <= i <= 5:
                continue
            line = [(z, back - .016), (z + .004, back - .016), (z + .014, back)]
            for k in (.25, .5, .75):                                    # three shallow ribs
                m = z + part * k; line += [(m - .014, back), (m - .007, back - .007), (m + .007, back - .007), (m + .014, back)]
            line += [(z + part - .014, back), (z + part - .004, back - .016), (z + part, back - .016)]
            with surface(kind='gate'):
                self.sheet(u - half, u + half, line, 'gate', rng.uniform(.96, 1))
                for a in (-half + .03, -half / 2, 0, half / 2, half - .03):       # upright strips that carry the hinges
                    self.block((u + a - .03, u + a + .03), (back - .01, back + .004), (z + (.056 if i else .046), z + part - .056 * (i < 7)), 'gate', .15, '-z+z')
        self.window(u - half, u + half, 2 * part, 6 * part, back - .03, 4, 4, front=back + .012)
        with surface(kind='metal'):
            for i in range(1, 8):
                for a in (-half + .035, -half / 2, 0, half / 2, half - .035):
                    z = i * part
                    self.block((u + a - .028, u + a + .028), (back, back + .017), (z - .055, z + .055), 'zinc', 9); self.lathe([(.011, -.034), (.011, .034)], u + a, back + .022, z, 'zinc', around=8)
            for s in (-1, 1):
                self.block((u + s * (half + .015), u + s * (half + .024)), (.03, .095), (.04, high + .25), 'zinc', .5)        # a rail: a channel open towards the gate
                self.block((u + s * (half - .012), u + s * (half + .024)), (.095, .099), (.04, high + .25), 'zinc', .5)
                for i in range(9):
                    z = min(max(i * part, .07), high - .05)
                    self.block((u + s * (half - .11), u + s * (half - .02)), (back + .004, .052), (z - .035, z - .030), 'zinc', 9); self.lathe([(0, -.012), (.021, -.012), (.021, .012), (0, .012)], u + s * (half + .0), .058, z - .02, 'white', around=10)
        with surface(kind='rubber'):
            self.block((u - half, u + half), (back - .02, back + .012), (0, .045), 'black', .8, '-z')
        with surface(kind='steel'):
            for s in (-1, 1):
                self.block((u + s * half, u + s * (half + .16)), (-.1, .03), (0, high + .1), 'frame', .4, skip='-z')
            self.block((u - half - .16, u + half + .16), (-.1, .05), (high, high + .22), 'frame', .5)
            self.block((u - .30, u - .12), (back, back + .012), (.98, 1.10), 'black', 9); self.block((u - .27, u - .15), (back + .012, back + .034), (1.03, 1.05), 'zinc', 9)      # handle
        # the shaft with two springs, on three plates, and the drums of the ropes that lift the gate
        z, d = high + .40, .16
        with surface(kind='metal'):
            self.lathe([(.0127, -half - .14), (.0127, half + .24)], u, d, z, 'zinc', around=8, length_step=.6)
            for a in (-half - .10, 0, half + .10):
                self.block((u + a - .004, u + a + .004), (.0, d + .05), (z - .07, z + .07), 'zinc', 9)
            for s in (-1, 1):
                self.lathe([(.013, -.05), (.075, -.05), (.06, -.04), (.06, .04), (.075, .05), (.013, .05)], u + s * (half - .02), d, z, 'zinc', around=18)
                self.lathe([(.013, -.03), (.052, -.03), (.052, .03), (.013, .03)], u + s * 1.62, d, z, 'black', around=14); self.lathe([(.013, -.03), (.052, -.03), (.052, .03), (.013, .03)], u + s * .10, d, z, 'black', around=14)
                self.block((u + s * (half - .055) - .002, u + s * (half - .055) + .002), (.062, .066), (.1, z), 'zinc', 1.2)
        with surface(kind='spring'):
            for s in (-1, 1):
                self.lathe([(.047, -.74), (.047, .74)], u + s * .86, d, z, 'edge', around=14, length_step=.4)
            for s in (-1, 1):
                for i in range(9):
                    self.block((u + s * (half + .02), u + s * (half + .075)), (.03, .036), (i * part + .22, i * part + .26), 'cabinet', 9)      # brackets of the rails
        for s in (-1, 1):
            with self.place(u + s * (half + .42), .72):
                things.bollard()
        with self.place(u + half + .315):                               # motor and control box
            with surface(kind='paint'):
                rbox((-.10, .10), (0, .28), (z - .17, z + .19), 'cabinet', .012, .2); rbox((-.103, .103), (.03, .25), (z - .02, z), 'edge', .002)
            things.control_box()
        self.sign_plate(u, 6.02, number)

    def sign_plate(self, u, z, number, w=.92, h=.27):
        """A thin plate with round corners, a dark line around the text and four screws."""
        turn = -self.sign if self.axis == 'x' else self.sign; place = lambda d: lambda a, b: self.at(u + turn * a, d, z + b)
        t = np.linspace(0, np.pi / 2, 7)

        def outline(w, h, r):
            return np.concatenate([np.stack([sx * (w - r) + r * np.cos(t + q), sy * (h - r) + r * np.sin(t + q)], 1) for sx, sy, q in ((1, 1, 0), (-1, 1, np.pi / 2), (-1, -1, np.pi), (1, -1, 3 * np.pi / 2))])

        def ring(outer, inner, d0, d1, colour):
            a, b = ([place(d)(*q) for q in np.concatenate([line, line[:1]])] for line, d in ((outer, d0), (inner, d1)))
            for i in range(len(a) - 1):
                grid([a[i:i + 2], b[i:i + 2]], colour, away=place(-.02)(0, 0))
        edge = outline(w, h, .05)
        P = np.array([place(.03)(0, 0)] + [place(.03)(*q) for q in edge]); calmer = P[0] + (P - P[0]) * .7; n = np.subtract(self.at(0, 1, 0), self.at(0, 0, 0)); k = len(edge)
        add(P, calmer + n * .006, np.tile(n, (k + 1, 1)), [(0, 1 + i, 1 + (i + 1) % k) for i in range(k)], linear('white'), calm=True)
        ring(edge, edge, .03, .012, 'white'); ring(outline(w - .035, h - .035, .03), outline(w - .049, h - .049, .02), .0312, .0312, 'frame')
        text(f'BAY {number}', .50, place(.0315), 'frame')
        for a in (-1, 1):
            for b in (-1, 1):
                self.knob([(.008, 0), (.006, .004), (0, .005)], u + a * (w - .018), .03, z + b * (h - .018), 'zinc', around=8)

    def place(self, u, d=0):
        """What is made inside stands at this wall, in the axes of things.py: x to the right for the viewer, y out of the wall, z up."""
        out, right = np.subtract(self.at(0, 1, 0), self.at(0, 0, 0)), np.subtract(self.at(1, 0, 0), self.at(0, 0, 0)) * (self.sign if self.axis == 'y' else -self.sign)
        return placed(self.at(u, .03 + d, 0), axes=np.stack([right, out, (0, 0, 1)]))

    def column(self, u, high):
        """A steel beam with an H section, screwed to the floor, with a striped guard."""
        with surface(kind='steel'):
            self.block((u - .009, u + .009), (.0, .36), (0, high), 'steel', .35, '-z+z')
            self.block((u - .15, u + .15), (.0, .022), (0, high), 'steel', .35, '-z+z')
            for z in ((0, 1.2), (1.2, high)):                           # what the guard hides is dark, and must not darken the part above
                self.block((u - .15, u + .15), (.358, .38), z, 'steel', .35, '-z+z')
            for a, d, inset in ((.15, (.0, .06), .03), (.23, (.06, .47), .01)):      # the plate, narrower between the kerbs; its light is measured beside the bolts
                rbox(*zip(self.at(u - a, d[0], 0), self.at(u + a, d[1], .025)), 'steel', .002, skip='-z', inset=inset)
        with surface(kind='metal'):
            for a in (-.19, .19):
                for d in (.09, .425):
                    x, y, _ = self.at(u + a, d, 0); lathe([(.022, .025), (.022, .028), (.019, .028), (.019, .046), (.011, .046), (.011, .065), (0, .065)], (x, y, 0), 'zinc', around=6)
        with surface(kind='hazard'):
            self.block((u - .158, u + .158), (.33, .387), (.025, 1.2), 'yellow', .2, skip='-z')


def side(wall, first):
    edges = np.arange(-LENGTH, LENGTH + .1, BAY); gates = (1, 3, 4, 6); number = first
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        u = (a + b) / 2; a, b = a + .15 * (i > 0), b - .15 * (i < 7)
        if i in gates:
            for s, e in ((a, u - 2.46), (u + 2.46, b)):
                wall.panels(s, e, 0, 5)
            wall.panels(a, b, 5, 7); wall.gate(u, number); number += 1
        else:
            wall.panels(a, b, 0, 7)
        wall.window(u - 2.5, u + 2.5, 7.1, 8.7, -.13, 5, 2, 'sky', .06, -.07); wall.recess(u - 2.5, u + 2.5, 7.1, 8.7, .15); wall.panels(a, b, 8.8, EAVES + .25)
        for s, e in ((a, u - 2.5), (u + 2.5, b)):
            wall.panels(s, e, 7, 8.8)
        with surface(kind='sheet'):
            wall.sheet(u - 2.5, u + 2.5, [(7.0, 0), (7.1, 0)], 'wall'); wall.sheet(u - 2.5, u + 2.5, [(8.7, 0), (8.8, 0)], 'wall')
    for u in edges[1:-1]:
        wall.column(u, EAVES + .1)


def end(wall, first):
    edges = np.linspace(-WIDTH, WIDTH, 7); number = first
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        u = (a + b) / 2; a, b = a + .15 * (i > 0), b - .15 * (i < 5)
        if i in (1, 4):
            for s, e in ((a, u - 2.46), (u + 2.46, b)):
                wall.panels(s, e, 0, 5)
            wall.panels(a, b, 5, 11); wall.gate(u, number); number += 1
        else:
            wall.panels(a, b, 0, 11)
    for a, b in ((-WIDTH, 0), (0, WIDTH)):                                  # the gable
        u = np.linspace(a, b, 24); top = RIDGE - (RIDGE - EAVES) * np.abs(u) / WIDTH + .15
        with surface(kind='sheet', wall=wall.number):
            grid([[wall.at(q, 0, 11 - .002) for q in u], [wall.at(q, 0, z) for q, z in zip(u, top)]], 'wall', towards=(0, 0, 11))
    for u in edges[1:-1]:
        wall.column(u, RIDGE - (RIDGE - EAVES) * abs(u) / WIDTH)


def roof():
    height = lambda y: RIDGE - (RIDGE - EAVES) * abs(y) / WIDTH
    for sign in (-1, 1):
        light = ((3.0, 8.4), (9.8, 15.2)); pieces = lambda a, b: sign * np.linspace(a, b, max(2, round((b - a) / 1.1) + 1))
        profile = [(0, 0), (.22, 0), (.27, .10), (.45, .10), (.5, 0)]                    # one wave of the metal sheet
        for x in np.arange(-LENGTH - .25, LENGTH, .5):                                   # the first and the last wave are half outside
            clear = abs((x + .25) % BAY - BAY / 2) < .6                                  # strips of daylight, 1.5 m wide: clear sheets with the same waves
            for (a, h0), (b, h1) in zip(profile, profile[1:]):
                for (y0, y1), day in [((0, 3.0), 0), (light[0], clear), ((8.4, 9.8), 0), (light[1], clear), ((15.2, WIDTH), 0)]:
                    y = pieces(y0, y1); P = [[(x + a, p, height(p) + h0) for p in y], [(x + b, p, height(p) + h1) for p in y]]
                    grid(P, 'white' if day else 'deck', towards=(x, y.mean(), 0), glow='sky' if day else None, shade=(.80 if h0 != h1 else 1) if day else 1, calm=not day)
    look['kind'] = 'steel'
    for y in np.arange(-WIDTH + 1.9, WIDTH - 1, 1.9):                                    # purlins
        z = height(y); block((-LENGTH, LENGTH), (y - .04, y + .04), (z - .20, z - .02), 'truss', 1.5, '+z')
    for x in np.arange(-LENGTH + BAY, LENGTH - 1, BAY):                                  # trusses
        nodes = np.linspace(-WIDTH, WIDTH, 21); top = lambda y: height(y) - .27
        beam((x, -WIDTH, CHORD), (x, WIDTH, CHORD), .15, 'truss', 1.0)
        for s in (-1, 1):
            beam((x, 0, top(0)), (x, s * WIDTH, top(WIDTH)), .15, 'truss', 1.0)
        for i, (a, b) in enumerate(zip(nodes, nodes[1:])):
            beam((x, a, CHORD), (x, a, top(a)), .08, 'truss')
            beam((x, a, CHORD if i % 2 else top(a)), (x, b, top(b) if i % 2 else CHORD), .08, 'truss')
    look['kind'] = 'plain'


def ceiling_things():
    for y in (-12.6, -5.2, 5.2, 12.6):                                                   # rows of lamps
        for x in np.arange(-21, 21.1, 3):
            block((x - 1.42, x + 1.42), (y - .17, y + .17), (9.72, 9.80), 'white', skip='-z')
            grid([[(x + a, y + b, 9.72) for b in (-.17, -.125)] for a in np.linspace(-1.42, 1.42, 4)], 'white', towards=(x, y, 0)); grid([[(x + a, y + b, 9.72) for b in (.125, .17)] for a in np.linspace(-1.42, 1.42, 4)], 'white', towards=(x, y, 0))
            grid([[(x + a, y + b, 9.721) for b in (-.125, .125)] for a in np.linspace(-1.42, 1.42, 4)], 'white', towards=(x, y, 0), glow='lamp')
        block((-22.6, 22.6), (y - .02, y + .02), (9.86, 9.90), 'metal', 1.5)
    for s in (-1, 1):                                                                    # air ducts, pipes along the walls
        y = s * 16.4
        with surface(kind='metal'):
            for x in np.arange(-22.5, 22.4, 1.5):
                lathe([(.42, 0), (.42, 1.46)], (x, y, 9.35), 'duct', 'x', 22, .75, calm=True); lathe([(.42, 1.46), (.445, 1.465), (.445, 1.495), (.42, 1.5)], (x, y, 9.35), 'metal', 'x', 22)
        for x in (-22.5, 22.5):
            lathe([(0, 0), (.42, 0)], (x, y, 9.35), 'duct', 'x', 22)
        for x in np.arange(-19.5, 20, 6):
            block((x - .3, x + .3), (y - s * .25, y - s * .47), (9.0, 9.2), 'frame', .4)
        lathe([(.055, -23.5), (.055, 23.5)], (0, s * (WIDTH - .55), 6.75), 'pipe_red', 'x', 10, 1); lathe([(.03, -23.5), (.03, 23.5)], (0, s * (WIDTH - .5), 6.55), 'pipe_grey', 'x', 8, 1)
        with surface(kind='metal'):                                     # a tray for cables, on brackets at the columns
            block((-23.5, 23.5), (s * (WIDTH - .62), s * (WIDTH - .39)), (6.92, 6.98), 'zinc', 1.0)


def build():
    left, right, front, back = Wall('y', 1, 1), Wall('y', -1, 2), Wall('x', 1, 3), Wall('x', -1, 4)
    roof(); ceiling_things()
    for x, y, yaw in ((9.2, 6.8, 12), (9.9, 7.3, -25), (-9.6, -7.2, 40), (-10.4, 6.6, 5)):
        with placed((x, y, 0), (0, 0, yaw)):
            things.cone()
    red, blue, grey = 'cabinet_red', 'cabinet_blue', 'cabinet'; six = [1.5, 1.5, 1, 1, .7, .7]; seven = [2, 1.5, 1.5, 1, 1, .7, .7]
    roof_at = lambda y: RIDGE - (RIDGE - EAVES) * abs(y) / WIDTH + .1
    at_walls = {
        left: [(-22.0, things.tyre_rack, 6), (-19.65, things.drums, ['drum_blue', 'drum_blue', 'drum_green']), (-10.35, things.bench, 2.4, 2, 2), (-8.35, things.cabinet, .72, .98, red, six), (-7.4, things.cabinet, .72, .98, red, seven, 0, .42), (-6.48, things.extinguisher),
               (6.42, things.extinguisher), (7.30, things.cabinet, 1.15, .98, blue, six, .34), (9.05, things.bench, 2.0, 1, 1), (10.85, things.goods, 0), (18.42, things.extinguisher), (19.25, things.switchboard, 0), (20.9, things.drums, ['drum_green', 'drum_blue'], 0), (22.3, things.hose)],
        right: [(-20.9, things.bench, 2.6, 0, 3), (-19.0, things.cabinet, .72, .98, red, seven), (-11.57, things.extinguisher), (-10.25, things.tyre_rack, 5, 4), (-8.5, things.cabinet, 1.0, .98, blue, six, .32), (-7.2, things.hose, 'cabinet_red'),
                (7.55, things.goods, 1), (9.05, things.goods, 2), (10.75, things.tyre_rack, 5), (18.6, things.extinguisher), (20.8, things.switchboard, 0), (22.2, things.goods, 3)],
        front: [(-15.8, things.goods, 1), (-4.3, things.cabinet, .72, .98, red, seven, 0, .42), (-3.0, things.extinguisher, 1), (-1.6, things.door), (2.95, things.switchboard, 1, roof_at(3)), (4.95, things.bench, 2.0, 3, 0), (15.7, things.tyre_rack, 6, 5), (17.75, things.tyre_stack, 3)],
        back: [(-17.2, things.tyre_rack, 6), (-15.3, things.tyre_stack, 4), (-5.1, things.bench, 2.0, 0, 0), (-3.2, things.switchboard, 0, roof_at(3)), (1.6, things.door), (3.0, things.extinguisher), (4.95, things.cabinet, .72, .98, red, seven, 0, .42), (15.2, things.goods, 2), (17.0, things.goods, 0)]}      # behind the bus in the first view: the red cabinet
    for wall, first in ((left, 1), (right, 5), (front, 9), (back, 11)):
        wall.doors = [u for u, thing, *_ in at_walls[wall] if thing is things.door]
        with surface(group=wall.number):
            (side if wall.axis == 'y' else end)(wall, first)
            for u, thing, *a in at_walls[wall]:
                with wall.place(u):
                    thing(*a)


# ---- light

def material(name, colour=None, glow=None, pale=False):
    """pale: white for the camera, so that a picture shows only the light, while the light in the hangar still meets the real colour."""
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); out = t.nodes.new('ShaderNodeOutputMaterial')
    if glow is not None:
        n = t.nodes.new('ShaderNodeEmission'); n.inputs[0].default_value = (*glow, 1)
    else:
        n = t.nodes.new('ShaderNodeBsdfDiffuse')
        if colour is None:
            a = t.nodes.new('ShaderNodeVertexColor'); a.layer_name = 'colour'; source = a.outputs[0]
            if pale:
                ray, mix = t.nodes.new('ShaderNodeLightPath'), t.nodes.new('ShaderNodeMixRGB'); mix.inputs[2].default_value = (1, 1, 1, 1)
                t.links.new(ray.outputs['Is Camera Ray'], mix.inputs[0]); t.links.new(source, mix.inputs[1]); source = mix.outputs[0]
            t.links.new(source, n.inputs[0])
        else:
            n.inputs[0].default_value = (*colour, 1)
    t.links.new(n.outputs[0], out.inputs[0]); return m


def to_object(name, points, triangles, mat, colours=None):
    data = bpy.data.meshes.new(name); data.from_pydata(points.tolist(), [], triangles.tolist()); data.materials.append(mat)
    if colours is not None:
        data.color_attributes.new('colour', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', np.concatenate([colours, np.ones((len(colours), 1))], 1).astype('f4').ravel())
    o = bpy.data.objects.new(name, data); bpy.context.scene.collection.objects.link(o); return o


def join(group):
    start = np.cumsum([0] + [len(p.points) for p in group])
    return np.concatenate([p.points for p in group]), np.concatenate([p.triangles + k for p, k in zip(group, start)]), np.concatenate([np.tile(p.colour, (len(p.points), 1)) for p in group])


def light_on_points(places, normals, samples):
    """Light at each point: a tiny white triangle at every place, seen by nothing else, is baked."""
    u = np.cross(normals, np.where(np.abs(normals[:, 2:]) < .9, [[0, 0, 1.]], [[1., 0, 0]])); u /= np.linalg.norm(u, axis=1, keepdims=True); v = np.cross(normals, u)
    corners = np.stack([places + .002 * u, places - .001 * u + .0017 * v, places - .001 * u - .0017 * v], 1)
    o = to_object('probes', corners.reshape(-1, 3), np.arange(3 * len(places)).reshape(-1, 3), material('probe', (1, 1, 1)))
    for ray in ('camera', 'diffuse', 'glossy', 'transmission', 'shadow', 'volume_scatter'):
        setattr(o, 'visible_' + ray, False)
    o.data.color_attributes.new('light', 'FLOAT_COLOR', 'POINT'); o.data.color_attributes.active_color_index = 0
    scene = bpy.context.scene; scene.cycles.samples = samples
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.object.bake(type='DIFFUSE', pass_filter={'DIRECT', 'INDIRECT'}, target='VERTEX_COLORS')
    out = np.empty(12 * len(places), 'f4'); o.data.color_attributes[0].data.foreach_get('color', out); bpy.data.objects.remove(o)
    return out.reshape(-1, 3, 4)[..., :3].mean(1)


def smooth(light, places, normals):
    """Large flat walls show every bit of noise. Points covered by something at the wall get the light of their neighbours, then all are averaged."""
    tree = KDTree(len(places))
    for i, p in enumerate(places):
        tree.insert(p, i)
    tree.balance(); near = []
    for i, p in enumerate(places):
        found = [(j, d) for _, j, d in tree.find_range(p, .85) if normals[i] @ normals[j] > .9]
        near.append((np.array([j for j, _ in found]), np.exp(-np.array([d for _, d in found]) ** 2 / .25)))
    level = light.mean(1); usual = np.array([np.percentile(level[j], 70) for j, _ in near]); seen = level > .55 * usual
    return np.array([(light[j] * (w * seen[j])[:, None]).sum(0) / max((w * seen[j]).sum(), 1e-9) if (w * seen[j]).sum() > 1e-6 else light[i] for i, (j, w) in enumerate(near)])


def straight_view(only, place, turn, size, pixels, path, samples):
    """One thing seen straight on, with everything else hidden from the camera but not from the light. The last channel is 1 where the thing is. The first row is the lowest."""
    scene = bpy.context.scene
    for o in scene.objects:
        o.visible_camera = o is only
    camera = bpy.data.objects.new('straight', bpy.data.cameras.new('straight')); scene.collection.objects.link(camera); scene.camera = camera
    camera.data.type, camera.data.ortho_scale, camera.location, camera.rotation_euler = 'ORTHO', max(size), place, turn
    r = scene.render; r.resolution_x, r.resolution_y, r.resolution_percentage = round(size[0] * pixels), round(size[1] * pixels), 100
    r.film_transparent = r.use_persistent_data = True; scene.cycles.samples, scene.cycles.use_denoising = samples, True
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = 'OPEN_EXR', 'RGBA', '32'; r.filepath = str(path)
    bpy.ops.render.render(write_still=True); bpy.data.objects.remove(camera)
    image = bpy.data.images.load(r.filepath); image.colorspace_settings.name = 'Non-Color'; w, h = image.size
    p = np.empty(w * h * image.channels, 'f4'); image.pixels.foreach_get(p); return p.reshape(h, w, 4)


def filled(picture):
    """Colours without the last channel; holes, such as windows, get the light around them, or their edges would turn dark. A point that lies at least half on the wall counts as seen,
    or the dark patch behind a thing that hangs near a hole would come out again at the edge of the hole."""
    seen = picture[..., 3:] > .5; levels = [(picture[..., :3] / np.maximum(picture[..., 3:], .5) * seen, seen.astype('f4'))]
    while max(levels[-1][0].shape[:2]) > 1:
        levels.append([(q := np.pad(x, ((0, x.shape[0] % 2), (0, x.shape[1] % 2), (0, 0))))[::2, ::2] + q[1::2, ::2] + q[::2, 1::2] + q[1::2, 1::2] for x in levels[-1]])
    colour = levels[-1][0] / np.maximum(levels[-1][1], 1e-9)
    for c, weight in reversed(levels[:-1]):
        colour = colour.repeat(2, 0).repeat(2, 1)[:c.shape[0], :c.shape[1]]; k = np.minimum(weight, 1); colour = np.where(weight > 0, c / np.maximum(weight, 1e-9), 0) * k + colour * (1 - k)
    return colour


def light_on_walls(sheets, out, samples):
    """walls.npy: left, right, front and back wall one above the other, each from the floor up, seen along the axes of the bus: X from the rear, or Y from the right side."""
    rows = []
    for wall, (o, high) in enumerate(zip(sheets, WALL_HEIGHTS)):
        place = [(0, 0, high / 2)] * 4; turn = [(np.pi / 2, 0, 0), (np.pi / 2, 0, np.pi), (np.pi / 2, 0, -np.pi / 2), (np.pi / 2, 0, np.pi / 2)][wall]
        p = filled(straight_view(o, place[wall], turn, (2 * LENGTH, high), WALL_PIXELS, out / 'wall.exr', samples))
        rows.append(p[:, ::-1] if wall in (1, 2) else p)               # these two are seen from the other end
    np.save(out / 'walls.npy', np.concatenate(rows))


def light_by_direction():
    """How much light a small piece at the wall gets if it faces up, down or sideways, as a share of what the wall gets: three numbers for each wall."""
    P, N, spots = [], [], [(u, z) for u in np.arange(-15, 16, 1.7) for z in (.8, 1.6, 3.3, 4.6, 6.4)]
    for wall in (Wall('y', 1, 1), Wall('y', -1, 2), Wall('x', 1, 3), Wall('x', -1, 4)):
        out = np.subtract(wall.at(0, 1, 0), wall.at(0, 0, 0)); along = np.subtract(wall.at(1, 0, 0), wall.at(0, 0, 0))
        for n in (out, (0, 0, 1), (0, 0, -1), along, -along):
            P += [wall.at(u, .05, z) for u, z in spots]; N += [n] * len(spots)
    light = light_on_points(np.array(P, float), np.array(N, float), 128).mean(1).reshape(4, 5, -1); light = np.median(light, 2)
    return np.stack([light[:, 1], light[:, 2], light[:, 3:].mean(1)], 1) / light[:, :1]


def light_on_floor(floor, out, samples):
    np.save(out / 'floor.npy', straight_view(floor, (0, 0, 9), (0, 0, 0), (2 * LENGTH, 2 * WIDTH), PIXELS, out / 'floor.exr', samples)[..., :3] / FLOOR_ALBEDO)


def columns(a):
    """Each column of numbers on its own, as differences from row to row, low bytes first: gzip makes that three times smaller. readHangar() in page/hangar.js puts it together again."""
    a = np.ascontiguousarray(a); return b''.join(np.diff(c, prepend=c.dtype.type(0)).astype(c.dtype).view('u1').reshape(-1, c.itemsize).T.tobytes() for c in a.reshape(len(a), -1).T)


def piece(p):
    """The number of the piece of the hangar that a patch belongs to: the hall and each wall are cut into 4 along their length, so that the page only draws what the camera sees."""
    lengthwise = p.group < 3; along = p.points[:, 0 if lengthwise else 1].mean() / (2 * (LENGTH if lengthwise else WIDTH)) + .5
    return 4 * p.group + min(3, max(0, int(along * 4)))


def write(path, group, light, by_direction):
    """Two numbers (points, triangles), then the points and the triangles of each of the 20 pieces, see piece(), 4 x 3 numbers of light_by_direction(), then in columns() for every point: x, y, z in millimetres (int16), its normal (int8),
    kind of surface, wall, two numbers of its pattern (uint8), the square root of its colour (uint8), its light (half floats, rounded to 0.4%); then the triangles (uint32). Axes of the page."""
    turned = lambda v: np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1); half = light.astype('<f2').view('<u2').astype(int)
    points, triangles, colours = join(group); sizes = [len(p.points) for p in group]
    what = np.concatenate([np.concatenate([np.tile((KINDS.index(p.kind), p.wall), (n, 1)), np.zeros((n, 2)) if p.pattern is None else np.round(p.pattern * 255)], 1) for p, n in zip(group, sizes)])
    parts = np.zeros((20, 2), int); np.add.at(parts, [piece(p) for p in group], [(len(p.points), len(p.triangles)) for p in group])
    path.write_bytes(b''.join((np.array([len(points), len(triangles), *parts.ravel()], '<u4').tobytes(), by_direction.astype('<f4').tobytes(), columns(np.round(turned(points) * 1000).astype('<i2')),
                               columns(np.round(turned(np.concatenate([p.normals for p in group])) * 127).astype('i1')), columns(what.astype('u1')),
                               columns(np.round(np.sqrt(np.clip(colours, 0, 1)) * 255).astype('u1')), columns(((half + 4) & ~7).astype('<u2')), columns(triangles.astype('<u4').ravel()))))
    print('points', len(points), 'triangles', len(triangles), 'of each piece', parts.tolist())


if __name__ == '__main__':
    out = Path(sys.argv[sys.argv.index('--') + 1]); scene = bpy.context.scene
    build()
    scene.render.engine = 'CYCLES'; scene.cycles.device = 'CPU'; scene.cycles.max_bounces = 8; scene.cycles.diffuse_bounces = 6; scene.cycles.glossy_bounces = 2
    scene.cycles.caustics_reflective = scene.cycles.caustics_refractive = False; scene.cycles.use_adaptive_sampling, scene.cycles.adaptive_threshold = True, .02
    scene.world = bpy.data.worlds.new('dark'); scene.world.use_nodes = True; scene.world.node_tree.nodes['Background'].inputs[1].default_value = 0
    draft = float(sys.argv[-1]) if sys.argv[-1] != str(out) else 1             # a second argument, such as .1, takes fewer samples
    real = [p for p in patches if p.scene != 'page' and not p.glow]
    points, triangles, colours = join([p for p in real if not p.wall]); to_object('hangar', points, triangles, material('hangar'), colours); sheets = []
    for wall in (1, 2, 3, 4):
        points, triangles, colours = join([p for p in real if p.wall == wall]); sheets.append(to_object(f'wall {wall}', points, triangles, material(f'wall {wall}', pale=True), colours))
    for kind, value in GLOW.items():
        p, f, _ = join([p for p in patches if p.glow == kind]); to_object(kind, p, f, material(kind, glow=np.array(value) * (.8 if kind == 'window' else 1)))
    corner = np.array([[-LENGTH, -WIDTH, 0], [LENGTH, -WIDTH, 0], [LENGTH, WIDTH, 0], [-LENGTH, WIDTH, 0]], float)
    floor = to_object('floor', corner, np.array([[0, 1, 2], [0, 2, 3]]), material('floor', (FLOOR_ALBEDO,) * 3))
    shown = sorted((p for p in patches if p.scene != 'light'), key=piece); own = [p for p in shown if not p.glow and not p.wall]
    places, normals = np.concatenate([p.probes for p in own]), np.concatenate([p.normals for p in own])
    light = light_on_points(places, normals, max(4, round(128 * draft)))
    calm = np.concatenate([np.full(len(p.points), p.calm) for p in own]); light[calm] = smooth(light[calm], places[calm], normals[calm])
    print('calm points', calm.sum()); print('light: median', np.median(light, 0), 'dark points', (light.max(1) < .03).mean())
    parts = iter(np.split(light, np.cumsum([len(p.points) for p in own])[:-1])); nothing = lambda p: np.tile(np.array(GLOW.get(p.glow, (0, 0, 0)), float), (len(p.points), 1))
    by_direction = light_by_direction(); print('light by direction', by_direction.round(2).tolist())
    write(out / 'hangar.bin', shown, np.concatenate([nothing(p) if p.glow or p.wall else next(parts) for p in shown]), by_direction)
    bpy.ops.wm.save_as_mainfile(filepath=str(out / 'hangar.blend'))
    light_on_walls(sheets, out, max(4, round(32 * draft)))
    light_on_floor(floor, out, max(4, round(64 * draft)))
