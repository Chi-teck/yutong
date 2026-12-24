"""Wheels: tyres, chrome covers with their openings, screws and badge, and the steel wheel behind them.

A wheel is made at the origin as the left side shows it: `a` to the right of someone who looks at it (to the rear of the bus), `b` up, `c` towards them, in
metres from the middle of the wheel; c = 0 is the ring of the cover. Wheels on the right side are the same ones turned around, so lettering stays readable.
The front covers bulge out, the rear ones are hollow. Shapes from photos.
"""
from functools import cache

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.geometry import delaunay_2d_cdt

import kit
import sizes as s
import tyre
from letters import GLYPHS, solid
from lines import rounded

RING_IN = .0075                                     # the ring lies this far inside the outer face of the tyre
RIM = .301                                          # radius of the cover
NET, NET_POINTS = .262, 192                         # inside this radius the cover is a net, outside it is turned
NET_TRIANGLES = 10500                               # the net is made fine and then lightened to this, without the circles at the rim (Cover.rim)
SECTOR = np.pi / 3                                  # openings and pyramids repeat six times
STEEPEST = .80                                      # see Cover.normal
HUB = .102                                          # radius of the round plate in the middle


class Cover:
    """Shape of a cover: height c over the place (a, b)."""

    def __init__(self, line, opening, pocket, deep, slope, pyramid, hub, wall=None, rim=()):
        self.rim = np.array(rim)
        self.opening, self.pocket, self.deep, self.slope, self.pyramid, self.hub = np.array(opening), pocket, deep, slope, pyramid, hub
        r = np.linspace(0, .32, 1601); self.r = r; raw = np.interp(r, *np.array(line).T); k = np.clip((r - .225) / .02, 0, 1); self.line = self.soften(raw, .0095, 121) * (1 - k) + self.soften(raw) * k
        self.wall = None if wall is None else self.soften(np.interp(r, *np.array(wall).T))

    @staticmethod
    def soften(y, sigma=.0016, n=40, step=.0002):
        k = np.arange(-n, n + 1) * step; w = np.exp(-(k / sigma) ** 2 / 2); return np.convolve(np.pad(y, n, 'edge'), w / w.sum(), 'valid')

    def local(self, a, b):
        """Distance outwards and sideways from the middle line of the nearest opening."""
        r, w = np.hypot(a, b), (np.arctan2(b, a) + SECTOR / 2) % SECTOR - SECTOR / 2
        return r * np.cos(w), r * np.sin(w), r

    def outline(self, k=0, fine=False):
        """The opening number k as (a, b): a point every 7 degrees of its bends, at most 6 mm apart. fine: every 2.5 mm, for the shape itself."""
        half = self.opening; o = np.concatenate([half, (half * (1, -1))[::-1][1:-1]])
        for _ in range(3):
            n = np.roll(o, -1, 0); o = np.stack([.75 * o + .25 * n, .25 * o + .75 * n], 1).reshape(-1, 2)
        d = np.roll(o, -1, 0) - o; e = np.roll(d, 1, 0); far = np.hypot(*d.T); turn = np.abs(np.arctan2(e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0], (e * d).sum(1))); turn = (turn + np.roll(turn, -1)) / 2
        run = np.concatenate([[0], np.cumsum(far / .0026 if fine else np.maximum(far / .006, turn / np.radians(7)))]); at = np.linspace(0, run[-1], int(run[-1]), endpoint=False)
        o = np.stack([np.interp(at, run, np.append(v, v[0])) for v in o.T], 1); w = k * SECTOR; c, d = np.cos(w), np.sin(w)
        return o @ np.array([[c, d], [-d, c]])

    def to_opening(self, u, v):
        """Distance from the edge of the opening; negative inside."""
        o = self.outline(fine=True); n = np.roll(o, -1, 0); d = np.full(u.shape, 9.); q = np.stack([u, v], -1)
        near = (u > o[:, 0].min() - .03) & (u < o[:, 0].max() + .03) & (np.abs(v) < o[:, 1].max() + .03); p = q[near]; best = np.full(len(p), 9.); odd = np.zeros(len(p), bool)
        for e, f in zip(o, n):
            w = f - e; t = np.clip((p - e) @ w / (w @ w), 0, 1); best = np.minimum(best, np.hypot(*(p - e - t[:, None] * w).T))
            odd ^= ((e[1] > p[:, 1]) != (f[1] > p[:, 1])) & (p[:, 0] < (f[0] - e[0]) * (p[:, 1] - e[1]) / (f[1] - e[1] + 1e-15) + e[0])
        d[near] = np.where(odd, -best, best); return d

    def floor(self, a, b):
        """The cover without its wall."""
        u, v, r = self.local(a, b); c = np.interp(r, self.r, self.line)
        # the pocket around an opening: flat slopes that start from straight edges
        k = .0007; inner = []
        for (u0, v0), (u1, v1) in zip(self.pocket, self.pocket[1:]):
            n = np.array([v1 - v0, -(u1 - u0)]) / np.hypot(u1 - u0, v1 - v0); inner.append((u - u0) * n[0] + (np.abs(v) - v0) * n[1])
        d = -k * np.log(sum(np.exp(-np.clip(x, -.1, .1) / k) for x in inner)) * self.slope
        k = .0010; d = k * np.logaddexp(0, d / k); d = -k * np.logaddexp(-d / k, -self.deep / k); k = np.clip((r - NET + .0085) / .0075, 0, 1); d = np.maximum(d, 0) * (1 - k * k * (3 - 2 * k))
        c = c - d
        # the raised pyramid on every spoke
        w = (np.arctan2(b, a) % SECTOR) - SECTOR / 2; at, long, wide, high = self.pyramid; p, q = r * np.cos(w) - at, r * np.sin(w); k = .034
        return c + high * k * np.logaddexp(0, (1 + k - np.sqrt((p / long) ** 2 + .0012) - np.sqrt((q / wide) ** 2 + .0012)) / k)

    def height(self, a, b):
        c = self.floor(a, b); u, v, r = self.local(a, b)
        if self.wall is not None:
            k = .0007; w = np.interp(r, self.r, self.wall); c = k * np.logaddexp(c / k, w / k)
        return c - .0042 * np.clip(1 - self.to_opening(u, v) / .0036, 0, 1.6) ** 2                  # the edge of the opening is rolled in

    def normal(self, a, b, h=2.5e-4):
        """Exact normals, but steep places count as less steep: they would mirror the opposite side of the cover, which the page cannot show, and turn black."""
        g = np.stack([self.height(a + h, b) - self.height(a - h, b), self.height(a, b + h) - self.height(a, b - h)], -1) / (2 * h); m = np.linalg.norm(g, axis=-1, keepdims=True)
        g = g / (1 + (m / STEEPEST) ** 5) ** .2; n = np.concatenate([-g, np.ones(g.shape[:-1] + (1,))], -1); return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def creases(self):
        """Lines along which the surface bends, for one opening and the spoke next to it, as points (a, b) every 5 mm."""
        walk = lambda p: np.concatenate([np.linspace(a, b, max(2, int(np.hypot(*(b - a)) / .0054) + 1))[:-1] for a, b in zip(p, p[1:])] + [p[-1:]])
        top = np.array(self.pocket, float); more = top[-1] - top[-2]; low = []; w = self.deep / self.slope       # edge of the pocket and the foot of its slopes
        for (a, b), (c, d) in zip(zip(top, top[1:]), zip(top[1:], top[2:])):
            n, m = (np.array([q[1] - p[1], p[0] - q[0]]) / np.hypot(*(q - p)) for p, q in ((a, b), (c, d))); low.append(np.linalg.solve([n, m], [n @ b + w, m @ b + w]))
        low = np.array([(low[0][0], 0), *low, low[-1] + more * 1.5]); lines = [walk(np.concatenate([top, [top[-1] + more / 2]])), walk(low)] + [walk(np.array([a, b])) for a, b in zip(top[1:-1], low[1:])]; lines += [q * (1, -1) for q in lines]
        at, long, wide, _ = self.pyramid; spoke = [walk(np.array(p)) for p in ([(at - long, 0), (at, wide), (at + long, 0), (at, -wide), (at - long, 0)], [(at - long, 0), (at + long, 0)], [(at, -wide), (at, wide)])]
        c, d = np.cos(SECTOR / 2), np.sin(SECTOR / 2); lines += [q @ np.array([[c, d], [-d, c]]) for q in spoke]
        if self.wall is not None:                             # where the wall rises from the spokes and the pockets
            w = np.linspace(-SECTOR / 2, SECTOR / 2, 1201); r = np.linspace(.217, .240, 116); a, b = np.outer(np.cos(w), r), np.outer(np.sin(w), r)
            r = r[(np.interp(r, self.r, self.wall)[None] > self.floor(a, b)).argmax(1)]; k = np.ones(25) / 25; r = np.convolve(np.pad(r, 12, 'edge'), k, 'valid')
            q = np.stack([r * np.cos(w), r * np.sin(w)], 1); run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))]); at = np.linspace(0, run[-1], int(run[-1] / .0035)); lines.append(np.stack([np.interp(at, run, x) for x in q.T], 1))
        return lines

    def rings(self, low, high, bend=.10):
        """Radii from low to high, closer together where the line bends: at most so much from one to the next, in radians."""
        tilt = np.arctan(np.gradient(self.line if self.wall is None else np.maximum(self.line, self.wall), self.r)); rings = [low]
        while rings[-1] < high - .0014:
            r = rings[-1]; far = np.arange(r + .0014, r + .0066, .0002); turn = np.abs(np.interp(far, self.r, tilt) - np.interp(r, self.r, tilt)); rings.append(far[np.argmax(turn > bend)] if (turn > bend).any() else far[-1])
        return rings

    @cache
    def net(self):
        """Points and triangles between the round plate and NET, fine where the surface bends."""
        low = HUB - .006; rings = self.rings(low + .004, NET, .05)
        w = np.arange(NET_POINTS) * 2 * np.pi / NET_POINTS; p = np.concatenate([np.stack([r * np.cos(w + i % 2 * w[1] / 2), r * np.sin(w + i % 2 * w[1] / 2)], 1) for i, r in enumerate(rings[:-1])])
        rows, links, bins, bends = [], [], {}, self.creases()              # five rows along every bend, kept as edges of the triangles; no two points closer than 0.7 mm, the outer rows keep away from other bends
        turns = np.arange(NET_POINTS + 1) * 2 * np.pi / NET_POINTS; circles = [np.stack([r * np.cos(turns), r * np.sin(turns)], 1) for r in self.rim]       # in line with the points of the rim, or its bend mirrors like a saw
        for o in (0, .0012, -.0012, .0038, -.0038, None):
            apart, reach = (.0020, range(-3, 4)) if o is None else (.0023, range(-4, 5)) if abs(o) > .002 else (.0007, range(-1, 2))
            for line in circles if o is None else bends:
                t = np.gradient(line, axis=0); n = np.stack([t[:, 1], -t[:, 0]], 1) / np.linalg.norm(t, axis=1, keepdims=True)
                for k in range(1 if o is None else 6):
                    c, d = np.cos(k * SECTOR), np.sin(k * SECTOR); row = (line + n * (o or 0)) @ np.array([[c, d], [-d, c]]); r = np.hypot(*row.T); u, v, _ = self.local(*row.T); before = None
                    for q, free in zip(row.tolist(), (r > low + .003) & (r < NET - (.001 if o is None else .002)) & (self.to_opening(u, v) > (.0050 if o is None else .0042))):
                        i, j = int(q[0] // .0007), int(q[1] // .0007)
                        if not free or any((q[0] - e[0]) ** 2 + (q[1] - e[1]) ** 2 < apart ** 2 for a in reach for b in reach for e in bins.get((i + a, j + b), ())):
                            before = None; continue
                        bins.setdefault((i, j), []).append(q); rows.append(q)
                        if before is not None:
                            links.append((before, len(rows) - 1))
                        before = len(rows) - 1
        rows = np.array(rows)
        p = p[np.concatenate([((rows[None] - q[:, None]) ** 2).sum(2).min(1) for q in np.array_split(p, 40)]) > .0024 ** 2]
        r = np.hypot(*p.T); u, v, _ = self.local(*p.T); p = p[(r > low + .003) & (r < NET - .003) & (self.to_opening(u, v) > .0046)]
        circle = lambda r, n: np.stack([r * np.cos(np.arange(n) * 2 * np.pi / n), r * np.sin(np.arange(n) * 2 * np.pi / n)], 1)
        loops = [circle(NET, NET_POINTS), circle(low, 72)] + [self.outline(k) for k in range(6)]; beside = []
        for k in range(6):
            o = self.outline(k); t = np.roll(o, -1, 0) - np.roll(o, 1, 0); n = np.stack([t[:, 1], -t[:, 0]], 1) / np.linalg.norm(t, axis=1, keepdims=True)
            beside += [o + n * d * (1 if self.to_opening(*[np.atleast_1d(q) for q in self.local(*(o[0] + n[0] * .001))[:2]])[0] > 0 else -1) for d in (.0009, .0020, .0034)]
        free = np.concatenate([p, rows, *beside]); allp = np.concatenate([free, *loops]); edges, first = [(len(p) + a, len(p) + b) for a, b in links], len(free)
        for o in loops:
            edges += [(first + i, first + (i + 1) % len(o)) for i in range(len(o))]; first += len(o)
        q, _, f, *_ = delaunay_2d_cdt([tuple(x) for x in allp.tolist()], edges, [], 0, 1e-7, False); q, f = np.array([tuple(x) for x in q]), np.array(f)
        m = q[f].mean(1); r = np.hypot(*m.T); u, v, _ = self.local(*m.T); f = f[(r > low * .999) & (r < NET) & (self.to_opening(u, v) > 0)]
        a, b, c = q[f].transpose(1, 0, 2); turn = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]; f = np.where(turn[:, None] < 0, f[:, ::-1], f)
        used, f = np.unique(f, return_inverse=True); return self.lighter(q[used], f.reshape(-1, 3))

    def lighter(self, p, f):
        """The net with fewer triangles: Blender joins those that lie nearly in one plane. Points on the open edges stay, and in the next rounds also those where the normals came out wrong:
        by more than 1 degree where the surface is smooth, up to 3 in a bend."""
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); _, at, count = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True); keep = np.unique(e[at[count == 1]])
        r = np.hypot(*p.T); rim = np.flatnonzero(r > self.rim[0] - 1e-5) if len(self.rim) else keep[:0]; keep = np.union1d(keep, rim); share = min(1, (NET_TRIANGLES + 2 * len(rim)) / len(f))
        high, exact, cross = self.height(*p.T), self.normal(*p.T), lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        angle = lambda u, v: np.degrees(np.arccos(np.clip((u * v).sum(1), -1, 1))); bend = np.zeros(len(p)); np.maximum.at(bend, e.ravel(), np.repeat(angle(exact[e[:, 0]], exact[e[:, 1]]), 2)); limit = np.clip(bend / 2, 1, 3)
        for _ in range(4):
            o = kit.mesh('net', np.c_[p, high].tolist(), f.tolist(), 'chrome'); o.vertex_groups.new(name='free').add(np.setdiff1d(np.arange(len(p)), keep).tolist(), 1, 'REPLACE')
            m = o.modifiers.new('lighter', 'DECIMATE'); m.ratio, m.vertex_group, m.use_collapse_triangulate = share, 'free', True; bpy.context.view_layer.objects.active = o; bpy.ops.object.modifier_apply(modifier='lighter')
            q, g = np.array([v.co[:2] for v in o.data.vertices], float), np.array([x.vertices[:] for x in o.data.polygons]); bpy.data.objects.remove(o)
            tree = BVHTree.FromPolygons(np.c_[q, 0 * q[:, 0]].tolist(), g.tolist()); g_at = g[[tree.find_nearest((*x, 0))[2] for x in p.tolist()]]; a, b, c = q[g_at].transpose(1, 0, 2)       # the triangle over every point of the fine net
            k = np.stack([cross(b - p, c - p), cross(c - p, a - p), cross(a - p, b - p)], 1); n = (self.normal(*q.T)[g_at] * k[..., None]).sum(1); n /= np.linalg.norm(n, axis=1, keepdims=True)
            keep = np.union1d(keep, np.flatnonzero(angle(n, exact) > limit))
        return q, g


# the opening is half an outline as (outwards, sideways); it is rounded later. The pocket is half an outline with straight edges
REAR = Cover(line=[(0, -.036), (.10, -.036), (.16, -.041), (.21, -.049), (.24, -.053)], wall=[(0, -.40), (.215, -.074), (.2300, -.052), (.2470, -.0265), (.2610, -.0050), (.2660, 0), (.32, 0)],
             opening=[(.2208, 0), (.2182, .038), (.2135, .0585), (.2000, .0580), (.1800, .0450), (.1640, .0270), (.1625, 0)], pocket=[(.150, 0), (.150, .027), (.177, .060), (.215, .0725)],
             deep=.0130, slope=1.5, pyramid=(.160, .032, .0150, .0105), hub=-.0295)
FRONT = Cover(line=[(0, .086), (.100, .086), (.150, .0800), (.185, .0670), (.215, .0450), (.245, .0170), (.2590, .0010), (.2640, -.0030), (.2710, -.0030), (.2740, 0), (.32, 0)],
              opening=[(.2570, 0), (.2540, .042), (.2470, .0640), (.2320, .0630), (.2130, .0470), (.2035, .0270), (.2025, 0)], pocket=[(.190, 0), (.190, .029), (.214, .061), (.250, .0740)],
              deep=.0065, slope=1.0, pyramid=(.190, .028, .0140, .0095), hub=.0930, rim=np.arange(.2460, .2606, .0016))


class Wheel:
    """Collects the pieces of a wheel and puts them on the bus. phase turns the cover, roll the tyre (degrees, against the clock seen from outside)."""

    def __init__(self, name, x, sign, ring, phase, roll):
        self.name, self.x, self.sign, self.ring, self.phase, self.roll, self.made = name, x, sign, ring, np.radians(phase), np.radians(roll), {}

    def add(self, part, p, faces, material, normals=None, angle=35, turn=None, uv=None, shape=None, tone=None):
        """p: (a, b, c); turn: how far the piece is turned around the axle; shape: a function that changes the turned points."""
        turn = self.phase if turn is None else turn; c, d = np.cos(turn), np.sin(turn); m = np.array([[c, d, 0], [-d, c, 0], [0, 0, 1]])
        put = lambda q: (np.asarray(q, float) @ m) @ np.array([[-self.sign, 0, 0], [0, 0, 1], [0, self.sign, 0]])          # a, b, c to X, Y, Z
        q = np.asarray(p, float) @ m
        if shape:
            q = shape(q)
        v = q @ np.array([[-self.sign, 0, 0], [0, 0, 1], [0, self.sign, 0]]) + (self.x, self.sign * self.ring, s.HUB_Z)
        o = kit.mesh(f'{part}_{self.name}', v.tolist(), [tuple(f) for f in faces], material, smooth=True)
        if normals is None:
            kit.sharp(o, angle)
        else:
            o.data.normals_split_custom_set_from_vertices(put(normals).tolist())
        if uv is not None:
            index = np.empty(len(o.data.loops), 'i4'); o.data.loops.foreach_get('vertex_index', index); layer = o.data.uv_layers.new(name='UVMap')
            w = uv[index].copy(); face = np.repeat(np.arange(len(o.data.polygons)), [p.loop_total for p in o.data.polygons])
            high = np.zeros(len(o.data.polygons)); np.maximum.at(high, face, w[:, 0]); w[:, 0] += (high[face] - w[:, 0] > .5)       # the triangle at the seam
            layer.data.foreach_set('uv', w.astype('f4').ravel())
        if tone is not None:
            o.data.attributes.new('tone', 'FLOAT', 'POINT').data.foreach_set('value', np.broadcast_to(tone, len(v)).astype('f4'))
        self.made.setdefault(part, []).append(o); return o

    def lathe(self, part, line, material, n=96, close=False, at=(0, 0), **more):
        """A round piece from a line of (radius, c), which runs from the back over the outside to the middle. Radius 0 is a single point."""
        w = np.arange(n) * 2 * np.pi / n; p, rows, f = [], [], []
        for r, c in line:
            if r == 0:
                rows.append([len(p)] * n); p.append((*at, c))
            else:
                rows.append(list(range(len(p), len(p) + n))); p += [(at[0] + r * x, at[1] + r * y, c) for x, y in zip(np.cos(w), np.sin(w))]
        for i, j in zip(rows, rows[1:]):
            f += [tuple(dict.fromkeys((i[k], i[(k + 1) % n], j[(k + 1) % n], j[k]))) for k in range(n)]
        return self.add(part, np.array(p), f, material, **more)


def tyre_skin(wheel, middle, inner=False):
    """A tyre with its middle at Y = middle. It is pressed flat at the ground and bulges there."""
    line, run = tyre.profile(); m = len(tyre.SIDE); side = [0, 5, 9, 13] if inner else [0, 2, 4, 5, 7, 9, 10, 11, 12, 13]; n = 48 if inner else 120          # the tread is dark and has half as many points around
    grooves = [m + i for i, y in enumerate(line[m:-6, 0]) if abs(y) > .1 or np.abs(np.abs(y - np.array(tyre.GROOVES)) - .0052).min() < (.0020 if inner else .0030)]
    keep = np.r_[side, grooves, len(line) - np.array([6, 3, 1])]; line, run = line[keep], run[keep]; r, y = line[:, 1], line[:, 0]
    many = [n] * len(side) + [n if inner else n // 2] * (len(keep) - len(side)); first = np.r_[0, np.cumsum(many)]; row = np.repeat(np.arange(len(keep)), many); w = np.concatenate([np.arange(k) * 2 * np.pi / k for k in many])
    p = np.stack([r[row] * np.cos(w), r[row] * np.sin(w), y[row] + middle - wheel.ring], 1)
    uv = np.stack([(.25 - w / (2 * np.pi)) % 1, np.minimum(run / tyre.LENGTH, .999)[row]], 1); f = []
    for a, b, k, h in zip(first, first[1:], many, many[1:]):
        f += [(a + i, b + i, b + (i + 1) % k, a + (i + 1) % k) for i in range(k)] if h == k else [q for i in range(h) for q in ((a + 2 * i, b + i, a + 2 * i + 1), (a + 2 * i + 1, b + i, b + (i + 1) % h, a + (2 * i + 2) % k))]

    def press(q):
        r, low = np.hypot(q[:, 0], q[:, 1]), np.arctan2(np.abs(q[:, 0]), -q[:, 1]); c = q[:, 2] - (middle - wheel.ring); k = .004
        bulge = .013 * np.exp(-(low / .34) ** 2) * np.sin(np.pi * np.clip((r - .30) / .20, 0, 1)); over = (q[:, 1] + s.HUB_Z) / k
        return np.stack([q[:, 0], k * np.logaddexp(0, over) - s.HUB_Z, q[:, 2] + np.sign(c) * bulge], 1)
    outside = (.84 + .30 * np.clip((r - .478) / .012, 0, 1))[row]                 # the shoulder is worn and lighter
    wheel.add('tyres', p, f, 'tyre', angle=32, turn=wheel.roll, uv=uv, shape=press, tone=outside)


def cover(wheel, shape, ring_edge):
    p, f = shape.net(); c = shape.height(*p.T); wheel.add('chrome', np.c_[p, c], f, 'chrome', normals=shape.normal(*p.T), tone=1)
    wheel.lathe('chrome', [(ring_edge, -.021), (RIM + .0006, -.012), (RIM + .0006, -.0016), (RIM, -.0005), (RIM - .0012, 0), (.2965, 0)], 'chrome', n=NET_POINTS, angle=40, tone=1)
    r = np.r_[.2965, shape.rings(NET, .2810, .03)[::-1]]; w, m = np.arange(NET_POINTS) * 2 * np.pi / NET_POINTS, NET_POINTS; a, b = np.outer(r, np.cos(w)).ravel(), np.outer(r, np.sin(w)).ravel()
    wheel.add('chrome', np.c_[a, b, shape.height(a, b)], [(i * m + k, i * m + (k + 1) % m, (i + 1) * m + (k + 1) % m, (i + 1) * m + k) for i in range(len(r) - 1) for k in range(m)], 'chrome', normals=shape.normal(a, b), tone=1)
    # the thickness of the sheet at the openings
    for k in range(6):
        o = shape.outline(k); n = len(o); h = shape.height(*o.T); v = np.concatenate([np.c_[o, h], np.c_[o, h - .0035]])
        wheel.add('dark', v, [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)], 'shadow_black')
    hub = shape.hub; low = float(shape.height(np.array([.1035]), np.array([0.]))[0])
    wheel.lathe('dark', [(HUB + .0016, low - .003), (HUB + .0016, low + .0004), (HUB - .003, low + .0008)], 'shadow_black', n=72)
    wheel.lathe('chrome', [(HUB - .0012, low - .002), (HUB, low + .001), (HUB, hub - .0024), (HUB - .0007, hub - .0010), (HUB - .0022, hub - .0002), (HUB - .005, hub), (.085, hub + .0009), (.068, hub + .0019), (.050, hub + .0026)], 'chrome', n=72, angle=50, tone=.95)
    badge(wheel, hub + .0026)
    for k in range(5):
        w = np.radians(67 + 72 * k); r = .2860; c = np.array([r * np.cos(w), r * np.sin(w)])
        wheel.lathe('chrome', [(.0078, -.0005), (.0079, .0016), (.0070, .0040), (.0050, .0054), (.0040, .0056), (.0034, .0052)], 'chrome', n=16, at=c, tone=.9)
        wheel.lathe('dark', [(.0034, .0053), (.0030, .0022), (0, .0022)], 'shadow_black', n=6, at=c)


def badge(wheel, c):
    """Blue middle with a chrome ring, the three arches of the logo and the name below them."""
    wheel.lathe('chrome', [(.0525, c - .001), (.0522, c + .0018), (.0505, c + .0038), (.0485, c + .0044), (.0468, c + .0036), (.0455, c + .0016), (.0453, c + .0002)], 'chrome', n=60, angle=50, tone=.9)
    wheel.lathe('badges', [(.0458, c + .0008), (.030, c + .0016), (0, c + .0021)], 'badge_blue', n=36)
    outlines = []
    for r, foot, thick, n in ((.0340, .0015, .0086, 26), (.0232, -.0012, .0070, 22), (.0135, -.0038, .0054, 18)):          # crescents: thick in the middle, pointed at the ends
        w = np.radians(np.linspace(8, 172, n)); q = thick * np.sin((w - w[0]) / (w[-1] - w[0]) * np.pi) ** .55
        outlines.append([np.concatenate([np.stack([r * np.cos(w), foot + r * np.sin(w)], 1), np.stack([(r - q) * np.cos(w), foot + (r - q) * np.sin(w)], 1)[::-1][1:-1]])])
    tall = .0088
    for i, letter in enumerate('YUTONG'):
        glyph = []
        for o in GLYPHS[letter]:
            q = rounded([(x, y) for x, y, _ in o], [k for *_, k in o]); q = q[np.hypot(*(q - np.roll(q, 1, 0)).T) > .030]
            x, y = (q[:, 0] - .5) * .0100, q[:, 1] / .565 * tall; w = np.radians(-90 + (i - 2.5) * 21.5) + x / .036; r = .0400 - y; glyph.append(np.stack([r * np.cos(w), r * np.sin(w)], 1))
        outlines.append(glyph)
    for o in outlines:
        v, f, _ = solid('badge', o, 0, .0014, .0003, 'chrome'); wheel.add('chrome', v + (0, 0, c + .0012), f, 'chrome', angle=30, tone=1)


def steel(wheel, front):
    """The steel wheel: barrel, disc and the round holes in it."""
    disc = [(.240, -.018), (.226, .010), (.205, .020), (.120, .022), (0, .022)] if front else [(.258, -.150), (.236, -.112), (.205, -.100), (.120, -.098), (0, -.098)]
    wheel.lathe('steel', [(.2915, -.022), (.2925, -.010), (.2885, -.007), (.2845, -.010), (.282, -.030), (.268, -.040), (.262, -.075)] + ([(.250, -.045)] if front else [(.260, -.150)]) + disc, 'wheel_steel', n=48, angle=40, tone=.6 if front else .3)
    r, c, lean = (.2335, -.0055, 63) if front else (.2465, -.1300, 58)
    for k in range(10):
        w = k * np.pi / 5 + .2; n = 24; t = np.arange(n) * 2 * np.pi / n; out, side = np.array([np.cos(w), np.sin(w), 0]), np.array([-np.sin(w), np.cos(w), 0]); up = out * np.cos(np.radians(lean)) - np.array([0, 0, np.sin(np.radians(lean))])
        n0 = np.cross(side, up); n0 = n0 if n0[2] > 0 else -n0; p = out * r + (0, 0, c) + n0 * .003 + .021 * (np.outer(np.cos(t), side) + np.outer(np.sin(t), up)); wheel.add('dark', p, [tuple(range(n))], 'shadow_black')


def build():
    front, rear = s.TYRE_OUTER_FRONT, s.TYRE_OUTER_REAR; groups = {}
    # name, X, side, outer face of the tyre, turn of the cover and of the tyre: as in the photos
    for name, x, sign, outer, phase, roll in (('front_L', s.FRONT_AXLE, 1, front, 88, 10), ('front_R', s.FRONT_AXLE, -1, front, 73, -160), ('rear_L', s.REAR_AXLE, 1, rear, 114, 0), ('rear_R', s.REAR_AXLE, -1, rear, 57, 140)):
        w = Wheel(name, x, sign, outer - RING_IN, phase, roll); middle = outer - s.TYRE_WIDTH / 2; is_front = x > 0
        tyre_skin(w, middle)
        if not is_front:
            tyre_skin(w, middle - s.REAR_TWIN_GAP, inner=True)
        cover(w, FRONT if is_front else REAR, .2955); steel(w, is_front)
        for part, objects in w.made.items():
            groups.setdefault(part, []).extend(objects)
    for part, objects in groups.items():
        kit.join(f'wheel_{part}', objects)
