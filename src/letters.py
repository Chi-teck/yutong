"""Raised letters of the YUTONG sign. The wide letters are drawn here as outlines; no font is needed."""
import bpy
import numpy as np

import kit
import shell
from lines import corner, join
from skin import distance, patch

W, H, STEM, BAR = 1.0, .565, .185, .118            # in letter widths: width, height, thickness of upright and level strokes
R, r = .13, .035                                    # outer and inner corners
# letter: outlines as (x, y, corner radius); the first is the letter, others are holes
GLYPHS = {
    'Y': [[(.40, 0, .02), (.40 + STEM, 0, .02), (.40 + STEM, .215, r), (.985, H, .03), (.76, H, .03), (.4925, .335, r), (.225, H, .03), (0, H, .03), (.40, .215, r)]],
    'U': [[(0, 0, R), (W, 0, R), (W, H, .03), (W - STEM, H, .03), (W - STEM, BAR, r), (STEM, BAR, r), (STEM, H, .03), (0, H, .03)]],
    'T': [[(.5 - STEM / 2, 0, .02), (.5 + STEM / 2, 0, .02), (.5 + STEM / 2, H - BAR, r), (W, H - BAR, .04), (W, H, .04), (0, H, .04), (0, H - BAR, .04), (.5 - STEM / 2, H - BAR, r)]],
    'O': [[(0, 0, R), (W, 0, R), (W, H, R), (0, H, R)], [(STEM, BAR, r), (W - STEM, BAR, r), (W - STEM, H - BAR, r), (STEM, H - BAR, r)]],
    'N': [[(0, 0, .02), (STEM - .01, 0, .02), (STEM - .01, H - .20, .01), (W - .29, 0, .05), (W, 0, R), (W, H, .02), (W - STEM + .01, H, .02), (W - STEM + .01, .20, .01), (.29, H, .05), (0, H, R)]],
    'G': [[(0, 0, R), (W, 0, R), (W, .345, .06), (.42, .345, .04), (.42, .245, .04), (W - STEM, .245, .012), (W - STEM, BAR, r), (STEM, BAR, r), (STEM, H - BAR, r), (W - .07, H - BAR, .03), (W - .01, H, .06), (0, H, R)]],
}


def soft(points, scale, least=3):
    """An outline in metres from points (x, y, corner radius); small corners get fewer points than large ones, but at least so many."""
    p = [np.array(q, float) * scale for q in points]
    return join(*(corner(p[i - 1][:2], b[:2], p[(i + 1) % len(p)][:2], b[2], n=int(np.clip(3 + b[2] / .0016, least, 9))) for i, b in enumerate(p)))


def solid(name, outlines, low, high, edge, material, shrink=0.0):
    """Outlines in metres as a raised piece from low to high with rounded edges, as a mesh without its hidden lower side. Not yet on the bus."""
    curve = bpy.data.curves.new(name, 'CURVE'); curve.dimensions, curve.fill_mode = '2D', 'BOTH'
    for o in outlines:
        spline = curve.splines.new('POLY'); spline.points.add(len(o) - 1); spline.use_cyclic_u = True
        spline.points.foreach_set('co', np.concatenate([o, np.zeros((len(o), 1)), np.ones((len(o), 1))], 1).ravel())
    curve.extrude, curve.bevel_depth, curve.bevel_resolution, curve.offset = (high - low) / 2 - edge, edge, 2 if edge > .0005 else 0, -edge - shrink
    obj = bpy.data.objects.new(name, curve); bpy.context.scene.collection.objects.link(obj)
    data = bpy.data.meshes.new_from_object(obj); bpy.data.objects.remove(obj)
    v = np.empty(3 * len(data.vertices), 'f4'); data.vertices.foreach_get('co', v); v = v.reshape(-1, 3); v[:, 2] += (low + high) / 2
    faces = [tuple(p.vertices) for p in data.polygons if (v[p.vertices, 2] > low + edge * 1.01).any()]; bpy.data.meshes.remove(data)
    used = np.unique(np.concatenate(faces)); return v[used], [tuple(np.searchsorted(used, f).tolist()) for f in faces], material


def on_body(name, v, faces, material, surface):
    p = shell.point(v[:, 0], v[:, 1], (surface(v[:, 0], v[:, 1]) if callable(surface) else surface) + v[:, 2])
    return kit.sharp(kit.mesh(name, p.tolist(), faces, material, smooth=True), 32)


def write(name, word, left, right, middle, height, surface, thick=.009):
    """The word on the body from s = left to right, its middle at the height t. surface is the lift of the body there, a number or a function."""
    width = height / H; pitch = (right - left - width) / (len(word) - 1); made = {}
    for i, letter in enumerate(word):
        for part, least, args in (('front', 9, (.0025, thick, .0009, 'chrome')), ('base', 3, (-.002, .0030, .0003, 'plastic_black', .0006))):       # with fewer points the chrome shows its triangles
            outlines = [soft(o, width, least) + (left + i * pitch, middle - height / 2) for o in GLYPHS[letter]]
            v, faces, material = solid(f'{name}_{part}{i}', outlines, *args)
            made.setdefault(part, []).append(on_body(f'{name}_{part}{i}', v, faces, material, surface))
    return [kit.join(f'{name}_{part}', objects) for part, objects in made.items()]


def glyphs(line, resolution=3, font=None):
    """Points (x, y) and faces of a line of text, in units of the font: the one that comes with Blender, or a file."""
    curve = bpy.data.curves.new('text', 'FONT'); curve.body, curve.resolution_u = line, resolution; obj = bpy.data.objects.new('text', curve); bpy.context.scene.collection.objects.link(obj)
    if font:
        curve.font = bpy.data.fonts.load(str(font), check_existing=True)
    data = bpy.data.meshes.new_from_object(obj.evaluated_get(bpy.context.evaluated_depsgraph_get())); bpy.data.objects.remove(obj)
    v = np.empty(3 * len(data.vertices), 'f4'); data.vertices.foreach_get('co', v); v = v.reshape(-1, 3)[:, :2]; faces = [tuple(p.vertices) for p in data.polygons]; bpy.data.meshes.remove(data)
    return v, faces


def text(name, line, middle, height, material, lift, width=None):
    """A printed line of text on the body, flat and sharp at any distance: in Inter, which comes with Blender, its capitals as high as height, its middle at (s, t).
    width: the line is squeezed or stretched to it."""
    line = line.translate({ord('I'): 0x399, ord('l'): 0x399})      # this Inter draws I with serifs and l with a tail; the Greek capital iota is a plain stroke of the same height
    v, faces = glyphs(line, font=bpy.utils.system_resource('DATAFILES', path='fonts') + '/Inter.woff2')
    low, high = v.min(0), v.max(0); scale = height / .509; across = scale if width is None else width / (high[0] - low[0]); v = (v - ((low[0] + high[0]) / 2, .2545)) * (across, scale) + middle
    return kit.mesh(name, shell.point(*v.T, lift).tolist(), faces, material, smooth=True)


def arc(cx, cy, rx, ry, start, end, n=40):
    """Points of an ellipse between two angles in degrees."""
    a = np.radians(np.linspace(start, end, n)); return np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a)], 1)


# Badges at the rear, in millimetres: where the letter begins, then its outlines like in GLYPHS or as plain points
BADGES = {
    'C12PRO': [
        (0, [[(0, 0, 9), (66, 0, 1.5), (66, 13, 1.5), (18, 13, 4), (18, 41, 4), (66, 41, 1.5), (66, 55, 1.5), (0, 55, 14)]]),
        (68, [[(19, 0, 1), (36, 0, 1), (36, 55, 1.5), (21, 55, 3), (0, 38, 1), (0, 26, 1), (19, 36, 1)]]),
        (107, [[(0, 0, 1), (58, 0, 1), (58, 13, 1), (18, 13, 3), (18, 18, 4), (58, 25, 9), (58, 55, 13), (2, 55, 6), (2, 40, 1), (41, 40, 3), (41, 33, 3), (0, 26, 9)]]),
        (171, [[(0, 0, .8), (8.5, 0, .8), (8.5, 9, 1.5), (36, 9, 7), (36, 36, 7), (0, 36, 2)], [(8.5, 17, 1.5), (27.5, 17, 2.5), (27.5, 28, 2.5), (8.5, 28, 1.5)]]),
        (211, [[(0, 0, .8), (8.5, 0, .8), (8.5, 9, 1.5), (27, 9, 1.5), (27, 0, .8), (35.5, 0, .8), (35.5, 36, 7), (0, 36, 2)], [(8.5, 17, 1.5), (27, 17, 1.5), (27, 28, 2.5), (8.5, 28, 1.5)]]),
        (250, [[(0, 0, 7), (37, 0, 7), (37, 36, 7), (0, 36, 7)], [(8.5, 8, 2.5), (28.5, 8, 2.5), (28.5, 28, 2.5), (8.5, 28, 2.5)]])],
    'yutong': [
        (0, [[(25, 0, .8), (42, 0, .8), (42, 18, 2), (67, 47, .8), (47, 47, .8), (33.5, 30.5, 2), (20, 47, .8), (0, 47, .8), (25, 18, 2)]]),
        (67.6, [[(0, 0, 20), (50, 0, 20), (50, 47, .8), (34.5, 47, .8), (34.5, 11.5, 8), (15.5, 11.5, 8), (15.5, 47, .8), (0, 47, .8)]]),
        (118.4, [[(17.5, 0, .8), (33.5, 0, .8), (33.5, 34, 1), (50, 34, .8), (50, 47, .8), (0, 47, .8), (0, 34, .8), (17.5, 34, 1)]]),
        (163, [arc(35, 23.5, 35, 24.5, 0, 360, 72)[:-1], arc(35, 23.5, 18.5, 12.5, 0, 360, 60)[:-1]]),
        (234, [[(0, 0, .8), (15, 0, .8), (15, 26, 1), (41, 0, 1.5), (58, 0, .8), (58, 47, .8), (43, 47, .8), (43, 21, 1), (17, 47, 1.5), (0, 47, .8)]]),
        (294, [np.concatenate([arc(36, 23.5, 36, 24.5, 38, 342, 60), [(75, 26), (40, 26), (40, 15.5), (56, 15.5)], arc(36, 23.5, 19.5, 12.5, -48, -322, 44)])])]}


def badge(name, word, left, low, surface, thick=.0070, material='chrome'):
    """A chrome badge from s = left on, its lower edge at the height low. Its face is a little round from top to bottom; the lower half is darkened with a sharp
    edge, like chrome that mirrors the sky and the ground: the hangar is light all around."""
    made = []
    for i, (start, outlines) in enumerate(BADGES[word]):
        o = [(np.asarray(q, float) / 1000 if np.shape(q)[1] == 2 else soft(q, .001, 9 if material == 'chrome' else 3)) + (left + start / 1000, low) for q in outlines]
        low_t, high_t = o[0][:, 1].min(), o[0][:, 1].max(); edges = [np.concatenate([q, q[:1]]) for q in o]

        def face(s, t):
            d = np.minimum.reduce([distance(e, s, t) for e in edges]); k = (2 * t - low_t - high_t) / (high_t - low_t)
            return surface(s, t) + thick - .0026 * k ** 2 - .0008 * (1 - np.clip(d / .0008, 0, 1)) ** 2
        x0, x1 = o[0][:, 0].min(), o[0][:, 0].max(); middle = low_t + .52 * (high_t - low_t); split = [(x, middle + d) for d in (-.0004, .0004) for x in np.arange(x0, x1, .0012)]
        letter = patch(f'{name}{i}', o[0], material, face, step=.003 if material == 'chrome' else .012, holes=o[1:], flange=thick, h=4e-4, rows=(.0004, .0009) if material == 'chrome' else (), extra=split if material == 'chrome' else ())
        s, t = (v.ravel() for v in np.meshgrid(np.arange(x0, x1, .002), np.concatenate([np.arange(middle - .0004, low_t - .001, -.002), np.arange(middle + .0004, high_t + .001, .002)])))
        if material != 'chrome':
            made.append(letter); continue
        made.append(kit.tone(letter, shell.point(s, t, face(s, t)), np.where(t > middle, 1.0, .26 + .30 * np.clip((middle - t) / (middle - low_t), 0, 1) ** 2)))
    return kit.join(name, made)
