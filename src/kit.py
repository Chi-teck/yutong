"""Small helpers for the part scripts. All positions are bus axes in metres (see sizes.py)."""
import math
import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
import cabart
import materials


def mesh(name, verts, faces, material, smooth=False):
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    data.validate()
    data.materials.append(materials.get(material))
    data.polygons.foreach_set('use_smooth', [smooth] * len(data.polygons))
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def uvs(obj, places):
    """Gives every point its place in a picture: a function of the points (n, 3), or a list of (u, v), from the lower left corner of the picture."""
    if callable(places):
        places = places(np.array([v.co for v in obj.data.vertices]))
    corner = np.empty(len(obj.data.loops), 'i4'); obj.data.loops.foreach_get('vertex_index', corner)
    obj.data.uv_layers.new(name='UVMap').data.foreach_set('uv', np.asarray(places, 'f4')[corner].ravel())
    return obj


def picture(name, corners, what, material='in_picture', cells=(1, 1)):
    """A flat piece with one of the things of cab.png on it. corners: its upper left, upper right, lower right and lower left corner in space, as seen by the reader. what: a name in cabart.PLACES.
    cells: how often it is divided, for pieces that light falls on unevenly."""
    a, b, c, d = np.asarray(corners, float); (x0, y0, x1, y1), n, m = cabart.PLACES[what], *cells; i, j = (g.ravel() for g in np.meshgrid(np.arange(n + 1), np.arange(m + 1))); u, v = (i / n)[:, None], (j / m)[:, None]
    p = (a * (1 - u) + b * u) * (1 - v) + (d * (1 - u) + c * u) * v; q = lambda i, j: j * (n + 1) + i
    o = mesh(name, p.tolist(), [(q(i, j), q(i, j + 1), q(i + 1, j + 1), q(i + 1, j)) for j in range(m) for i in range(n)], material)
    return uvs(o, np.hstack([x0 + .5 + (x1 - x0 - 1) * u, cabart.SIZE - (y0 + .5 + (y1 - y0 - 1) * v)]) / cabart.SIZE)


def bevel(obj, width, segments=3):
    m = obj.modifiers.new('bevel', 'BEVEL')
    m.width, m.segments, m.limit_method = width, segments, 'ANGLE'
    return obj


def box(name, x, y, z, material, round=0.0):
    """x, y and z are (from, to) pairs."""
    (x0, x1), (y0, y1), (z0, z1) = sorted(x), sorted(y), sorted(z)
    v = [(a, b, c) for a in (x0, x1) for b in (y0, y1) for c in (z0, z1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    o = mesh(name, v, f, material)
    return bevel(o, round) if round else o


def prism(name, outline, y, material, round=0.0):
    """A side outline [(x, z), ...] stretched across the bus between the two y values."""
    y0, y1 = sorted(y)
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(outline, [*outline[1:], outline[0]]))
    if area < 0:
        outline = outline[::-1]
    n = len(outline)
    v = [(x, y0, z) for x, z in outline] + [(x, y1, z) for x, z in outline]
    f = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
    f += [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)]
    o = mesh(name, v, f, material)
    return bevel(o, round) if round else o


def turned(name, centre, profile, material, sign=1, segments=72, angle=35, axis=None):
    """A round part whose axis points to the front. The profile is a list of (radius, x) from the outside at the back, over
    the front, to the middle; x counts from the centre. Edges sharper than angle (degrees) stay sharp.
    axis: another direction to point to; the centre is then the exact place, on either side of the bus."""
    cx, cy, cz = centre; n = segments; v, f, rows = [], [], []
    for r, x in profile:
        rows.append([len(v)] * n if r == 0 else [len(v) + i for i in range(n)])
        v += [(cx + x, sign * cy, cz)] if r == 0 else [(cx + x, sign * cy + r * math.cos(2 * math.pi * i / n), cz + r * math.sin(2 * math.pi * i / n)) for i in range(n)]
    for a, b in zip(rows, rows[1:]):
        for i in range(n):
            j = (i + 1) % n; f.append(tuple(dict.fromkeys((a[i], a[j], b[j], b[i]))))
    if axis is not None:
        a = Vector(axis).normalized(); side = Vector((1, 0, 0) if abs(a.z) > .99 else (0, 0, 1)).cross(a).normalized(); up = a.cross(side); c = Vector((cx, sign * cy, cz))
        v = [c + a * (x - cx) + side * (y - sign * cy) + up * (z - cz) for x, y, z in v]
    return sharp(mesh(name, v, f, material, smooth=True), angle)


def sharp(obj, angle):
    obj.data.set_sharp_from_angle(angle=math.radians(angle))
    return obj


def tone(obj, places, values):
    """Makes parts of an object lighter or darker in the page: every point takes the value (1: as it is) of the nearest of the places. It goes into its openness, see bus.py."""
    tree = KDTree(len(places))
    for i, p in enumerate(places):
        tree.insert(p, i)
    tree.balance()
    obj.data.attributes.new('tone', 'FLOAT', 'POINT').data.foreach_set('value', [values[tree.find(v.co)[1]] for v in obj.data.vertices])
    return obj


def bright(objects, least):
    """Parts inside a lamp: their openness in the page starts at least, not at 0, because light also comes in through the reflectors."""
    for o in objects:
        o['open_from'] = least


def join(name, objects):
    """Makes one object of several with the same material: fewer to draw."""
    bpy.ops.object.select_all(action='DESELECT')
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    objects[0].name = name
    return objects[0]


def both_sides(make):
    """Calls make(sign, suffix) for the left (+1, 'L') and the right side (-1, 'R')."""
    for sign, suffix in ((1, 'L'), (-1, 'R')):
        make(sign, suffix)
