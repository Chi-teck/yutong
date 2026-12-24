"""Blender side of the build: makes the bus from parts/*.py. Started by build.py and compare.py, not by hand.

blender --background --factory-startup --python bus.py -- glb OUT.glb [parts]
blender --background --factory-startup --python bus.py -- render OUT_DIR LS,F,... [parts]
"""
import importlib
import json
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE / 'parts')]
sys.dont_write_bytecode = True
import kit
import materials


def build(only):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for script in sorted((HERE / 'parts').glob('*.py')):
        if not only or script.stem in only:
            importlib.import_module(script.stem).build()
    groups = {}                                                # everything of one material inside the bus becomes one object: fewer to draw
    for o in list(bpy.context.scene.objects):
        if o.type == 'MESH' and o.data.materials[0].name.startswith('in_'):
            for m in [m.name for m in o.modifiers]:
                bpy.context.view_layer.objects.active = o; bpy.ops.object.modifier_apply(modifier=m)
            groups.setdefault(o.data.materials[0].name, []).append(o)
    if os.environ.get('QUICK'):
        names = {}
        for o in sum(groups.values(), []):
            k = o.name.split('.')[0]; names[k] = names.get(k, 0) + sum(len(p.vertices) - 2 for p in o.data.polygons)
        print('triangles inside:', sum(names.values()), sorted(names.items(), key=lambda i: -i[1])[:22])
    for name, objects in groups.items():
        kit.join(name, objects)


def openness():
    """How much of its surroundings every point sees, from 0 to 1: dark corners in the page. Stored with the points as _OPEN.

    A tiny triangle in the middle of every face is baked, seen by nothing else, and a point takes the average of the faces around it.
    Measured at the points themselves, the darkness of a narrow gap would run along the thin triangles next to it.
    Inside the bus (materials in_...) it is the light that comes in through the glass and is thrown back by walls and seats, compared with a place in the open."""
    scene = bpy.context.scene
    bpy.ops.object.select_all(action='SELECT')
    bpy.context.view_layer.objects.active = scene.objects[0]
    bpy.ops.object.convert(target='MESH')                      # with all modifiers applied
    objects = [o for o in scene.objects if o.type == 'MESH']
    clear = [o for o in objects if o.data.materials[0].name.startswith('clear')]      # they do not shade what is behind them
    for o in clear:
        for ray in ('diffuse', 'glossy', 'shadow'):
            setattr(o, 'visible_' + ray, False)
    bpy.ops.mesh.primitive_plane_add(size=60)                  # the floor also closes off the lower parts
    floor = bpy.context.object
    floor.data.materials.append(materials.get('plastic_grain'))
    scene.render.engine = 'CYCLES'
    scene.world = bpy.data.worlds.new('open')
    scene.world.light_settings.distance = 2.0
    inside = [o for o in objects if o.data.materials[0].name.startswith('in_')]
    measure_light([o for o in objects if o not in inside], 48, type='AO')
    if inside:
        scene.world.use_nodes = True
        scene.world.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1)
        for name, passes in {'glass_clear': .82, 'glass_screen': .82, 'glass_dark': .45, 'glass_rear': .55}.items():
            if name in bpy.data.materials:                     # only for this measurement: a pane that lets a part of the light through
                tree = bpy.data.materials[name].node_tree; pane = tree.nodes.new('ShaderNodeBsdfTransparent'); pane.inputs[0].default_value = (passes,) * 3 + (1,)
                end = next(n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL'); before = end.inputs[0].links[0].from_socket
                tree.links.new(pane.outputs[0], end.inputs[0]); panes.append((tree, before, end, pane))
        shine = {name: next(n for n in bpy.data.materials[name].node_tree.nodes if n.type == 'BSDF_PRINCIPLED').inputs['Emission Strength'] for name in LAMPS if name in bpy.data.materials}; shown = {name: i.default_value for name, i in shine.items()}
        for name, i in shine.items():                          # the page only shows how bright a lamp looks, here it lights the saloon
            i.default_value = LAMPS[name]
        scene.cycles.max_bounces, scene.cycles.diffuse_bounces, scene.cycles.transparent_max_bounces = 6, 6, 12
        measure_light(inside, 1536, type='DIFFUSE', pass_filter={'DIRECT', 'INDIRECT'})      # with fewer, single points turn out too bright by chance: pale patches on the white lining
        for tree, before, end, pane in panes:
            tree.links.new(before, end.inputs[0]); tree.nodes.remove(pane)
        for name, i in shine.items():
            i.default_value = shown[name]
    bpy.data.objects.remove(floor)


panes = []
LAMPS = {'in_lamp': 13, 'in_warm': 6}                          # light of the lamps in the saloon, compared with the sky outside


def measure_light(objects, samples, **how):
    """Bakes the light for these objects and stores it with their points."""
    if not objects:
        return
    places, normals, corners_of, areas = [], [], [], []
    for o in objects:
        o.data.calc_loop_triangles()
        p, t, n, a = np.empty(3 * len(o.data.vertices), 'f4'), *(np.empty(k * len(o.data.loop_triangles), kind) for k, kind in ((3, 'i4'), (3, 'f4'), (1, 'f4')))
        o.data.vertices.foreach_get('co', p)
        o.data.loop_triangles.foreach_get('vertices', t)
        o.data.loop_triangles.foreach_get('normal', n)
        o.data.loop_triangles.foreach_get('area', a)
        turn = np.array(o.matrix_world)
        places.append(p.reshape(-1, 3)[t.reshape(-1, 3)].mean(1) @ turn[:3, :3].T + turn[:3, 3])
        normals.append(n.reshape(-1, 3) @ turn[:3, :3].T)
        corners_of.append(t.reshape(-1, 3))
        areas.append(a)
    p, n = np.concatenate(places), np.concatenate(normals)
    n = np.where(np.linalg.norm(n, axis=1, keepdims=True) > .5, n, [[0, 0, 1.]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    u = np.cross(n, np.where(np.abs(n[:, 2:]) < .9, [[0, 0, 1.]], [[1., 0, 0]]))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    q = p + n * .003
    corners = np.stack([q + 5e-4 * u, q - 3e-4 * u + 4e-4 * np.cross(n, u), q - 3e-4 * u - 4e-4 * np.cross(n, u)], 1)
    probes = kit.mesh('probes', corners.reshape(-1, 3).tolist(), np.arange(3 * len(p)).reshape(-1, 3).tolist(), 'plastic_black')
    for ray in ('camera', 'diffuse', 'glossy', 'transmission', 'shadow'):
        setattr(probes, 'visible_' + ray, False)
    probes.data.color_attributes.new('open', 'FLOAT_COLOR', 'POINT')
    probes.data.color_attributes.active_color_index = 0
    bpy.context.scene.cycles.samples = max(8, samples // 6) if os.environ.get('QUICK') else samples      # QUICK=1: rough light for test builds
    bpy.ops.object.select_all(action='DESELECT')
    probes.select_set(True)
    bpy.context.view_layer.objects.active = probes
    bpy.ops.object.bake(target='VERTEX_COLORS', **how)
    light = np.empty(12 * len(p), 'f4')
    probes.data.color_attributes[0].data.foreach_get('color', light)
    light = light.reshape(-1, 3, 4)[..., 0].mean(1)
    bpy.data.objects.remove(probes)
    steps = 128 if how['type'] == 'AO' else 512
    for o, part, t, a in zip(objects, np.split(light, np.cumsum([len(x) for x in places])[:-1]), corners_of, areas):
        count = len(o.data.vertices)
        weight = np.bincount(t.ravel(), np.repeat(a + 1e-9, 3), count)
        value = np.bincount(t.ravel(), np.repeat((a + 1e-9) * part, 3), count) / np.maximum(weight, 1e-12)
        if 'tone' in o.data.attributes:
            tone = np.empty(count, 'f4'); o.data.attributes['tone'].data.foreach_get('value', tone); value = value * tone
        value = np.round((o.get('open_from', 0) + (1 - o.get('open_from', 0)) * value) * steps) / steps                    # few different values pack better
        o.data.attributes.new('_open', 'FLOAT', 'POINT').data.foreach_set('value', value.astype('f4'))
    print(f'openness {how["type"]}: {len(p)} faces, median {np.median(light):.2f}')


def export(path):
    openness()
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', export_attributes=True, export_yup=True, export_animations=False)
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(path).with_suffix('.blend')))


def render(out_dir, names):
    import measure
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples, scene.cycles.use_denoising = 24, True
    scene.render.resolution_x, scene.render.resolution_y = measure.W, measure.H
    scene.view_settings.view_transform = 'Standard'
    scene.world = bpy.data.worlds.new('grey')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs[0].default_value = (.75, .8, .85, 1)
    sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
    sun.data.energy, sun.data.angle, sun.rotation_euler = 1.5, .3, (.5, .3, 0)
    scene.collection.objects.link(sun)
    bpy.ops.mesh.primitive_plane_add(size=200)
    camera = bpy.data.objects.new('camera', bpy.data.cameras.new('camera'))
    scene.collection.objects.link(camera)
    scene.camera = camera
    photos = json.loads((HERE / 'photos.json').read_text())
    for name in names:
        p = photos[name]
        right, down, forward = measure.rotation(*p['yaw_pitch_roll'])
        camera.matrix_world = Matrix.Translation(p['position']) @ Matrix([right, -down, -forward]).transposed().to_4x4()
        camera.data.lens = p['focal_px'] / measure.W * camera.data.sensor_width
        scene.render.filepath = f'{out_dir}/{name}.png'
        bpy.ops.render.render(write_still=True)


command, target, *rest = sys.argv[sys.argv.index('--') + 1:]
if command == 'glb':
    build(rest[0].split(',') if rest else None)
    export(target)
else:
    build(rest[1].split(',') if len(rest) > 1 else None)
    render(target, rest[0].split(','))
