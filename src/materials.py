"""Materials by name. Parts call get('paint_blue') and never make their own.

Everything here survives the export to glTF: base colour, metallic, roughness, coat, transmission and emission.
"""
from pathlib import Path

import bpy

#            colour     metallic roughness  extra Principled inputs
TABLE = {
    'paint_blue':    ('#1456CF', 0.0, 0.5, {'Coat Weight': 1.0, 'Coat Roughness': 0.03, 'Specular IOR Level': 0.0}),     # only the coat shines
    'paint_white':   ('#F2F3F5', 0.0, 0.5, {'Coat Weight': 1.0, 'Coat Roughness': 0.03, 'Specular IOR Level': 0.0}),
    'paint_silver':  ('#E6E8E9', 0.85, 0.34, {'Coat Weight': 1.0, 'Coat Roughness': 0.03}),
    'panel_black':   ('#050506', 0.0, 0.03, {}),      # glossy black around the glass
    'glass_dark':    ('#000000', 0.0, 0.03, {}),      # side windows: see-through but dark
    'glass_clear':   ('#000000', 0.0, 0.03, {}),      # driver's window, front door: see-through, see prepareBus in page/hangar.js
    'glass_screen':  ('#000000', 0.0, 0.03, {}),      # windscreen: the same with a blue-green band at the top
    'glass_rear':    ('#000000', 0.0, 0.03, {}),      # rear window: less dark
    'chrome':        ('#E6E8EA', 1.0, 0.08, {}),
    'chrome_soft':   ('#E6E8EA', 1.0, 0.15, {}),      # the bar above the rear plate: blurs the thin beams of the roof
    'plastic_black': ('#1B1C1D', 0.0, 0.50, {}),
    'plastic_gloss': ('#0C0C0D', 0.0, 0.20, {}),      # strip below the rear bumper
    'exhaust':       ('#5C5854', 0.9, 0.40, {}),
    'paint_matt_mesh': ('#1250C2', 0.0, 0.5, {'Coat Weight': 0.6, 'Coat Roughness': 0.28, 'Specular IOR Level': 0.0}),      # the same as paint_blue_mesh, for the grilles on the sides, which shine less
    'paint_blue_mesh': ('#1456CF', 0.0, 0.5, {'Coat Weight': 1.0, 'Coat Roughness': 0.03, 'Specular IOR Level': 0.0}),      # sheet full of small holes, see HOLES in page/hangar.js
    'plastic_grain': ('#3B3D40', 0.0, 0.55, {}),      # trim around the fog lamps
    'shadow_black':  ('#040405', 0.0, 1.0, {'Specular IOR Level': 0.0}),      # bottom of gaps, inside of the wheel arches: never shines
    'rubber':        ('#3C3C3D', 0.0, 0.75, {}),
    'tyre':          ('#3C3C3D', 0.0, 0.62, {'Normal Map': 'tyre.png'}),      # the relief comes from tyre.py
    'lining':        ('#1C1D1E', 0.0, 0.70, {}),      # inside of the wheel arches, mud flaps
    'wheel_steel':   ('#A9ADB1', 0.3, 0.45, {}),      # the wheel itself, seen through the openings of the cover
    'badge_blue':    ('#173C9C', 0.0, 0.12, {}),      # middle of the wheel covers
    'lamp_red':      ('#980A13', 0.0, 0.10, {}),
    'lamp_red_lens': ('#8C0910', 0.0, 0.12, {}),      # red face of the tail lamps, darker in places, see rear_lamps.py
    'lamp_red_bright': ('#D8121A', 0.55, 0.28, {'Specular IOR Level': 0.1}),      # reflectors behind red plastic
    'lamp_clear':    ('#74797D', 0.5, 0.12, {'Coat Weight': 1.0, 'Coat Roughness': 0.03}),      # clear plastic over a dark ground
    'lamp_rim':      ('#4A373D', 0.0, 0.10, {}),      # dark border of the tail lamps
    'lamp_orange':   ('#E8720C', 0.0, 0.20, {}),
    'lamp_amber':    ('#F2A02A', 0.0, 0.20, {}),      # turn signals and reflectors on the sides
    'lamp_amber_prism': ('#F2A02A', 0.0, 0.16, {}),
    'lamp_orange_prism': ('#F5901A', 0.0, 0.16, {}),      # orange reflectors: the pattern of small prisms is drawn in the page, see PRISMS in page/hangar.js
    'sign_white':    ('#F1F2F0', 0.0, 0.35, {}),      # stickers and lettering on the sides
    'sign_red':      ('#B0141C', 0.0, 0.40, {}),
    'sign_blue':     ('#1B4E9B', 0.0, 0.40, {}),
    'sign_black':    ('#121317', 0.0, 0.38, {}),      # signs of the number plates
    'plate_yellow':  ('#FFC20E', 0.0, 0.40, {'Emission Color': '#FFC20E', 'Emission Strength': 0.25}),      # their film throws light back, so it is brighter than paint
    'lamp_white':    ('#D5DADD', 0.0, 0.12, {}),      # front marker lamps on the roof
    'lamp_silver':   ('#E4E8EB', 1.0, 0.13, {}),      # silvered plastic inside the lamps
    'lamp_smoke':    ('#101214', 0.0, 0.10, {}),      # dark outer end of the headlight
    'lamp_mirror':   ('#F2F4F6', 1.0, 0.05, {}),      # reflectors
    'lamp_lens':     ('#85888B', 0.0, 0.02, {'Coat Weight': 1.0, 'Coat Roughness': 0.02}),      # the glass ball of the headlight
    'lamp_guide':    ('#C9D0D5', 0.3, 0.10, {'Coat Weight': 1.0, 'Coat Roughness': 0.03}),      # clear plastic that is not lit
    'lamp_dark':     ('#4A4E52', 0.7, 0.30, {}),      # walls of the openings
    'lamp_lit':      ('#FFFFFF', 0.0, 0.30, {'Emission Color': '#F1F6FF', 'Emission Strength': 1.3}),      # daytime running light
    # Inside the bus: names start with in_, their light is worked out separately, see openness() in bus.py
    'in_light':      ('#C3C7C4', 0.0, 0.60, {}),      # light grey-green trim of walls, pillars, ceiling
    'in_grey':       ('#8A8F92', 0.0, 0.55, {}),      # lower part of the dashboard, console, box in front of the front door
    'in_top':        ('#3C3F43', 0.0, 0.60, {}),      # upper side of the dashboard, dark grey
    'in_black':      ('#1A1B1D', 0.0, 0.50, {}),      # panels of the dashboard, plastic of seat and steering wheel
    'in_gloss':      ('#0A0B0C', 0.0, 0.12, {}),      # black strip, frames of the screens
    'in_deep':       ('#050506', 0.0, 0.90, {'Specular IOR Level': 0.1}),      # openings, slots
    'in_rubber':     ('#26272A', 0.0, 0.80, {}),      # floor mats, pedals, bellows
    'in_leather':    ('#2A2C2F', 0.0, 0.48, {}),      # leather of the driver's seat, gear lever boot, rim of the steering wheel
    'in_silver':     ('#C9CDD0', 0.85, 0.30, {}),     # satin frames and trim
    'in_chrome':     ('#E2E4E6', 1.0, 0.15, {}),
    'in_red':        ('#C81E1C', 0.0, 0.35, {}),
    'in_yellow':     ('#E8B010', 0.0, 0.40, {}),
    'in_mirror':     ('#B8C0C6', 1.0, 0.04, {}),
    'in_blue':       ('#1470CC', 0.0, 0.85, {}),      # curtains
    'in_seat_blue':  ('#2450B8', 0.0, 0.50, {}),      # head rests
    'in_seat':       ('#FFFFFF', 0.0, 0.85, {'Picture': 'seat.png'}),        # passengers' seats: short blue lines on black, a tile
    'in_hide':       ('#44474B', 0.0, 0.46, {}),      # leather of the passengers' seats, dark grey
    'in_rack':       ('#C3C7C4', 0.0, 0.60, {}),      # undersides of the luggage racks, the same as in_light but never quite dark
    'in_grip':       ('#A3A9AB', 0.0, 0.45, {}),      # grips, armrests and legs of the passengers' seats
    'in_brake':      ('#E02430', 0.0, 0.18, {'Emission Color': '#E02430', 'Emission Strength': 0.15}),      # brake light behind the rear window: edges and bars of red plastic. It is off, but shines a little by itself against the dark glass
    'in_brake_prism': ('#E4202C', 0.0, 0.16, {'Emission Color': '#E4202C', 'Emission Strength': 0.30}),     # its bright ends, with the pattern of a reflector
    'in_brake_led':  ('#7E2029', 0.0, 0.18, {}),      # the row of small lights
    'in_brake_dark': ('#5A141C', 0.0, 0.30, {}),      # its middle, where the lights are
    'in_brake_case': ('#17181A', 0.0, 0.45, {}),
    'in_lamp':       ('#FFFFFF', 0.0, 0.40, {'Emission Color': '#F4F8FF', 'Emission Strength': 1.6}),      # light strips along the ceiling; how much they light the saloon is LAMPS in bus.py
    'in_warm':       ('#F0B060', 0.0, 0.40, {'Emission Color': '#FFB45A', 'Emission Strength': 0.9}),      # reading lamps
    'in_night':      ('#2040F0', 0.0, 0.40, {'Emission Color': '#2A48FF', 'Emission Strength': 1.0}),      # small blue lamps between the light strips
    'in_fabric':     ('#FFFFFF', 0.0, 0.85, {'Picture': 'fabric.png'}),      # driver's seat with zigzag stitching, a tile
    'in_wood':       ('#FFFFFF', 0.0, 0.42, {'Picture': 'wood.png'}),        # floor, a tile
    'in_picture':    ('#FFFFFF', 0.0, 0.35, {'Picture': 'cab.png'}),         # switches, stickers and other printed things in the cab
    'in_lit':        ('#FFFFFF', 0.0, 0.20, {'Picture': 'cab.png', 'Lit': 0.9}),      # the same picture, but shining by itself: screens and gauges
    'clear_brake':   ('#000000', 0.0, 0.02, {'Alpha': 0.08, 'IOR': 1.7}),      # cover of the brake light; main.js draws it before the rear window
    'clear_cover':   ('#000000', 0.0, 0.02, {'Alpha': 0.08, 'IOR': 1.7}),      # only its reflections show, see prepareBus in page/hangar.js
}


def linear(hex_colour):
    c = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c] + [1.0]


def get(name):
    found = bpy.data.materials.get(name)
    if found:
        return found
    colour, metallic, roughness, extra = TABLE[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    node = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    extra = dict(extra); picture, shown, lit = (extra.pop(k, None) for k in ('Normal Map', 'Picture', 'Lit'))
    if shown:                                             # the object needs UVs
        image = m.node_tree.nodes.new('ShaderNodeTexImage'); image.image = bpy.data.images.load(str(Path(__file__).parent / shown), check_existing=True)
        m.node_tree.links.new(image.outputs['Color'], node.inputs['Base Color'])
        if lit:
            m.node_tree.links.new(image.outputs['Color'], node.inputs['Emission Color']); node.inputs['Emission Strength'].default_value = lit
    if picture:
        image, turn = m.node_tree.nodes.new('ShaderNodeTexImage'), m.node_tree.nodes.new('ShaderNodeNormalMap')
        image.image = bpy.data.images.load(str(Path(__file__).parent / picture)); image.image.colorspace_settings.name = 'Non-Color'
        m.node_tree.links.new(image.outputs['Color'], turn.inputs['Color']); m.node_tree.links.new(turn.outputs['Normal'], node.inputs['Normal'])
    for key, value in {'Base Color': colour, 'Metallic': metallic, 'Roughness': roughness, **extra}.items():
        node.inputs[key].default_value = linear(value) if isinstance(value, str) else value
    return m
