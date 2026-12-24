"""Works out the cameras of eight photos of the bus, named after the side they show, and the 3D position of the marked points.
The photos are not in the repository, only the pixel positions read from them.

Run: python3 measure.py          (writes photos.json and measured.json)
Then always run fit_shell.py and trace.py, in this order: this script overwrites the better cameras of fit_shell.py.

Axes, in metres: X to the front, Y to the left side of the bus, Z up; the origin is on the ground, in the middle of
the length and width. Known sizes from the specification fix the scale; everything else comes from the pixels in POINTS.
To measure something new, add a line to POINTS with its pixel position in two or more photos.
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
W, H = 1200, 800
FRONT_AXLE, REAR_AXLE, HUB_Z = 3.53, -2.82, 0.495

# name: first guess of the camera position and of the point it looks at
PHOTOS = {
    'LS': ((0, 13, 1.6), (0, 0, 1.6)),
    'RS': ((0, -13, 1.6), (0, 0, 1.6)),
    'F': ((11, 0, 1.6), (0, 0, 1.6)),
    'B': ((-11, 0, 1.6), (0, 0, 1.6)),
    'FR': ((11, -8, 1.5), (1, 0, 1.6)),
    'FL': ((11, 6, 1.5), (2, 0, 1.6)),
    'RR': ((-11, -6, 1.5), (-2, 0, 1.6)),
    'RL': ((-10, 9, 1.5), (-1, 0, 1.6)),
}

# A photo taken straight at a flat side says little about its focal length, so LS is held near 900 pixels.
FOCAL_SIGMA = np.array([20 if k == 'LS' else 300 for k in PHOTOS])
S = 0.03     # how far a lower side panel may be from half the width
FREE = 3.0
# name: ((x, y, z), (sigma x, y, z), {photo: (pixel x, pixel y)}); '~' at the start of a name marks a loose reading
L, R = 1.262, -1.262


def side(sign, x, z, sy=S, y=1.262):
    return (x, sign * y, z), (FREE, sy, FREE)


POINTS = {
    # wheels: hub badge; X and Z are known
    'hub_front_L': ((FRONT_AXLE, 1.17, HUB_Z), (.01, .08, .015), {'LS': (283.7, 488), 'FL': (710.3, 609), 'RL': (184, 562)}),
    'hub_rear_L': ((REAR_AXLE, 1.10, HUB_Z), (.01, .12, .015), {'LS': (833, 483.7), 'RL': (565.7, 598.3), 'FL': (1046, 580)}),
    'hub_front_R': ((FRONT_AXLE, -1.17, HUB_Z), (.01, .08, .015), {'RS': (856.3, 494.3), 'FR': (593.7, 576), 'RR': (1012, 619)}),
    'hub_rear_R': ((REAR_AXLE, -1.10, HUB_Z), (.01, .12, .015), {'RS': (330, 493), 'FR': (222.7, 557.3), 'RR': (771, 643)}),
    '~ground_front_L': ((FRONT_AXLE, 1.05, 0), (.03, .1, .005), {'LS': (286.7, 527.7)}),
    '~ground_rear_L': ((REAR_AXLE, 1.05, 0), (.03, .1, .005), {'LS': (836.7, 528.3)}),
    '~ground_front_R': ((FRONT_AXLE, -1.05, 0), (.03, .1, .005), {'RS': (858, 535)}),
    '~ground_rear_R': ((REAR_AXLE, -1.05, 0), (.03, .1, .005), {'RS': (333, 532.7)}),

    # left side
    'belt_rear_L': (*side(1, -5.8, 2.3), {'LS': (1111, 312.7), 'RL': (900.7, 325)}),
    'belt_front_L': (*side(1, 3.2, 2.3), {'LS': (316.7, 324), 'FL': (739.3, 341.7)}),
    'waist_rear_L': (*side(1, -5.8, 1.5), {'LS': (1112.7, 380.7), 'RL': (902.3, 445)}),
    'seam1_L': (*side(1, 4.2, 1.5), {'LS': (224, 388.3), 'FL': (644.7, 434)}),
    'seam2_L': (*side(1, 3, 1.5), {'LS': (335, 387.3), 'FL': (758.7, 446)}),
    'seam3_L': (*side(1, 2.2, 1.5), {'LS': (390, 387.3), 'FL': (805, 452.7)}),
    '~seam4_L': (*side(1, 1, 1.5), {'LS': (502, 386.7), 'FL': (885, 460)}),
    '~seam5_L': (*side(1, -1, 1.5), {'LS': (680, 384.3), 'FL': (985, 472), 'RL': (430, 455)}),
    'seam6_L': (*side(1, -1.9, 1.5), {'LS': (756.7, 383), 'RL': (494, 452.3)}),
    'seam7_L': (*side(1, -3.7, 1.5), {'LS': (911.7, 381.7), 'RL': (643, 450)}),
    'seam8_L': (*side(1, -4.6, 1.5), {'LS': (992.3, 381), 'RL': (735.3, 448.3)}),
    '~skirt8_L': (*side(1, -4.6, .35, .06), {'LS': (993, 500), 'RL': (736, 640)}),
    '~skirt_front_L': (*side(1, 4.8, .35, .06), {'LS': (175.7, 497.7), 'FL': (583.3, 643.3)}),
    'driver_panel_top_L': (*side(1, 4.8, 1.4), {'LS': (174.3, 399), 'FL': (583.3, 443)}),
    'driver_panel_mid_L': (*side(1, 4.8, .9), {'LS': (175, 453.3), 'FL': (583.3, 552.7)}),
    'oval_front_L': (*side(1, 4.5, 1), {'LS': (199, 442.7), 'FL': (614.3, 529.3)}),
    'marker_front_L': (*side(1, 4.5, .7), {'LS': (199.3, 472.3), 'FL': (614, 586.7)}),
    'oval_rear_L': (*side(1, -4.2, 1), {'LS': (955, 443.3), 'RL': (688.7, 544.7)}),
    'marker_rear_L': (*side(1, -4.2, .7), {'LS': (955.7, 471.7), 'RL': (689.3, 590.7)}),
    'marker_end_L': (*side(1, -5.8, .7), {'LS': (1106, 471.7), 'RL': (892.7, 610)}),
    'stud1_L': (*side(1, -2.2, 1.2), {'LS': (778.7, 411.7), 'RL': (512.3, 491.3)}),
    'stud2_L': (*side(1, -3.5, 1.2), {'LS': (888.7, 411), 'RL': (618.3, 492.3)}),
    'stud3_L': (*side(1, -3.8, .6), {'LS': (919, 477.3), 'RL': (648, 595.7)}),
    'stud4_L': (*side(1, -4.5, .6), {'LS': (985.7, 477.3), 'RL': (725.7, 603.3)}),
    'stud5_L': (*side(1, -4.7, .6), {'LS': (1000, 477.3), 'RL': (743.7, 605)}),
    'stud6_L': (*side(1, -5.8, .6), {'LS': (1106.7, 477.7), 'RL': (894.3, 620)}),
    'stud7_L': (*side(1, 4.2, 1.2), {'LS': (228.7, 415.3), 'FL': (651.7, 482.3)}),
    'stud8_L': (*side(1, 3, 1.2), {'LS': (328.3, 415), 'FL': (752.7, 488.3)}),
    'stud9_L': (*side(1, 2.9, .6), {'LS': (340.7, 477.3), 'FL': (764.3, 589)}),
    'stud10_L': (*side(1, 2.4, .6), {'LS': (384, 477.3), 'FL': (800.7, 587.7)}),
    'stud11_L': (*side(1, 5.4, .4, .06), {'LS': (121, 491.3), 'FL': (500.7, 633.3)}),
    'stud12_L': (*side(1, 5, .4, .06), {'LS': (162.3, 491.3), 'FL': (563.7, 627.3)}),
    '~grille_top_front_L': (*side(1, -5.1, 1.4), {'LS': (1040, 397.3), 'RL': (801.7, 475)}),
    '~grille_top_rear_L': (*side(1, -5.7, 1.4), {'LS': (1091.7, 397.3), 'RL': (873.3, 475.7)}),
    '~grille_low_front_L': (*side(1, -4.8, .6), {'LS': (1007.3, 480), 'RL': (755, 610)}),
    'pane4_low_L': (*side(1, -.4, 2.2), {'LS': (625, 320)}),
    'pane5_low_L': (*side(1, -2, 2.2), {'LS': (771.7, 318), 'RL': (513, 365)}),
    'pane6_low_L': (*side(1, -3.7, 2.2), {'LS': (909.3, 315.3), 'RL': (648.3, 350.7)}),
    'pane6_top_L': (*side(1, -3.7, 3.4, .1, 1.15), {'LS': (909.3, 219.3), 'RL': (654, 204)}),
    '~glass_top_rear_L': (*side(1, -5.7, 3.4, .1, 1.15), {'LS': (1101, 213.3), 'RL': (902.7, 156.7)}),
    'pillar_joint_out_L': (*side(1, -5.85, 3.3, .1, 1.15), {'LS': (1111, 227.7), 'RL': (904, 179.3)}),

    # right side
    'belt_rear_R': (*side(-1, -5.8, 2.3), {'RS': (100.7, 345), 'RR': (543.3, 302.3), 'FR': (107.7, 400)}),
    'belt_front_R': (*side(-1, 3.2, 2.3), {'RS': (818.3, 330), 'FR': (565, 336.7)}),
    'waist_rear_R': (*side(-1, -5.8, 1.5), {'RS': (100.7, 401.7), 'RR': (540, 444)}),
    'seam1_R': (*side(-1, -4.7, 1.5), {'RS': (195, 401.7), 'RR': (657.7, 462.7), 'FR': (149.3, 458.3)}),
    '~skirt1_R': (*side(-1, -4.7, .35, .06), {'RS': (195.7, 505)}),
    'seam2_R': (*side(-1, -3.8, 1.5), {'RS': (260.3, 401)}),
    'seam3_R': (*side(-1, -2, 1.5), {'RS': (394, 400)}),
    'middoor_top_rear_R': (*side(-1, -1.2, 2.2), {'RS': (464, 340.7), 'FR': (298.7, 377.3), 'RR': (866, 407)}),
    'middoor_top_front_R': (*side(-1, -.4, 2.2), {'RS': (534, 340), 'FR': (342.3, 370), 'RR': (900, 414)}),
    '~middoor_low_rear_R': (*side(-1, -1.2, .35, .06), {'RS': (466.7, 505), 'FR': (299, 576)}),
    '~middoor_low_front_R': (*side(-1, -.4, .35, .06), {'RS': (535, 505), 'FR': (341.7, 580)}),
    'seam4_R': (*side(-1, 1, 1.5), {'RS': (632.3, 397.3), 'FR': (411.7, 440)}),
    'seam5_R': (*side(-1, 2.2, 1.5), {'RS': (743.3, 395), 'FR': (497.3, 435)}),
    'seam6_R': (*side(-1, 2.9, 1.5), {'RS': (801.7, 394.3), 'FR': (545.7, 432.3)}),
    'seam7_R': (*side(-1, 4.2, 1.5), {'RS': (922.7, 392.7), 'FR': (657.3, 424.3)}),
    'frontdoor_top_rear_R': (*side(-1, 4.8, 1.4), {'RS': (977.7, 401.7), 'FR': (715, 435)}),
    '~frontdoor_low_rear_R': (*side(-1, 4.8, .35, .06), {'RS': (978.7, 508.3), 'FR': (715, 605)}),
    '~frontdoor_low_front_R': (*side(-1, 5.7, .35, .1), {'RS': (1066, 506.7), 'FR': (815, 608.3)}),
    'oval_rear_R': (*side(-1, -4.2, 1), {'RS': (227.3, 457), 'RR': (690, 576), 'FR': (164.7, 516.3)}),
    'marker_rear_R': (*side(-1, -4.2, .7), {'RS': (227.7, 482.7), 'RR': (688.3, 628.3), 'FR': (164.7, 544)}),
    'oval_front_R': (*side(-1, 4.5, 1), {'RS': (950, 448.3), 'FR': (685, 509)}),
    'marker_front_R': (*side(-1, 4.5, .7), {'RS': (950.3, 480.3), 'FR': (685.7, 559.3)}),
    'marker_end_R': (*side(-1, -5.8, .7), {'RS': (106.7, 483), 'RR': (541.3, 637.3), 'FR': (107.7, 542.3)}),
    'handle1_R': (*side(-1, -1.6, .7), {'RS': (428.3, 481), 'FR': (273.7, 546.3)}),
    'handle2_R': (*side(-1, .3, .7), {'RS': (585, 480.3), 'FR': (376.7, 550)}),
    'handle3_R': (*side(-1, 1.6, .7), {'RS': (687.7, 480.3), 'FR': (451.7, 552)}),
    'stud1_R': (*side(-1, -3.5, 1.2), {'RS': (279.3, 427.7), 'FR': (191.7, 483)}),
    'stud2_R': (*side(-1, -2.2, 1.2), {'RS': (373.7, 426.7), 'FR': (243, 481.7)}),
    'stud3_R': (*side(-1, 3, 1.2), {'RS': (807.7, 422), 'FR': (551, 470.7)}),
    'stud4_R': (*side(-1, 4.2, 1.2), {'RS': (916, 421), 'FR': (650, 467.3)}),
    'stud5_R': (*side(-1, 2.4, .6), {'RS': (751, 485.7), 'FR': (502, 561.7)}),
    'stud6_R': (*side(-1, 2.9, .6), {'RS': (795.7, 485.7), 'FR': (540.3, 562.7)}),
    'stud7_R': (*side(-1, -4.7, .6), {'RS': (190, 487.3), 'RR': (646.7, 641.3)}),
    'stud8_R': (*side(-1, -4.5, .6), {'RS': (201.3, 487.3), 'RR': (659.3, 640.7)}),
    'stud9_R': (*side(-1, -3.8, .6), {'RS': (255.3, 487.3), 'RR': (714.7, 636.7)}),
    '~grille_top_rear_R': (*side(-1, -5.7, 1.9), {'RS': (106.7, 363.3), 'RR': (551.7, 349.3)}),
    '~grille_top_front_R': (*side(-1, -5.6, 1.9), {'RS': (120, 363.3), 'RR': (567.3, 351.7)}),
    '~grille_low_front_R': (*side(-1, -5.4, 1.5), {'RS': (135, 395.7), 'RR': (589, 435)}),
    '~grille_low_rear_R': (*side(-1, -5.7, 1.5), {'RS': (107.3, 395.7), 'RR': (548.3, 426.7)}),
    'pane6_low_R': (*side(-1, -3.7, 2.2), {'RS': (260, 342.7), 'RR': (722.7, 358.3), 'FR': (185, 389.3)}),
    'pane5_low_R': (*side(-1, -2.2, 2.2), {'RS': (380, 340.7), 'FR': (248.3, 380.3)}),
    'pane4_low_R': (*side(-1, -.6, 2.2), {'RS': (516.7, 339), 'FR': (330, 369)}),
    '~pane3_low_R': (*side(-1, 1.1, 2.2), {'RS': (655, 333.3), 'FR': (430, 355.3)}),
    '~pane2_low_R': (*side(-1, 2.7, 2.2), {'RS': (798.3, 330.7), 'FR': (546, 339.5)}),
    'pane6_top_R': (*side(-1, -3.7, 3.4, .1, 1.15), {'RS': (260, 255.7), 'FR': (192.7, 293.3)}),
    'pane5_top_R': (*side(-1, -2.2, 3.4, .1, 1.15), {'RS': (379.3, 250.7), 'FR': (254.3, 280)}),
    'pane4_top_R': (*side(-1, -.6, 3.4, .1, 1.15), {'RS': (513.3, 246), 'FR': (337.7, 260.7)}),
    'pane3_top_R': (*side(-1, 1.1, 3.4, .1, 1.15), {'RS': (656.7, 242.7), 'FR': (439.3, 238.3)}),
    '~pane2_top_R': (*side(-1, 2.7, 3.4, .1, 1.15), {'RS': (799.3, 238.3), 'FR': (556, 211.7)}),
    '~glass_top_rear_R': (*side(-1, -5.7, 3.4, .1, 1.15), {'RS': (106.7, 260), 'RR': (537.7, 103.3), 'FR': (121.7, 310)}),

    # air conditioner; its top is the full height of the bus
    '~ac_top_L': ((0, .95, 3.84), (FREE, .15, .01), {'LS': (560, 207.7)}),
    '~ac_top_R': ((3.5, -.95, 3.84), (FREE, .15, .01), {'RS': (901.7, 216.7)}),
    '~ac_front_L': ((4.2, .95, 3.68), (FREE, .15, .05), {'LS': (232.7, 225.7)}),
    '~ac_front_R': ((4.2, -.95, 3.68), (FREE, .15, .05), {'RS': (920.7, 225)}),
    '~ac_rear_L': ((0, .95, 3.68), (FREE, .15, .05), {'LS': (585, 218.3)}),
    '~ac_rear_R': ((0, -.95, 3.68), (FREE, .15, .05), {'RS': (562.3, 239.3)}),
}


def pair(name, xyz, sigma, left, right, loose=False):
    """Two mirrored points that share one position."""
    MIRRORED[name] = (xyz, sigma, left, right, loose)


MIRRORED = {}
# Front and rear ends are held at the specified length. Left free, the photos give a front overhang about 0.1 m longer.
pair('front_plate_low', (6.14, .26, .62), (.003, .03, FREE), {'F': (653, 685.5), 'FL': (288.3, 617.7), 'FR': (1006.7, 579.3)},
     {'F': (537, 685.5), 'FL': (240.7, 614.3), 'FR': (964, 581.7)})
pair('front_fog_lamp', (5.95, 1.05, .7), (.3, .3, FREE), {'F': (842.5, 661.5), 'FL': (407.7, 605.7)}, {'F': (349, 664), 'FR': (863.7, 571.7)})
pair('front_letters_end', (6.1, .4, 1.6), (.3, .3, FREE), {'F': (679, 484), 'FL': (311.3, 468.3), 'FR': (1010.7, 458.3)},
     {'F': (508.5, 485), 'FL': (238.7, 472.3), 'FR': (946, 456.7)})
pair('front_lamp_tip', (6.05, .7, .9), (.3, .3, FREE), {'F': (747.5, 629), 'FL': (346.7, 576.7), 'FR': (1035, 544)},
     {'F': (442.5, 630), 'FL': (210.7, 574.3), 'FR': (919.3, 547.3)})
pair('front_lamp_lens', (5.8, 1.1, 1), (.3, .3, FREE), {'F': (845, 594), 'FL': (417.3, 551.7)}, {'F': (346, 597.5), 'FR': (853.3, 526.7)})
# rear
pair('rear_handle_end', (-6.13, .4, 1.3), (.003, .3, FREE), {'B': (526, 495), 'RR': (261.7, 468.3), 'RL': (1026.7, 469.3)},
     {'B': (677.5, 495), 'RR': (352.7, 466.7), 'RL': (1070.7, 473.3)})
pair('rear_plate_low', (-6.1, .26, 1.1), (.1, .03, FREE), {'B': (546, 535), 'RR': (273.3, 499.3), 'RL': (1033.3, 496)},
     {'B': (659, 533.5), 'RR': (340.3, 497.7), 'RL': (1064, 496)})
pair('rear_lamp_top', (-5.9, 1.2, 1.5), (.3, .1, FREE), {'B': (340, 455), 'RL': (940, 430)}, {'B': (866, 450), 'RR': (505, 424)})
pair('rear_lamp_split', (-5.95, 1.15, 1.2), (.3, .1, FREE), {'B': (349, 522.5), 'RL': (952.7, 480.7)}, {'B': (856, 514), 'RR': (488.3, 482.7)})
pair('rear_lamp_tip', (-6.1, .8, .8), (.3, .3, FREE), {'B': (419, 644), 'RL': (988.3, 571.7), 'RR': (210, 581.7)}, {'B': (787.5, 637.5), 'RR': (421.7, 589)})
pair('rear_reflector', (-6.0, 1.05, .6), (.3, .3, FREE), {'B': (369, 694), 'RL': (969.3, 605.7), 'RR': (181.7, 612.7)}, {'B': (838.5, 686.5), 'RR': (460, 631)})
pair('rear_cover_corner', (-6.05, .8, 1.9), (.3, .3, FREE), {'B': (426, 361), 'RL': (986.7, 373.3), 'RR': (214.3, 368.3)}, {'B': (781, 358.5), 'RR': (433.3, 351)})
pair('rear_window_corner', (-5.9, .9, 2.4), (.3, .3, FREE), {'B': (403.5, 260), 'RL': (974.3, 291.7), 'RR': (212.7, 287.3)}, {'B': (796, 256.5), 'RR': (453.3, 256.7)})
pair('rear_roof_lamp', (-5.6, .9, 3.6), (.4, .3, FREE), {'B': (405, 76), 'RL': (946.7, 146.7), 'RR': (233.3, 139)}, {'B': (793, 73), 'RR': (481, 86.7)})
pair('rear_joint_in', (-5.8, 1.0, 3.3), (.4, .3, FREE), {'B': (384, 117.5), 'RL': (953.3, 178.3)}, {'B': (815, 116), 'RR': (485, 121.7)})
# mirrors; both sides are taken as equal
pair('~mirror_low', (6.4, 1.4, 2.1), (.4, .3, FREE), {'F': (932.5, 315), 'FL': (378.3, 319), 'FR': (1138.3, 370)}, {'F': (247.5, 318.5), 'FR': (890, 339.3), 'RS': (1146.7, 351.7)}, True)
pair('~mirror_lamp_top', (6.4, 1.5, 2.4), (.4, .3, FREE), {'F': (940, 243.5), 'FL': (361, 263.3)}, {'F': (238.5, 246), 'FR': (897.7, 295)}, True)
pair('~mirror_arm_root', (5.3, 1.3, 2.7), (.4, .1, FREE), {'LS': (127.3, 296), 'FL': (531.7, 235)}, {'RS': (1028.3, 294.3), 'FR': (760, 257.7)}, True)
CENTRE = {
    'front_emblem': ((6.13, 0, 1), (.01, .003, FREE), {'F': (594, 604), 'FL': (267.3, 558.3), 'FR': (982.7, 532.7)}),
    'rear_emblem': ((-6, 0, 2.1), (.2, .003, FREE), {'B': (600.5, 319.5), 'RR': (312, 324), 'RL': (1047.7, 352.3)}),
}


def look_at(pos, target):
    d = np.subtract(target, pos)
    return [np.arctan2(d[1], d[0]), np.arctan2(d[2], np.hypot(d[0], d[1])), 0.0]


def rotation(yaw, pitch, roll):
    """Rows are the camera's right, down and forward directions."""
    f = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    r = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    d = np.cross(f, r)
    c, s = np.cos(roll), np.sin(roll)
    return np.array([c * r + s * d, -s * r + c * d, f])


def project(cam, p):
    q = (np.atleast_2d(p) - cam[1:4]) @ rotation(*cam[4:7]).T
    return np.stack([W / 2 + cam[0] * q[:, 0] / q[:, 2], H / 2 + cam[0] * q[:, 1] / q[:, 2]], 1)


def observations():
    """Everything that was read from the photos: names, first guess and its sigma, and the readings
    (photo, point number, side, pixel x, pixel y, sigma in pixels)."""
    names, xyz, sigma, obs = [], [], [], []
    for n, (p, s, o) in {**POINTS, **CENTRE}.items():
        i = len(names); names.append(n); xyz.append(p); sigma.append(s)
        obs += [(k, i, 1, *uv, 3.0 if n[0] == '~' else 1.0) for k, uv in o.items()]
    for n, (p, s, left, right, loose) in MIRRORED.items():
        i = len(names); names.append(n); xyz.append(p); sigma.append(s)
        for sign, o in ((1, left), (-1, right)):
            obs += [(k, i, sign, *uv, 3.0 if loose else 1.0) for k, uv in o.items()]
    return names, np.array(xyz, float), np.array(sigma, float), obs


def solve():
    names, xyz, sigma, obs = observations()
    keys = list(PHOTOS)
    cams = np.array([[900.0, *pos, *look_at(pos, at)] for pos, at in PHOTOS.values()])
    pts = xyz; prior = pts.copy()
    ci = np.array([keys.index(o[0]) for o in obs]); pi = np.array([o[1] for o in obs])
    flip = np.array([[1, o[2], 1] for o in obs]); uv = np.array([o[3:5] for o in obs]); su = np.array([o[5] for o in obs])

    def pixel_error(c, p):
        out = np.empty((len(obs), 2)); q = p[pi] * flip
        for k in range(len(keys)):
            m = ci == k
            out[m] = project(c[k], q[m]) - uv[m]
        return out

    def residual(v, w):
        c = v[:cams.size].reshape(cams.shape); p = v[cams.size:].reshape(pts.shape)
        return np.concatenate([(pixel_error(c, p) * w[:, None]).ravel(), ((p - prior) / sigma).ravel(), (c[:, 0] - 900) / FOCAL_SIGMA])

    v = np.concatenate([cams.ravel(), pts.ravel()]); lam = 1e-2; w = 1 / su
    for it in range(300):
        e = np.linalg.norm(pixel_error(v[:cams.size].reshape(cams.shape), v[cams.size:].reshape(pts.shape)), axis=1) / su
        w = np.where(e < 2, 1, np.sqrt(2 / np.maximum(e, 2))) / su    # wrong readings lose weight
        r = residual(v, w); step = 1e-5
        J = np.stack([(residual(v + step * (np.arange(v.size) == i), w) - r) / step for i in range(v.size)], 1)
        A = J.T @ J; g = J.T @ r
        while True:
            dv = -np.linalg.solve(A + lam * np.diag(np.diag(A)), g)
            if np.sum(residual(v + dv, w) ** 2) < np.sum(r ** 2) or lam > 1e8:
                break
            lam *= 4
        v = v + dv; lam = max(lam / 5, 1e-9)
        if np.abs(dv).max() < 1e-6 or lam > 1e8:
            break
    c = v[:cams.size].reshape(cams.shape); p = v[cams.size:].reshape(pts.shape)
    err = np.linalg.norm(pixel_error(c, p), axis=1)
    return keys, c, names, p, obs, err, it


if __name__ == '__main__':
    keys, cams, names, pts, obs, err, it = solve()
    print(f'{it + 1} steps, median error {np.median(err):.2f} px')
    for k, c in zip(keys, cams):
        m = [e for o, e in zip(obs, err) if o[0] == k]
        print(f'{k:3} f={c[0]:6.0f}  pos=({c[1]:6.2f},{c[2]:6.2f},{c[3]:5.2f})  roll={np.degrees(c[6]):5.2f}  median {np.median(m):.1f} px')
    print('worst:', ', '.join(f'{names[o[1]]}@{o[0]} {e:.0f}' for e, o in sorted(zip(err, obs), key=lambda t: -t[0])[:14]))
    for n, p in zip(names, pts):
        print(f'{n:26}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}')
    (HERE / 'photos.json').write_text(json.dumps({k: {'focal_px': round(c[0], 1),
        'position': [round(x, 3) for x in c[1:4]], 'yaw_pitch_roll': [round(x, 5) for x in c[4:7]]} for k, c in zip(keys, cams)}, indent=1))
    (HERE / 'measured.json').write_text(json.dumps({n: [round(x, 3) for x in p] for n, p in zip(names, pts)}, indent=1))
