"""Lines on the body, read from the photos and laid on the surface of shell.py.

python3 trace.py                       writes lines.json: for each line of LINES its (s, t) points, for the left side; run it after fit_shell.py
python3 trace.py at FL 466.7,481.7     prints (s, t) and X, Y, Z for a pixel of a photo or of a picture by shoot.py

To add a line, read its pixels in one photo (1200 x 800) and add it here. s is always plus, also for photos of the right side.
"""
import json
import sys
from functools import cache
from pathlib import Path

import numpy as np

import measure
import shell

HERE = Path(__file__).parent
# name: photo, pixels from one end to the other
LINES = {
    # front
    'pillar_front': ('FL', [(521.7, 125), (506.7, 140), (498.3, 153), (490, 171.7), (486.7, 188.3), (481, 203.3), (470.5, 246.7), (466, 276.7), (461.3, 310), (458, 343),
                            (454, 386.7), (451, 415), (448, 430), (443, 453), (436.7, 476.7), (428.3, 500)]),
    'pillar_rear': ('FL', [(573, 136), (556.7, 134), (540, 138.3), (523, 151.7), (510, 170), (500, 190), (495, 203), (479, 245), (474.3, 276.7), (470.5, 310), (469, 343),
                           (466.2, 386.7), (465.7, 421.7), (466.7, 481.7)]),
    'windscreen_top': ('F', [(594, 115.4), (650, 115.8), (708, 117), (776, 123), (803, 129.7), (823.6, 140), (836, 152)]),
    'windscreen_low': ('F', [(599, 439.8), (708, 441), (810, 442.5), (861, 446)]),
    'stripe_upper': ('FL', [(737.5, 340.3), (720, 342.5), (700, 346.7), (670, 354), (650, 361.7), (630, 370), (620.8, 374.2), (615, 378.3), (610, 384.2), (605.8, 391.7), (600, 401.7),
                            (594.2, 415), (590, 425.8), (585, 436.7), (582.5, 443.3), (579.2, 449.2), (573.3, 455.8), (560, 465), (540, 479.2), (520, 494.2), (504.2, 506.7),
                            (498.3, 511.7), (495, 516.7), (492.5, 523.3), (490, 529.2)]),
    'stripe_lower': ('FL', [(740.8, 343.3), (720, 349.7), (700, 357.5), (670, 368.3), (650, 377.5), (640, 383.3), (634.2, 389.2), (630, 397.5), (623.3, 413.3), (615.8, 428.3),
                            (608.3, 442.5), (601.7, 455), (597.5, 460), (590, 465), (583.3, 468.3), (570, 474.2), (550, 487.5), (530, 501.7), (510, 515), (490, 530)]),
    'door_low': ('FL', [(490, 530), (466.7, 546.7), (438, 561.7)]),
    'corner_top': ('FL', [(466.7, 481.7), (445, 490), (423.3, 503.3)]),
    'corner_seam': ('FL', [(421, 507), (403.3, 540)]),
    'corner_low': ('FL', [(466.7, 500), (452.7, 514)]),
    'chrome_top': ('F', [(594, 564), (650, 563), (700, 561), (760, 557.5), (810, 550), (845, 537.5), (853, 534)]),
    'chrome_low': ('F', [(594, 576.5), (650, 575.8), (700, 574), (760, 570), (810, 561), (850, 547.5)]),
    'bumper_top': ('F', [(594, 631), (660, 630.7), (700, 630), (745, 629)]),
    'lamp_top': ('F', [(745, 629), (752, 624), (770, 614.5), (800, 598.5), (830, 583), (841, 577), (852, 569.5), (863, 560.5)]),
    'lamp_rear': ('FL', [(452.7, 514), (451.7, 521), (446, 540), (438, 561.7)]),
    'lamp_low': ('F', [(872.5, 602), (865, 608), (855, 613), (845, 617), (830, 620), (815, 624.5), (800, 628.5), (788, 631.5), (778, 632.7), (768, 632), (757, 630.5), (745, 629)]),
    # sides
    'arch_front': ('LS', [(231.7, 499), (232, 480), (233, 461.7), (240, 448), (256.7, 438), (276.7, 435), (300, 436.7), (316.7, 448), (326.7, 471.7), (329, 499)]),
    'arch_rear': ('LS', [(780, 499), (782.7, 471.7), (793, 448), (806.7, 436.7), (830, 432.7), (853, 434), (873, 445), (885, 468), (889, 499)]),
    # rear
    'rear_pillar': ('B', [(815, 85), (814, 120), (810, 180), (800, 255), (790, 305), (781, 357.5)]),
    'rear_crown_low': ('B', [(813, 109), (760, 105.5), (700, 102), (600, 100)]),
    'rear_glass_low': ('B', [(799, 254.5), (770, 256.5), (745, 260), (715, 270), (690, 277.5), (650, 279.5), (600, 280)]),
    'cover_top': ('B', [(781, 357.5), (700, 355.5), (600, 355)]),
    'cover_side': ('RR', [(433, 351.7), (443, 353.5), (453, 363), (476.7, 390), (493, 408), (505, 421.7)]),
    'cover_low': ('B', [(782, 645), (700, 652), (600, 655)]),
    'recess': ('B', [(845, 420), (835, 480), (825, 520), (805, 565), (780, 582), (740, 590), (680, 592.5), (600, 593.5)]),
    'tail_inner': ('RR', [(505, 423), (495, 453), (490, 480), (483, 503), (473, 536.7), (460, 555), (436.7, 570), (423, 590)]),
    'tail_outer': ('RR', [(505, 423), (518, 440), (520.7, 456.7), (515, 483), (510, 523), (503, 553), (493, 573), (470, 585), (423, 590)]),
    'rear_edge': ('B', [(600, 715), (650, 714.5), (700, 713.5), (750, 712.5), (780, 711.5), (792, 712.5), (802.5, 717.5), (815, 727), (830, 736)]),
    # upper edges of the panels around the wheels, from the front to the rear
    'ridge_front': ('FL', [(643, 522), (660, 517), (690, 512), (720, 510), (757, 510)]),
    'ridge_rear': ('RS', [(394, 447), (360, 443.5), (330, 441.5), (290, 440.5), (261, 440.5)]),
    # low window in the front door: black area and the glass in it, both from the upper rear corner forwards
    'low_window': ('RS', [(980.9, 455.6), (988, 456.8), (995, 459.6), (1003, 463.5), (1011, 467.6), (1018, 471), (1025, 474.5), (1031, 477.8), (1036.6, 481), (1039.5, 484), (1040.7, 487), (1041, 490)]),
    'low_glass': ('RS', [(989, 463.5), (997, 466.5), (1005.5, 470), (1013, 474), (1020.5, 478), (1027, 482), (1031, 485), (1032.5, 488)]),
    # grilles on the sides
    'grille_left': ('LS', [(1065, 398), (1088, 398), (1096, 405), (1096, 464), (1086, 472), (1050, 479), (1009, 480), (1007, 465), (1010, 443), (1020, 422), (1032, 405), (1042, 398), (1065, 398)]),
    'grille_right': ('RS', [(114, 363.5), (120, 364), (124, 367), (130, 380), (136, 391), (134, 395), (120, 395.5), (109, 395), (107, 390), (107, 378), (107.5, 365), (114, 363.5)]),
    'rear_skirt': ('LS', [(1126, 485.9), (1093, 491.7), (1033, 500)]),
}
# line, its end, and the end of another line it is moved to: two photos never agree to the millimetre
MEET = [('cover_low', 0, 'tail_outer', -1), ('cover_side', 0, 'cover_top', 0), ('lamp_top', 0, 'bumper_top', -1), ('lamp_low', -1, 'bumper_top', -1),
        ('lamp_top', -1, 'lamp_rear', 0), ('lamp_low', 0, 'lamp_rear', -1)]
# read as (s, t) from a sharper photo with a camera of its own; they replace the coarser lines above
SHARP = {
    'tail_inner': [(13.1065, 1.7205), (13.1171, 1.6847), (13.1281, 1.6462), (13.1404, 1.6044), (13.1536, 1.5625), (13.1665, 1.5107), (13.1779, 1.4584), (13.1874, 1.4172), (13.1988, 1.3779),
                   (13.2105, 1.3368), (13.2218, 1.2952), (13.2347, 1.2529), (13.2475, 1.2029), (13.2646, 1.1512), (13.286, 1.1081), (13.3124, 1.0758), (13.3401, 1.0525), (13.3726, 1.0313),
                   (13.4144, 1.0097), (13.4479, .9846), (13.4725, .9538), (13.4856, .9215), (13.4932, .8862), (13.4994, .8748)],
    'tail_outer': [(13.1065, 1.7205), (13.0863, 1.7045), (13.0661, 1.6868), (13.0456, 1.6683), (13.028, 1.6471), (13.0134, 1.6246), (13.0034, 1.6023), (12.9983, 1.5773), (12.9976, 1.5588),
                   (13.0011, 1.5342), (13.006, 1.5032), (13.0126, 1.4653), (13.0184, 1.4252), (13.024, 1.3936), (13.0289, 1.3534), (13.0356, 1.313), (13.0433, 1.2656), (13.0519, 1.2179),
                   (13.0603, 1.1699), (13.0691, 1.1217), (13.0797, 1.0801), (13.0907, 1.0382), (13.1056, 1.0031), (13.1235, .9709), (13.1449, .945), (13.1732, .9231), (13.2058, .9076),
                   (13.247, .8977), (13.2912, .8908), (13.3389, .8844), (13.3886, .8792), (13.4401, .8764), (13.4994, .8748)],
}
CORNERS = ('grille_left', 'grille_right')                      # outlines with real corners: the points stay as they were read
TIGHT = {'low_window': 40, 'low_glass': 40, 'tail_inner': 20, 'tail_outer': 20}                       # lines with narrow bends, in radians per metre
STEP = .02
T_SEEN = 3.56          # the flat roof above this is not seen in any photo


def camera(photo):
    p = json.loads((HERE / 'photos.json').read_text())[photo]
    return np.array([p['focal_px'], *p['position'], *p['yaw_pitch_roll']])


@cache
def grid():
    s, t = (g.ravel() for g in np.meshgrid(np.linspace(-shell.REAR_S, shell.REAR_S, 260), np.linspace(shell.T_BOTTOM, T_SEEN, 60)))
    return s, t, shell.point(s, t), shell.normal(s, t)


def locate(photo, pixels):
    """(s, t) of the places on the body that are seen at these pixels."""
    cam = camera(photo); pixels = np.atleast_2d(np.asarray(pixels, float))
    s, t, p, n = grid(); seen = ((cam[1:4] - p) * n).sum(1) > 0
    s, t = s[seen], t[seen]; near = np.linalg.norm(measure.project(cam, p[seen])[None] - pixels[:, None], axis=2).argmin(1)
    v = np.stack([s[near], t[near]], 1); h = 1e-4
    for _ in range(12):
        q = measure.project(cam, shell.point(*v.T))
        J = np.stack([(measure.project(cam, shell.point(*(v + h * e).T)) - q) / h for e in np.eye(2)], 2)
        d = np.stack([np.linalg.lstsq(j, r, rcond=1e-3)[0] for j, r in zip(J, pixels - q)])
        v = v + d * np.minimum(1, .05 / np.maximum(np.linalg.norm(d, axis=1), 1e-9))[:, None]
        v[:, 1] = np.clip(v[:, 1], shell.T_BOTTOM, T_SEEN)
    return v, np.linalg.norm(measure.project(cam, shell.point(*v.T)) - pixels, axis=1)


def smooth(points, step=STEP, noise=.004, bend=9.0):
    """An even curve near the points: readings are off by about noise metres, curves turn with about bend radians per metre."""
    p = np.asarray(points, float); run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    m = max(8, int(np.ceil(run[-1] / step)) + 1); at = np.linspace(0, run[-1], m); h = at[1]
    k = np.clip(np.searchsorted(at, run) - 1, 0, m - 2); f = (run - at[k]) / h
    A = np.zeros((len(p), m)); A[np.arange(len(p)), k] = 1 - f; A[np.arange(len(p)), k + 1] = f
    w = np.full(len(p), 1 / noise); w[[0, -1]] *= 100             # the ends stay, other lines meet them there
    D = (np.eye(m)[:-2] - 2 * np.eye(m)[1:-1] + np.eye(m)[2:]) / h ** 2 * np.sqrt(h) / bend * 3
    return np.linalg.solve(A.T @ (A * w[:, None] ** 2) + D.T @ D, A.T @ (p * w[:, None] ** 2))


if __name__ == '__main__':
    if sys.argv[1:2] == ['at']:
        v, e = locate(sys.argv[2], [tuple(map(float, a.split(','))) for a in sys.argv[3:]])
        for a, p, x in zip(v, shell.point(*v.T), e):
            print(f's {a[0]:.3f}  t {a[1]:.3f}   X {p[0]:.3f}  Y {p[1]:.3f}  Z {p[2]:.3f}   {x:.1f} px off')
    else:
        found = {}
        for name, (photo, pixels) in LINES.items():
            v, off = locate(photo, pixels)
            if off.max() > .5:
                print(f'{name}: {off.max():.1f} px off the body in {photo}')
            v[:, 0] = np.abs(v[:, 0])
            found[name] = v
        found |= {k: np.array(v) for k, v in SHARP.items()}
        side = found['cover_side']; side += np.linspace(0, 1, len(side))[:, None] ** 2 * (found['tail_inner'][0] + (0, .002) - side[-1])      # ends at the tip of the lamp
        for name, end, other, other_end in MEET:
            found[name][end] = found[other][other_end]
        found = {k: (v if k in CORNERS else smooth(v, bend=TIGHT.get(k, 9.0))).round(4).tolist() for k, v in found.items()}
        (HERE / 'lines.json').write_text('{\n' + ',\n'.join(f' {json.dumps(k)}: {json.dumps(v)}' for k, v in found.items()) + '\n}\n')
        print(f'{len(found)} lines')
