"""Inside of the wheel arches: ribbed black linings behind the rounded edge of the panels, and the mud flaps behind the wheels."""
import numpy as np

import shell
import sizes as s
from kit import both_sides, bright, join, mesh, prism
from lines import LINE
from skin import offset

DEEP = .55               # Y of the inner wall
RIB, RIB_HIGH = .046, .010


def build():
    made = []
    both_sides(lambda sign, suffix: [made.extend(arch(name, sign, suffix)) for name in ('front', 'rear')])
    bright([join('arches', made)], .16)                     # or the ribs would vanish in black
    both_sides(flaps)


def arch(name, sign, suffix):
    line = LINE[f'arch_{name}']; line = np.concatenate([line[:-1][::4], line[-1:]]); wide = offset(line, .045); n = len(line)
    edge, back = shell.point(*offset(line, .008).T, -.040), shell.point(*wide.T, -.075); high = shell.point(*offset(line, .045 + RIB_HIGH).T, -.075)
    rows = [edge, back]; y = back[:, 1].min() - .010; k = 0
    while y > DEEP + RIB:                                    # ribs along the arch: flat, up, flat, down
        for d in (0, RIB * .38):
            p = back if k % 2 == 0 else high; rows.append(np.stack([p[:, 0], np.full(n, y - d), p[:, 2]], 1))
        y -= RIB * .5; k += 1
    rows.append(np.stack([back[:, 0], np.full(n, DEEP), back[:, 2]], 1))
    v = np.concatenate(rows) * (1, sign, 1); m = len(rows)
    f = [(r * n + i, r * n + i + 1, (r + 1) * n + i + 1, (r + 1) * n + i)[::-sign] for r in range(m - 1) for i in range(n - 1)]
    lining = mesh(f'arch_{name}_{suffix}', v.tolist(), f, 'lining', smooth=True); lining.data.set_sharp_from_angle(angle=.5)
    return [lining, mesh(f'arch_wall_{name}_{suffix}', v[(m - 1) * n:].tolist(), [tuple(range(n))[::-sign]], 'lining')]


def flaps(sign, suffix):
    """Rubber sheets that hang a little below the body, bent backwards at the bottom."""
    made = []
    for name, axle, y in (('front', s.FRONT_AXLE, (.86, 1.165)), ('rear', s.REAR_AXLE, (.58, 1.185))):
        x = axle - s.ARCH_HALF_WIDTH - .030; z = np.linspace(.47, .262, 7); back = .022 * ((z[0] - z) / (z[0] - z[-1])) ** 2
        front = np.stack([x - back, z], 1); rear = front[::-1] - (.009, 0)
        made.append(prism(f'flap_{name}_{suffix}', np.concatenate([front, rear]).tolist(), (sign * y[0], sign * y[1]), 'lining'))
    join(f'flaps_{suffix}', made)
