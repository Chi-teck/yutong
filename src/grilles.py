"""Sheets with level folds behind an opening of the body, like the louvres at the rear and on the sides."""
import numpy as np

from skin import offset, place, ramp, to_object

FOLD = .0488                                          # height of one fold


def folded_sheet(name, outline, surface, low, material, sign=1, ridge=.62, columns=26, deep=.046):
    """outline: the opening, on the left side, turning to the left; surface: lift of the body around it; low: t of the lowest fold; ridge: where in a fold, counted from its lower end, it comes out most."""
    knee = np.array([0, .03, .10, .30, .50, .58, .62, .66, .80, .95]) if ridge == .62 else np.array([0, .25, .65, .92, 1, 1.05, 1.3, 1.9, 2.7]) * ridge

    def folds(x, t):
        k = (t - low) / FOLD % 1; up = np.where(k < ridge, k / ridge, (1 - k) / (1 - ridge))
        return surface(x, t) - deep + .0215 * (.8 * up + .2 * ramp(0, 1, up))
    o = offset(np.concatenate([outline, outline[:1]]), -.012); bottom, top = o[:, 1].min() + 1e-4, o[:, 1].max() - 1e-4
    levels = np.unique((low + FOLD * np.arange(-2, np.ceil((top - low) / FOLD) + 1)[:, None] + FOLD * knee).ravel().round(5)); levels = np.concatenate([[bottom], levels[(levels > bottom + 1e-3) & (levels < top - 1e-3)], [top]])
    # every level is a row of points from one side of the opening to the other
    rows = []
    for t in levels:
        a, b = o[:-1], o[1:]; hit = (a[:, 1] > t) != (b[:, 1] > t); x = a[hit, 0] + (t - a[hit, 1]) * (b[hit, 0] - a[hit, 0]) / (b[hit, 1] - a[hit, 1]); rows.append(np.stack([np.linspace(x.min(), x.max(), columns), np.full(columns, t)], 1))
    v = np.concatenate(rows); i, j = (q.ravel() * m for q, m in zip(np.meshgrid(np.arange(len(levels) - 1), np.arange(columns - 1), indexing='ij'), (columns, 1))); a = i + j
    f = np.concatenate([np.stack([a, a + 1, a + columns + 1], 1), np.stack([a, a + columns + 1, a + columns], 1)])
    return to_object(name, *place(v[:, 0] * sign, v[:, 1], folds, 1.5e-3), f if sign > 0 else f[:, ::-1], material, 0)
