"""Threshold grids with the preregistered extension rule (prereg §3).

Probability grid: 0.05 … 0.95 (step 0.05) + 1 − 10^−k, k = 1.5 … 4. If any fold of ANY run selects
the top (bottom) value, the grid is extended for all runs alike — k = 4.5, 5, … at the top;
0.02, 0.01, 0.005, 0.002, 0.001 at the bottom — and every run is re-thresholded, until no fold sits
on a boundary or the extension limit is reached (gate b of the pipeline).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence

import numpy as np

from ..config import SMOKE_ENV
from ..evaluation.metrics import GRID_K, THRESHOLD_GRID

TOP_K_EXTENSION = (4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0)
BOTTOM_EXTENSION = (0.02, 0.01, 0.005, 0.002, 0.001)
Z_GRID = np.r_[np.arange(1.0, 10.001, 0.5), [12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200]].astype(float)
Z_TOP_EXTENSION = (300.0, 500.0, 1000.0, 2000.0)
Z_BOTTOM_EXTENSION = (0.5, 0.25, 0.0)


class GridBoundaryError(RuntimeError):
    """Gate b: a threshold is still at a grid boundary after the preregistered extension."""


def probability_grid(n_top: int = 0, n_bottom: int = 0) -> np.ndarray:
    top = 1.0 - 10.0 ** -np.asarray(GRID_K + TOP_K_EXTENSION[:n_top])
    bottom = np.asarray(BOTTOM_EXTENSION[:n_bottom], float)
    return np.unique(np.r_[bottom, np.round(np.arange(0.05, 0.951, 0.05), 2), top])


def z_grid(n_top: int = 0, n_bottom: int = 0) -> np.ndarray:
    return np.unique(
        np.r_[
            np.asarray(Z_BOTTOM_EXTENSION[:n_bottom], float),
            Z_GRID,
            np.asarray(Z_TOP_EXTENSION[:n_top], float),
        ]
    )


assert np.allclose(probability_grid(), np.sort(THRESHOLD_GRID))


def boundary_hits(thresholds: Sequence[float], grid: np.ndarray) -> dict:
    # exact comparison: near 1 the grid values differ by < 1e-5, inside np.isclose's default tolerance
    t = np.asarray(thresholds, float)
    top, bottom = float(np.max(grid)), float(np.min(grid))
    return {
        "top": int(np.isclose(t, top, rtol=0.0, atol=1e-12).sum()),
        "bottom": int(np.isclose(t, bottom, rtol=0.0, atol=1e-12).sum()),
        "n": int(len(t)),
    }


def select_with_extension(select: Callable[[np.ndarray], list[float]], kind: str = "probability") -> dict:
    """Run `select(grid) -> all fold thresholds of all runs` and extend until no boundary hit.

    Returns {"grid", "thresholds", "history": [{"n_top", "n_bottom", "hits"} ...]}.
    Raises GridBoundaryError if the extension limit is reached with boundary hits left.
    """
    make = probability_grid if kind == "probability" else z_grid
    max_top = len(TOP_K_EXTENSION if kind == "probability" else Z_TOP_EXTENSION)
    max_bot = len(BOTTOM_EXTENSION if kind == "probability" else Z_BOTTOM_EXTENSION)
    n_top = n_bot = 0
    history = []
    while True:
        grid = make(n_top, n_bot)
        thr = select(grid)
        hits = boundary_hits(thr, grid)
        history.append(
            {
                "n_top": n_top,
                "n_bottom": n_bot,
                "grid_max": float(grid.max()),
                "grid_min": float(grid.min()),
                "hits": hits,
            }
        )
        if hits["top"] == 0 and hits["bottom"] == 0:
            return {"grid": grid.tolist(), "thresholds": list(map(float, thr)), "history": history}
        grew = False
        if hits["top"] and n_top < max_top:
            n_top, grew = n_top + 1, True
        if hits["bottom"] and n_bot < max_bot:
            n_bot, grew = n_bot + 1, True
        if not grew:
            msg = (
                f"{kind} grid: {hits['top']} fold threshold(s) at the top ({grid.max():.10g}) and "
                f"{hits['bottom']} at the bottom ({grid.min():.10g}) after the full preregistered extension"
            )
            if os.environ.get(SMOKE_ENV) == "1":  # synthetic smoke test only: 2-epoch models are meaningless
                return {
                    "grid": grid.tolist(),
                    "thresholds": list(map(float, thr)),
                    "history": history,
                    "smoke_gate_b_override": msg,
                }
            raise GridBoundaryError(msg)
