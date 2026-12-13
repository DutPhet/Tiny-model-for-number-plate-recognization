"""Rectangular linear assignment with a fast SciPy backend when available."""

from __future__ import annotations

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment as _scipy_linear_sum_assignment
except ImportError:  # pragma: no cover - exercised in minimal installs
    _scipy_linear_sum_assignment = None


def _numpy_linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure NumPy Hungarian fallback for minimal runtime environments."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError("cost_matrix must be two-dimensional")
    row_count, col_count = cost.shape
    if row_count == 0 or col_count == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy()
    transposed = row_count > col_count
    if transposed:
        cost = cost.T
        row_count, col_count = cost.shape

    u = np.zeros(row_count + 1, dtype=np.float64)
    v = np.zeros(col_count + 1, dtype=np.float64)
    p = np.zeros(col_count + 1, dtype=np.int64)
    way = np.zeros(col_count + 1, dtype=np.int64)
    for row in range(1, row_count + 1):
        p[0] = row
        col0 = 0
        min_values = np.full(col_count + 1, np.inf, dtype=np.float64)
        used = np.zeros(col_count + 1, dtype=bool)
        while True:
            used[col0] = True
            row0 = int(p[col0])
            delta = np.inf
            col1 = 0
            for col in range(1, col_count + 1):
                if used[col]:
                    continue
                current = cost[row0 - 1, col - 1] - u[row0] - v[col]
                if current < min_values[col]:
                    min_values[col] = current
                    way[col] = col0
                if min_values[col] < delta:
                    delta = min_values[col]
                    col1 = col
            if not np.isfinite(delta):
                raise ValueError("cost_matrix has no finite assignment")
            for col in range(col_count + 1):
                if used[col]:
                    u[p[col]] += delta
                    v[col] -= delta
                else:
                    min_values[col] -= delta
            col0 = col1
            if p[col0] == 0:
                break
        while True:
            col1 = int(way[col0])
            p[col0] = p[col1]
            col0 = col1
            if col0 == 0:
                break

    pairs = [(int(p[col]) - 1, col - 1) for col in range(1, col_count + 1) if p[col] != 0]
    if transposed:
        pairs = [(col, row) for row, col in pairs]
    pairs.sort()
    return (
        np.asarray([row for row, _ in pairs], dtype=np.int64),
        np.asarray([col for _, col in pairs], dtype=np.int64),
    )


def linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return minimum-cost row/column assignments for a 2-D rectangular matrix."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError("cost_matrix must be two-dimensional")
    if _scipy_linear_sum_assignment is not None:
        rows, cols = _scipy_linear_sum_assignment(cost)
        return np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
    return _numpy_linear_sum_assignment(cost)

