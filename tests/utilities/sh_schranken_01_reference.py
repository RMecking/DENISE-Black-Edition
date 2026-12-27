"""SH-SCHRANKEN-01: independent reference of the small bounded case.

Exact minimiser (rational arithmetic, no DENISE code) of

    J(m) = 1/2 sum_i a_i (m_i - c_i)^2 + 1/4 sum_{i~j} (m_i - m_j)^2,
    200 <= m_i <= 400,

on the 8 x 6 free cells of a 10 x 8 grid (each neighbour pair i~j counted
once; the outer ring is fixed and does not enter J).  J is strictly convex,
so the point that satisfies the KKT conditions is the only solution.
Definition: docs/sh_schranken_01_contract.md, section 7.
"""

from fractions import Fraction as F
import json
import sys

NX, NY = 8, 6                     # free cells (columns, rows)
LOWER, UPPER, START, RING = F(200), F(400), F(300), F(40)
WEIGHTS = (F(1), F(4), F(16))
NEAR_DISTANCE, NEAR_GRADIENT = F(1), F(1)


def cell(column, row):
    """0-based index of the 1-based inner column and row, reading order."""
    return (row - 1) * NX + (column - 1)


def problem():
    a, c = [], []
    for row in range(1, NY + 1):
        for column in range(1, NX + 1):
            k = cell(column, row) + 1
            a.append(WEIGHTS[(k - 1) % 3])
            if 2 <= column <= 4 and 2 <= row <= 3:
                c.append(F(460))
            elif 5 <= column <= 7 and 4 <= row <= 5:
                c.append(F(150))
            else:
                c.append(F(230) + F(140) * F(k - 1, 47))
    return a, c


def neighbours(index):
    row, column = divmod(index, NX)
    if column > 0:
        yield index - 1
    if column < NX - 1:
        yield index + 1
    if row > 0:
        yield index - NX
    if row < NY - 1:
        yield index + NX


def objective(m, a, c):
    value = sum(ai * (mi - ci) ** 2 for ai, mi, ci in zip(a, m, c)) / 2
    pairs = sum((m[i] - m[j]) ** 2 for i in range(len(m))
                for j in neighbours(i) if j > i)
    return value + pairs / 4


def gradient(m, a, c):
    return [a[i] * (m[i] - c[i]) + sum(m[i] - m[j] for j in neighbours(i)) / 2
            for i in range(len(m))]


def solve(matrix, rhs):
    """Gauss-Jordan elimination in exact fractions."""
    n = len(rhs)
    rows = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for p in range(n):
        q = next(i for i in range(p, n) if rows[i][p] != 0)
        rows[p], rows[q] = rows[q], rows[p]
        pivot = rows[p][p]
        rows[p] = [x / pivot for x in rows[p]]
        for i in range(n):
            if i != p and rows[i][p] != 0:
                factor = rows[i][p]
                rows[i] = [x - factor * y for x, y in zip(rows[i], rows[p])]
    return [row[n] for row in rows]


def solve_bounded(a, c):
    """Primal-dual active-set iteration; ends only at an exact KKT point."""
    n = len(a)
    state = [0] * n                       # -1 lower, 0 inside, +1 upper
    for _ in range(4 * n):
        inside = [i for i in range(n) if state[i] == 0]
        position = {i: p for p, i in enumerate(inside)}
        m = [LOWER if s < 0 else UPPER for s in state]
        matrix, rhs = [], []
        for i in inside:
            line = [F(0)] * len(inside)
            value = a[i] * c[i]
            near = list(neighbours(i))
            line[position[i]] = a[i] + F(len(near), 2)
            for j in near:
                if j in position:
                    line[position[j]] -= F(1, 2)
                else:
                    value += m[j] / 2
            matrix.append(line)
            rhs.append(value)
        for i, value in zip(inside, solve(matrix, rhs)):
            m[i] = value
        g = gradient(m, a, c)
        new = []
        for i in range(n):
            if state[i] == 0:
                new.append(-1 if m[i] < LOWER else 1 if m[i] > UPPER else 0)
            elif state[i] < 0:
                new.append(-1 if g[i] > 0 else 0)
            else:
                new.append(1 if g[i] < 0 else 0)
        if new == state:
            return m, g, state
        state = new
    raise RuntimeError("no KKT point found")


def reference():
    a, c = problem()
    m, g, state = solve_bounded(a, c)
    lower = [i for i, s in enumerate(state) if s < 0]
    upper = [i for i, s in enumerate(state) if s > 0]
    inside = [i for i, s in enumerate(state) if s == 0]
    # KKT conditions, exact
    assert all(m[i] == LOWER and g[i] > 0 for i in lower)
    assert all(m[i] == UPPER and g[i] < 0 for i in upper)
    assert all(LOWER < m[i] < UPPER and g[i] == 0 for i in inside)
    # requirements on the case
    assert len(lower) >= 2 and len(upper) >= 2
    assert all(min(m[i] - LOWER, UPPER - m[i]) >= NEAR_DISTANCE for i in inside)
    assert all(abs(g[i]) >= NEAR_GRADIENT for i in lower + upper)
    return {
        "nx": NX, "ny": NY, "lower": float(LOWER), "upper": float(UPPER),
        "start": float(START), "ring": float(RING),
        "a": [float(x) for x in a], "c": [float(x) for x in c],
        "solution": [float(x) for x in m],
        "gradient": [float(x) for x in g],
        "at_lower": lower, "at_upper": upper,
        "objective": float(objective(m, a, c)),
        "objective_start": float(objective([START] * len(a), a, c)),
        "smallest_distance_inside": float(min(min(m[i] - LOWER, UPPER - m[i])
                                              for i in inside)),
        "smallest_gradient_at_bound": float(min(abs(g[i]) for i in lower + upper)),
    }


if __name__ == "__main__":
    json.dump(reference(), sys.stdout, indent=1)
    print()
