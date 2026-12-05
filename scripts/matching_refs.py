"""Hand labels and the scoring rule, in plain Python so the web server can use them too.

The matching rule is the one in run.py: one-to-one, a hit if the predicted centre lies
within the reference crown radius, assignment chosen to minimise total distance.
Marks are (x, y, diameter) in the 786 px view of a 40 m patch.
"""

import csv
import math
import statistics
from pathlib import Path

HAND_FILE = Path(__file__).resolve().parent.parent / "hand_labels" / "trees.csv"


def hand_labels(path=HAND_FILE):
    """{person: {patch: [(x, y, d), ...]}} from the CSV the team supplied."""
    people = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                marks = people.setdefault(row["labeler"], {}).setdefault(row["patch"], [])
                marks.append(
                    (
                        float(row["x_px786"]),
                        float(row["y_px786"]),
                        float(row["diameter_px786"]),
                    )
                )
    return people


def assign(cost):
    """Minimum-cost one-to-one assignment (Hungarian method). Needs rows <= columns."""
    n, m = len(cost), len(cost[0])
    u, v, owner, way = [0.0] * (n + 1), [0.0] * (m + 1), [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        owner[0], j0 = i, 0
        low, used = [math.inf] * (m + 1), [False] * (m + 1)
        while owner[j0]:
            used[j0] = True
            i0, delta, j1 = owner[j0], math.inf, 0
            for j in range(1, m + 1):
                if not used[j]:
                    current = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if current < low[j]:
                        low[j], way[j] = current, j0
                    if low[j] < delta:
                        delta, j1 = low[j], j
            for j in range(m + 1):
                if used[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    low[j] -= delta
            j0 = j1
        while j0:
            owner[j0] = owner[way[j0]]
            j0 = way[j0]
    return [(owner[j] - 1, j - 1) for j in range(1, m + 1) if owner[j]]


def match(pred, truth):
    """Number of predicted trees that hit a reference tree."""
    if not pred or not truth:
        return 0
    cost = [
        [min(math.hypot(p[0] - t[0], p[1] - t[1]) / max(t[2] / 2, 1), 10) for t in truth]
        for p in pred
    ]
    if len(cost) > len(cost[0]):
        flipped = [list(column) for column in zip(*cost, strict=False)]
        return sum(cost[row][col] <= 1 for col, row in assign(flipped))
    return sum(cost[row][col] <= 1 for row, col in assign(cost))


def prf(hit, predicted, reference):
    p = hit / predicted if predicted else 0.0
    r = hit / reference if reference else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def count_error(counted, reference):
    if reference:
        return abs(counted - reference) / reference
    return 0.0 if counted == 0 else 1.0


def agreement(a, b):
    """How far two people agree on the patches both counted."""
    rows = []
    for patch in sorted(set(a) & set(b)):
        x, y = a[patch], b[patch]
        mean = (len(x) + len(y)) / 2
        hit = match(x, y)
        # The radius comes from the second list, so average both directions.
        f1 = (prf(hit, len(x), len(y))[2] + prf(match(y, x), len(y), len(x))[2]) / 2
        rows.append(
            {
                "patch": patch,
                "a": len(x),
                "b": len(y),
                "differ": abs(len(x) - len(y)) / mean if mean else 0.0,
                "f1": f1,
            }
        )
    return rows


def score(predicted, truth):
    """One method against one person, over the patches that person counted."""
    patches = sorted(set(predicted) & set(truth))
    if not patches:
        return None
    hits = counted = reference = 0
    errors = []
    for patch in patches:
        pred, ref = predicted[patch], truth[patch]
        hits += match(pred, ref)
        counted += len(pred)
        reference += len(ref)
        errors.append(count_error(len(pred), len(ref)))
    p, r, f1 = prf(hits, counted, reference)
    return {
        "patches": len(patches),
        "counted": counted,
        "reference": reference,
        "p": p,
        "r": r,
        "f1": f1,
        "median_error": statistics.median(errors),
        "within20": sum(e <= 0.2 for e in errors) / len(errors),
    }
