"""Score the human counts: how far people agree, then each method against each person.

    python score_counts.py              # hand_labels/ plus review_<name>.csv
    python score_counts.py --assisted   # also use counts that started from suggestions

References are the team's hand labels and counts made blind (source "blank"), grouped by
the person who made them. Counts that started from a method's circles favour that method,
so they are never mixed in silently. The matching rule is the one in run.py (app/refs.py
is a plain-Python copy), so no extra libraries are needed.
"""

import csv
import json
import sys
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "app"))
import refs  # noqa: E402

PASS_F1, PASS_COUNT = 0.7, 0.2  # proposed pass mark in PLAN.md


def csv_counts(path, patches, assisted):
    """{person: {patch: marks}} for the approved rows of one review CSV."""
    people = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            started_from_suggestions = row["source"].startswith("assisted_")
            wanted = row["source"] == "blank" or (assisted and started_from_suggestions)
            if not wanted or row["area"] not in patches or row["verdict"] != "approved":
                continue
            name = row["reviewer"] + (
                " [from suggestions]" if started_from_suggestions else ""
            )
            people.setdefault(name, {})[row["area"]] = [
                tuple(float(v) for v in m.split(":"))
                for m in (row["marks"] or "").split(";")
                if m
            ]
    return people


def main():
    assisted = "--assisted" in sys.argv[1:]
    results = json.loads((HERE / "results_mountain.json").read_text())
    analysis = json.loads((HERE / "app" / "analysis.json").read_text(encoding="utf-8"))[
        "patches"
    ]
    for patch, info in analysis.items():
        results[patch]["claude_v2"] = [mark[:3] for mark in info["marks"]]

    people = refs.hand_labels()
    for path in sorted(
        p for folder in (HERE, HERE / "app" / "data") for p in folder.glob("review_*.csv")
    ):
        for name, counts in csv_counts(path, results, assisted).items():
            people.setdefault(name, {}).update(counts)
    if not people:
        raise SystemExit("No hand labels or blind counts found.")
    if any("[from suggestions]" in name for name in people):
        print(
            "WARNING: counts that started from a method's circles favour that method. "
            "Do not report those rows as accuracy."
        )

    for (a_name, a), (b_name, b) in combinations(people.items(), 2):
        rows = refs.agreement(a, b)
        if not rows:
            continue
        print(f"\nAGREEMENT  {a_name} vs {b_name}")
        print(f"{'patch':<7}{a_name[:9]:>10}{b_name[:9]:>10}{'differ':>9}{'F1':>7}")
        for r in rows:
            print(
                f"{r['patch']:<7}{r['a']:>10}{r['b']:>10}{r['differ']:>8.0%}{r['f1']:>7.2f}"
            )

    methods = list(results["m1"])
    for name, truth in people.items():
        patch_list = ", ".join(sorted(truth))
        print(f"\nMETHODS against {name}  ({len(truth)} patches: {patch_list})")
        print(
            f"{'method':<15}{'counted':>8}{'ref':>6}{'P':>6}{'R':>6}{'F1':>6}{'med.err':>9}{'within20':>10}"
        )
        for method in methods:
            s = refs.score({p: results[p][method] for p in results}, truth)
            print(
                f"{method:<15}{s['counted']:>8}{s['reference']:>6}{s['p']:>6.2f}{s['r']:>6.2f}"
                f"{s['f1']:>6.2f}{s['median_error']:>9.0%}{s['within20']:>10.0%}"
            )
    print(
        f"\nProposed pass mark: F1 {PASS_F1} or more and count within {PASS_COUNT:.0%}."
    )


if __name__ == "__main__":
    main()
