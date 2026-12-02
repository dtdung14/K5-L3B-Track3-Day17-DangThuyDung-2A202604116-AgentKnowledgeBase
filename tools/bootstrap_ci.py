"""Paired bootstrap confidence intervals for benchmark accuracy differences (Checkpoint 7, Q5).

Reads out/bench_results.jsonl (last run per system/question wins, as in kb.benchmark.report),
resamples the QUESTIONS with replacement, and for each resample computes
    accuracy(system A) - accuracy(system B)
on the same resampled questions (paired: both systems see the same draw). The 2.5th and 97.5th
percentiles of those differences form the 95% interval. An interval that contains 0 means the
25 questions are not enough evidence that one system beats the other.

    python tools/bootstrap_ci.py                              # every system vs flat
    python tools/bootstrap_ci.py --a hybrid --b flat          # one pair
    python tools/bootstrap_ci.py --a hybrid --b flat --types multi_hop,cross_component,conflict
    python tools/bootstrap_ci.py --resamples 10000 --seed 7
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "out" / "bench_results.jsonl"
ORDER = ["closed_book", "flat", "agentic", "wiki", "graph", "hybrid"]


def load_scores(types: set[str] | None) -> tuple[dict[str, dict[str, float]], list[str]]:
    """{system: {question_id: score}} using the latest row per (system, id), and the sorted ids."""
    if not RESULTS.exists():
        sys.exit(f"{RESULTS} not found: run `python -m kb.benchmark` first")
    latest: dict[tuple[str, str], dict] = {}
    for line in RESULTS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            latest[(row["system"], row["id"])] = row
    scores: dict[str, dict[str, float]] = {}
    for (system, qid), row in latest.items():
        if types and row["type"] not in types:
            continue
        scores.setdefault(system, {})[qid] = float(row["score"])
    ids = sorted({qid for per_q in scores.values() for qid in per_q})
    return scores, ids


def percentile(sorted_xs: list[float], p: float) -> float:
    """Linear-interpolated percentile of an already sorted list (p in [0, 100])."""
    k = (len(sorted_xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (k - lo)


def paired_bootstrap(a: list[float], b: list[float], resamples: int, rng: random.Random) -> list[float]:
    n = len(a)
    diffs = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(a[i] - b[i] for i in idx) / n)
    diffs.sort()
    return diffs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", help="system A (default: every system except --b)")
    ap.add_argument("--b", default="flat", help="system B, the baseline (default: flat)")
    ap.add_argument("--types", help="comma-separated question types to keep, e.g. multi_hop,conflict")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=17, help="fixed seed so the interval is reproducible")
    args = ap.parse_args()

    types = set(args.types.split(",")) if args.types else None
    scores, all_ids = load_scores(types)
    if args.b not in scores:
        sys.exit(f"unknown system {args.b!r}; have {sorted(scores)}")
    systems_a = [args.a] if args.a else [s for s in ORDER if s in scores and s != args.b]

    scope = f"types={sorted(types)}" if types else "all question types"
    print(f"Paired bootstrap, {args.resamples} resamples, seed={args.seed}, {scope}")
    print(f"{'A':12s} {'B':8s} {'n':>3s} {'acc A':>7s} {'acc B':>7s} {'A - B':>7s}   95% CI of A - B      verdict")
    for sa in systems_a:
        if sa not in scores:
            sys.exit(f"unknown system {sa!r}; have {sorted(scores)}")
        ids = [q for q in all_ids if q in scores[sa] and q in scores[args.b]]   # only questions both answered
        if not ids:
            print(f"{sa:12s} {args.b:8s}   0  (no shared questions)")
            continue
        a = [scores[sa][q] for q in ids]
        b = [scores[args.b][q] for q in ids]
        rng = random.Random(args.seed)             # same seed per pair: every pair is reproducible on its own
        diffs = paired_bootstrap(a, b, args.resamples, rng)
        lo, hi = percentile(diffs, 2.5), percentile(diffs, 97.5)
        acc_a, acc_b = sum(a) / len(a), sum(b) / len(b)
        verdict = "contains 0: no clear winner" if lo <= 0 <= hi else ("A better" if lo > 0 else "B better")
        print(f"{sa:12s} {args.b:8s} {len(ids):3d} {acc_a:7.1%} {acc_b:7.1%} {acc_a - acc_b:+7.1%}   "
              f"[{lo:+7.1%}, {hi:+7.1%}]   {verdict}")


if __name__ == "__main__":
    main()
