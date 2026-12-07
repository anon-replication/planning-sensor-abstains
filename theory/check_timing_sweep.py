"""Synthetic sweep: when does hedging at once beat waiting for the confirmation? (post hoc, 2 Dec 2026)

    python3 -I theory/check_timing_sweep.py            # from the repository root
    python3 -I theory/check_timing_sweep.py --csv out.csv

Standard library only, no model calls, under a minute. Exploratory: written after the prospective
results were known, at a reviewer's request, to isolate the timing choice of Proposition 4.

One key, linear late-change cost h(t) = h0 + c t / tau, model and functions as in
check_costly_deferral.py. For each sampled instance it compares
  - hedge at once, F(0), with
  - forced wait, F(tau): act on a reply that arrives by the lock time, otherwise the cheaper of
    keep and a hedge at tau,
and the exact optimum by backward induction (dp). "Timing matters" means F(0) < F(tau); the gain is
F(tau) - F(0), reported relative to F(tau).

The shares describe the sampled parameter ranges below. They are not an estimate of how often
timing matters in operations.

  A_K ~ U(1, 10), A_H ~ U(0, A_K), B_H ~ U(0, 5), s ~ U(0, 0.9), rho ~ U(0.05, 0.9),
  tau ~ {1, ..., 12}, h0 ~ U(0, 2), c ~ U(0, 3), pi ~ U(0, 1); 20,000 instances, seed 7.

Prints the headline and the grid by rho, s, c and tau, and writes the grid to --csv
(default: timing_sweep.csv next to this file). Exits 1 if
  - min(F(0), F(tau)) differs from the backward-induction optimum on any instance (Proposition 4);
  - the headline differs from the reported one: 2,095 of 20,000 instances, median relative gain 15.4%
    (2,128 and 15.5% before the 7 Dec 2026 correction that lets a key keep after a fresh change).
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_costly_deferral import F, dp  # noqa: E402

N, SEED = 20000, 7
EXPECTED_COUNT, EXPECTED_MEDIAN = 2095, 0.154

BINS = {
    "rho": (0, [0.05, 0.2, 0.5, 0.9]),
    "s": (1, [0.0, 0.3, 0.6, 0.9]),
    "c": (2, [0.0, 1.0, 2.0, 3.0]),
    "tau": (3, [1, 3, 7, 13]),
}


def sample(rng: random.Random):
    """One instance; the draw order is fixed so that the seed reproduces the reported counts."""
    A_K = rng.uniform(1, 10)
    A_H = rng.uniform(0, A_K)
    B_H = rng.uniform(0, 5)
    s = rng.uniform(0, 0.9)
    rho = rng.uniform(0.05, 0.9)
    tau = rng.randint(1, 12)
    h0, c = rng.uniform(0, 2), rng.uniform(0, 3)
    pi = rng.uniform(0, 1)
    h = lambda t, h0=h0, c=c, tau=tau: h0 + c * t / tau  # noqa: E731
    return dict(tau=tau, rho=rho, A_K=A_K, A_H=A_H, B_H=B_H, s=s, h=h), pi, c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=Path(__file__).resolve().parent / "timing_sweep.csv")
    args = ap.parse_args()

    rng = random.Random(SEED)
    rows, worst_gap = [], 0.0
    for _ in range(N):
        p, pi, c = sample(rng)
        f0, ft = F(0, pi, **p), F(p["tau"], pi, **p)
        v, _ = dp(pi, **p)
        worst_gap = max(worst_gap, (min(f0, ft) - v) / max(v, 1e-9))
        gain = max(0.0, ft - f0)
        rows.append((p["rho"], p["s"], c, p["tau"], gain, ft))

    pos = sorted(r[4] / r[5] for r in rows if r[4] > 1e-9)
    median = pos[len(pos) // 2]
    print(f"Instances: {N:,}; hedge at once strictly below forced wait: {len(pos):,} "
          f"({100 * len(pos) / N:.1f}%)")
    print(f"Relative gain where it is: median {median:.3f}, 90th percentile "
          f"{pos[int(0.9 * len(pos))]:.3f}, max {pos[-1]:.3f}")
    print(f"Endpoint rule vs backward induction: worst relative gap {worst_gap:.1e}")

    grid = []
    for name, (idx, edges) in BINS.items():
        for lo, hi in zip(edges, edges[1:]):
            sub = [r for r in rows if lo <= r[idx] < hi]
            k = sum(r[4] > 1e-9 for r in sub)
            mean_rel = sum(r[4] / r[5] for r in sub) / len(sub)
            grid.append(dict(parameter=name, low=lo, high=hi, instances=len(sub), timing_matters=k,
                             share=round(k / len(sub), 3), mean_relative_gain=round(mean_rel, 4)))
            print(f"  {name:3s} [{lo}, {hi}): {k:5d} of {len(sub):5d} ({k / len(sub):.2f}); "
                  f"mean relative gain {mean_rel:.3f}")
    with args.csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(grid[0]))
        w.writeheader()
        w.writerows(grid)
    print(f"Grid written to {args.csv.name}")

    fail = []
    if worst_gap > 1e-9:
        fail.append(f"endpoint rule above the optimum by {worst_gap:.2e}")
    if len(pos) != EXPECTED_COUNT:
        fail.append(f"count {len(pos)} != {EXPECTED_COUNT}")
    if round(median, 3) != EXPECTED_MEDIAN:
        fail.append(f"median {median:.3f} != {EXPECTED_MEDIAN}")
    print("FAIL: " + "; ".join(fail) if fail else "OK")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
