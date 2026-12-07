"""Post hoc synthetic comparison of exact joint search and per-key backward induction.

Run with Python 3 from the repository root:
    python3 -I theory/benchmark_joint_planner.py

The CSV records deterministic counts and absolute and relative expected-loss gaps. Timings
printed to stdout are illustrative medians for one process on the current host.
For each key count, both schedules and all cost shapes use the same 40 draws
(seed 20261203 plus the key count).
Per-key beliefs, costs and confirmation parameters are sampled independently.
The joint probability of no change is sampled in its feasible interval given
the marginals. Linear, cubic and step costs share the same cost at the horizon.
Both solvers receive the same whole-reply model and pay the query fee once.
"""

import csv
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_shared_query import exact, r_full, rule


def decomposed(keys, rho, stale, cost, fee, no_change):
    """Optimize each key before receipt, then compare sending once with no query."""
    with_query = without_query = 0.0
    for lock, belief, keep, hedge_change, hedge_quiet in keys:
        hedge_loss = belief * hedge_change + (1 - belief) * hedge_quiet
        keep_loss = belief * keep
        without_query += min(keep_loss, hedge_loss + cost(0))
        value = min(keep_loss, hedge_loss + cost(lock))
        for period in range(lock - 1, -1, -1):
            reply = r_full(period + 1, belief, keep, hedge_change, hedge_quiet,
                           stale, cost, no_change)
            value = min(hedge_loss + cost(period), rho * reply + (1 - rho) * value)
        with_query += value
    return min(without_query, fee + with_query)


def run():
    rows = []
    for size, clustered in ((2, False), (4, False), (6, False), (8, False), (8, True)):
        rng = random.Random(20261203 + size)
        locks = (size,) * size if clustered else tuple(range(1, size + 1))
        states, joint_ms, per_key_ms = [], [], []
        shapes = ('linear', 'cubic', 'step')
        gaps = {shape: [] for shape in shapes}
        relative_gaps = {shape: [] for shape in shapes}
        for _ in range(40):
            keys = tuple(
                (lock, rng.uniform(.05, .95), rng.uniform(1, 5),
                 rng.uniform(0, 1.5), rng.uniform(0, 1.5))
                for lock in locks
            )
            beliefs = [key[1] for key in keys]
            no_change = rng.uniform(max(0, 1 - sum(beliefs)), 1 - max(beliefs))
            rho, stale = rng.uniform(.15, .85), rng.uniform(0, .75)
            rate, fee = rng.uniform(.05, .5), rng.uniform(.02, .6)
            costs = {
                'linear': lambda t: rate * t,
                'cubic': lambda t: rate * size * (t / size) ** 3,
                'step': lambda t: rate * size if 2 * t >= size else 0,
            }
            for shape, cost in costs.items():
                start = perf_counter()
                optimum, count = exact(keys, rho, stale, cost, fee, r_full, no_change,
                                       count_states=True)
                elapsed_joint = perf_counter() - start
                start = perf_counter()
                fallback = decomposed(keys, rho, stale, cost, fee, no_change)
                elapsed_key = perf_counter() - start
                endpoint, _, _ = rule(keys, rho, stale, cost, fee, r_full, no_change)
                assert abs(fallback - optimum) < 1e-10, (size, shape, fallback, optimum)
                gap = endpoint - optimum
                assert gap >= -1e-10
                assert optimum > 0, (size, shape, optimum)
                if shape == 'linear':
                    assert gap < 1e-10
                    states.append(count)
                    joint_ms.append(1000 * elapsed_joint)
                    per_key_ms.append(1000 * elapsed_key)
                gaps[shape].append(max(0.0, gap))
                relative_gaps[shape].append(max(0.0, gap) / optimum)
        assert len(set(states)) == 1, states
        row = {
            'keys': size,
            'locks': 'clustered' if clustered else 'staggered',
            'joint_states': states[0],
            'key_period_entries': sum(lock + 1 for lock in locks),
            **{f'{shape}_max_gap': f'{max(gap):.6f}' for shape, gap in gaps.items()},
            **{f'{shape}_max_relative_gap': f'{max(gap):.6f}'
               for shape, gap in relative_gaps.items()},
        }
        rows.append(row)
        print(row, f'linear median ms: joint {median(joint_ms):.3f}, '
                   f'per-key {median(per_key_ms):.3f}')
    with Path(__file__).with_suffix('.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    run()
