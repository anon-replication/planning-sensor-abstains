"""Numerical checks for responses that use the whole confirmation (Claude draft, 30 Nov 2026;
standard library). Model and exact solver as in check_shared_query.py.

    python3 -I theory/check_whole_reply.py

A fresh reply reveals every key's value; a stale one repeats the stored values. So a reply either
shows a change on some key, which proves it fresh and reveals every key, or shows every key as
stored, which happens with probability s + (1 - s) P0, where P0 = P(no key of the notice changed).
Conditional on the whole reply, key k's loss when the reply arrives at t is
    R_k(t) = pi_k (1 - s) min{h(t), A_K} + min{ s pi_k A_K,
                                      s pi_k A_H + (s + (1 - s) P0 - s pi_k) B_H + (s + (1 - s) P0) h(t) },
so beyond the marginals pi_k the joint model enters only through P0. The slope in h(t) is at
most pi_k (1 - s) or s + (1 - s)(pi_k + P0), and both are at most 1 because P0 <= 1 - pi_k.

Checks:
  1. the endpoint rule of Corollary 1 with these R_k equals the exact optimum over query times and
     hedge times (any P0 in its feasible range max(0, 1 - sum_k pi_k) <= P0 <= 1 - max_k pi_k);
  2. by how much it improves on the own-value rule (each key reads only its own value);
  3. a two-week example to check by hand;
  4. with one pi and one change event (P0 = 1 - pi), whole-reply and own-value responses coincide.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_shared_query import SHAPES, exact, r_full, r_own, rule  # noqa: E402


def instance(rng):
    n = rng.choice((2, 3))
    pis = [rng.uniform(0.05, 0.95) for _ in range(n)]
    keys = tuple((rng.randint(1, 5), pis[i], rng.uniform(0.5, 5), rng.uniform(0, 1.5),
                  rng.uniform(0, 1.5)) for i in range(n))
    lo, hi = max(0.0, 1 - sum(pis)), 1 - max(pis)
    return keys, rng.uniform(0.1, 0.9), rng.choice((0.0, rng.uniform(0, 0.6))), \
        rng.uniform(0.005, 0.3), rng.uniform(0, 0.6), rng.uniform(lo, hi)


def main(N=1000):
    ok, rng = True, random.Random(20261201)
    print("1-2. whole-reply endpoint rule against the exact whole-reply optimum; gain over own-value rule")
    for shape, mk in SHAPES.items():
        above, worst, gains = 0, 0.0, []
        for _ in range(N):
            keys, rho, s, c, kappa, P0 = instance(rng)
            h = mk(c)
            e = exact(keys, rho, s, h, kappa, r_full, P0)
            r = rule(keys, rho, s, h, kappa, r_full, P0)[0]
            own = rule(keys, rho, s, h, kappa, r_own, None)[0]
            above += r - e > 1e-9
            worst = max(worst, (r - e) / max(e, 1e-12))
            gains.append((own - e) / max(own, 1e-12))
        gains.sort()
        better = sum(g > 1e-9 for g in gains)
        print(f"  {shape:8s} rule above exact in {above:4d} of {N} (worst relative gap {worst:.1e});"
              f" whole reply better than own value in {better}, median {gains[N // 2]:.3f},"
              f" 90th percentile {gains[int(.9 * N)]:.3f}, max {gains[-1]:.3f}")
        if shape != "cubic":
            ok &= above == 0 and worst < 1e-12

    # 3. Two weeks, both locking at period 1; the reply arrives at period 1 with probability 1.
    # Week 1: pi = 0.5; week 2: pi = 0.5, A_K = 4, A_H = 0.5, B_H = 1; independent, so P0 = 0.25;
    # s = 0.5; h(t) = 0.1 t. The query is already sent (kappa irrelevant).
    s, P0, h = 0.5, 0.25, (lambda t: 0.1 * t)
    w2 = (1, 0.5, 4.0, 0.5, 1.0)
    own = r_own(1, *w2[1:], s, h, None)
    full = r_full(1, *w2[1:], s, h, P0)
    # by hand: own value, week 2 shown as stored: P = s pi + 1 - pi = 0.75, posterior 1/3;
    #   keep 0.25*4 = 1.0, hedge 0.25*0.5 + 0.5*1 + 0.75*0.1 = 0.7 -> hedge; plus fresh change 0.25*0.1
    #   = 0.025 -> 0.725. Whole reply: all shown stored with P = s + (1-s) P0 = 0.625 (week 2 changed in
    #   0.25 of it); keep 1.0, hedge 0.25*0.5 + 0.375*1 + 0.625*0.1 = 0.5625 -> hedge; when week 1 shows
    #   a change and week 2 does not (P = 0.5*0.5*0.5 = 0.125), keep at 0 instead of hedging -> 0.5875.
    print(f"3. two-week example: week 2 loss own value {own:.4f} (by hand 0.725),"
          f" whole reply {full:.4f} (by hand 0.5875)")
    ok &= abs(own - 0.725) < 1e-12 and abs(full - 0.5875) < 1e-12

    # 4. one pi, one change event
    same, rng4 = True, random.Random(4)
    for _ in range(200):
        n, pi = rng4.choice((2, 3)), rng4.uniform(0.05, 0.95)
        keys = tuple((rng4.randint(1, 5), pi, rng4.uniform(0.5, 5), rng4.uniform(0, 1.5),
                      rng4.uniform(0, 1.5)) for _ in range(n))
        rho, s, c, kappa = rng4.uniform(0.1, 0.9), rng4.uniform(0, 0.6), rng4.uniform(0.005, 0.3), rng4.uniform(0, 0.6)
        h = SHAPES["linear"](c)
        same &= abs(exact(keys, rho, s, h, kappa, r_own, None) - exact(keys, rho, s, h, kappa, r_full, 1 - pi)) < 1e-12
    print(f"4. one pi, one change event: whole reply = own value in 200 of 200: {same}")
    ok &= same
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
