"""Numerical check of Theorem 1 (one shared confirmation decomposes by key); Claude draft, 3 Dec 2026.

    python3 -I theory/check_decomposition.py      # from the repository root

Claim checked, for additive per-key losses, any nondecreasing late-change cost h, one confirmation
with any delay distribution that does not depend on when it is sent (pmf p(1), p(2), ...; the
missing mass means the reply never comes), state-independent staleness, own-value or whole-reply
responses:
  (a) some optimal policy sends the confirmation at period 0 or never;
  (b) with it sent at 0, the optimum is sum_k D_k(0), where
        D_k(tau_k) = min(pi_k A_K, H_k(tau_k)),
        D_k(t)     = min(H_k(t), g(t+1) R_k(t+1) + (1 - g(t+1)) D_k(t+1)),
      H_k(t) = L_H,k + h(t), g(m) = p(m) / P(delay >= m) the arrival hazard;
  (c) the optimum is min(sum_k V_k, kappa + sum_k D_k(0)), V_k = min(pi_k A_K, H_k(0)).
Compared with exact joint backward induction over send time, hedged subsets and arrival.
Second check (negative control): if the delay depends on the send time (later sends arrive
sooner), part (a) can fail; the paper reports 47 of 300 instances.
Standard library only. Exits 1 if either result changes.
"""

from __future__ import annotations

import functools
import itertools
import math
import random
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_shared_query import r_full, r_own  # noqa: E402


def hazards(pmf, T):
    g, left = [0.0], 1.0
    for m in range(1, T + 2):
        pm = pmf[m - 1] if m - 1 < len(pmf) else 0.0
        g.append(pm / left if left > 1e-15 else 0.0)
        left -= pm
    return g


def exact(keys, g, s, h, kappa, R, P0):
    n, T = len(keys), max(k[0] for k in keys)
    LH = [pi * AH + (1 - pi) * BH for _, pi, AK, AH, BH in keys]

    def open_keys(t, H):
        return [i for i in range(n) if not (H >> i) & 1 and keys[i][0] >= t]

    @functools.lru_cache(None)
    def V(t, q, H):
        if t > T:
            return 0.0
        if 0 <= q < t:
            gm = g[t - q]
            got = sum(R(t, *keys[i][1:], s, h, P0) for i in open_keys(t, H))
            return gm * got + (1 - gm) * decide(t, q, H)
        return decide(t, q, H)

    def decide(t, q, H):
        op, best = open_keys(t, H), math.inf
        for send in ((0, 1) if q < 0 else (0,)):
            for r in range(len(op) + 1):
                for sub in itertools.combinations(op, r):
                    cost, H2 = kappa * send + sum(LH[i] + h(t) for i in sub), H
                    for i in sub:
                        H2 |= 1 << i
                    for i in op:
                        if keys[i][0] == t and not (H2 >> i) & 1:
                            cost += keys[i][1] * keys[i][2]
                            H2 |= 1 << i
                    best = min(best, cost + V(t + 1, t if send else q, H2))
        return best

    # also the best value when the confirmation may only be sent at period 0 or never
    return V(0, -1, 0)


def decomposed(keys, g, s, h, kappa, R, P0):
    with_q = without_q = 0.0
    for tau, pi, AK, AH, BH in keys:
        LH = pi * AH + (1 - pi) * BH
        without_q += min(pi * AK, LH + h(0))
        D = min(pi * AK, LH + h(tau))
        for t in range(tau - 1, -1, -1):
            D = min(LH + h(t), g[t + 1] * R(t + 1, pi, AK, AH, BH, s, h, P0) + (1 - g[t + 1]) * D)
        with_q += D
    return min(without_q, kappa + with_q), kappa + with_q < without_q


def delay_pmf(rng, kind):
    if kind == "geometric":
        rho = rng.uniform(0.1, 0.9)
        return [rho * (1 - rho) ** (d - 1) for d in range(1, 40)]
    if kind == "fixed":
        d = rng.randint(1, 4)
        return [1.0 if m == d else 0.0 for m in range(1, 5)]
    if kind == "uniform":
        hi = rng.randint(1, 5)
        return [1 / hi] * hi
    if kind == "lossy":                       # may never arrive
        w = [rng.random() for _ in range(rng.randint(1, 5))]
        total = sum(w) / rng.uniform(0.3, 1.0)
        return [x / total for x in w]
    w = [rng.random() ** 3 for _ in range(6)]  # arbitrary, increasing or decreasing hazard
    return [x / sum(w) for x in w]


SHAPES = {"constant": lambda c: (lambda t: c * (t > 0)), "linear": lambda c: (lambda t: c * t),
          "sqrt": lambda c: (lambda t: c * math.sqrt(t)), "cubic": lambda c: (lambda t: c * t ** 3 / 8),
          "step": lambda c: (lambda t: 2 * c * (t >= 2))}


def exact_dep(keys, rhos, s, h, kappa, R, P0):
    n, T = len(keys), max(k[0] for k in keys)
    LH = [pi * AH + (1 - pi) * BH for _, pi, AK, AH, BH in keys]
    op_ = lambda t, H: [i for i in range(n) if not (H >> i) & 1 and keys[i][0] >= t]
    @functools.lru_cache(None)
    def V(t, q, H):
        if t > T: return 0.0
        if 0 <= q < t:
            got = sum(R(t, *keys[i][1:], s, h, P0) for i in op_(t, H))
            return rhos[q] * got + (1 - rhos[q]) * dec(t, q, H)
        return dec(t, q, H)
    def dec(t, q, H):
        op, best = op_(t, H), math.inf
        for send in ((0, 1) if q < 0 else (0,)):
            for r in range(len(op) + 1):
                for sub in itertools.combinations(op, r):
                    cost, H2 = kappa * send + sum(LH[i] + h(t) for i in sub), H
                    for i in sub: H2 |= 1 << i
                    for i in op:
                        if keys[i][0] == t and not (H2 >> i) & 1:
                            cost += keys[i][1] * keys[i][2]; H2 |= 1 << i
                    best = min(best, cost + V(t + 1, t if send else q, H2))
        return best
    return V(0, -1, 0)

def negative_control():
    rng, worse = random.Random(5), 0
    for _ in range(300):
        keys = tuple((rng.randint(2, 4), rng.uniform(.05, .95), rng.uniform(1, 5), rng.uniform(0, 1.5),
                      rng.uniform(0, 1.5)) for _ in range(2))
        rhos = sorted(rng.uniform(.05, .95) for _ in range(5))   # later sends arrive faster
        s, kappa, c = rng.uniform(0, .8), rng.uniform(0, .6), rng.uniform(0, .5)
        h = lambda t, c=c: c * t  # noqa: E731
        g = [0.0] + [rhos[0]] * 6
        P0 = 1 - max(k[1] for k in keys)
        opt = exact_dep(keys, rhos, s, h, kappa, r_own, P0)
        d, _ = decomposed(keys, g, s, h, kappa, r_own, P0)
        worse += d - opt > 1e-9
    return worse


def main():
    rng = random.Random(20261203)
    worst, sent_gap, cases, paid = 0.0, 0.0, 0, 0
    for kind in ("geometric", "fixed", "uniform", "lossy", "arbitrary"):
        for shape, make in SHAPES.items():
            for R in (r_own, r_full):
                for _ in range(60):
                    n = rng.randint(1, 3)
                    keys = tuple((rng.randint(0, 4), rng.uniform(.05, .95), rng.uniform(1, 5),
                                  rng.uniform(0, 1.5), rng.uniform(0, 1.5)) for _ in range(n))
                    pis = [k[1] for k in keys]
                    P0 = rng.uniform(max(0, 1 - sum(pis)), 1 - max(pis))
                    s, kappa, h = rng.uniform(0, .8), rng.uniform(0, .6), make(rng.uniform(0, .5))
                    g = hazards(delay_pmf(rng, kind), max(k[0] for k in keys))
                    opt = exact(keys, g, s, h, kappa, R, P0)
                    dec, sends = decomposed(keys, g, s, h, kappa, R, P0)
                    worst = max(worst, abs(dec - opt))
                    paid += sends
                    cases += 1
                print(f"{kind:9s} {shape:8s} {R.__name__:6s} worst |decomposition - exact| so far {worst:.1e}")
    print(f"instances {cases}; confirmation sent in {paid}; worst absolute gap {worst:.2e}")
    worse = negative_control()
    print(f"negative control, send-time-dependent delay: period-0 send above the optimum in {worse} of 300")
    ok = worst < 1e-10 and worse == 47
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
