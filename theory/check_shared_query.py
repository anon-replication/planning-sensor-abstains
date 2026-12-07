"""Numerical checks for Corollary 1 (one paid confirmation shared by several keys) and the
convex example after Proposition 4 (Claude draft, 30 Nov 2026; standard library).

    python3 -I theory/check_shared_query.py

Model: keys k = 1..n (plant-weeks), key k locks at tau_k. One confirmation, if sent, costs kappa
once; it arrives in period d >= 1 after it is sent with probability rho (1 - rho)^(d - 1), the
same arrival for every key; it is fresh with probability 1 - s (reveals every key's true value)
and otherwise stale (reports the stored state for every key). Arrival and staleness do not
depend on the state, so with no reply the beliefs stay fixed. Key k changed with probability
pi_k. Losses add over keys: keep costs A_K on a changed key and 0 otherwise (decided at the lock,
free); a hedge costs A_H / B_H on a changed / unchanged key plus h(t) when made at t; after a
fresh reply showing a change the key is released exactly at cost h(t), or kept (loss A_K) if cheaper
(7 Dec 2026 correction; one changed state per key, so E[min{h, L_K}] = min{h, A_K}). A change commits.

Two ways to respond to a reply:
  own value  each key acts on its own reported value only (changed, or as stored), as the
             study's replay does (e2_epochs.py, plan and _realised);
  full reply each key may also use the other keys' values in the same reply: a change shown on
             any key proves the reply fresh, so a key shown as stored is then unchanged.
With one pi shared by all keys and one change event (the paper's model), the two coincide.

The rule (Corollary 1): V_k = min(pi_k A_K, L_H,k + h(0)) (keep at the lock or hedge at once,
no query); W_k = min(F_k(0), F_k(tau_k)) (with the query sent: hedge at once, or wait for the
reply and, if none has come by tau_k, take the cheaper of keep and a hedge); send at period 0 iff
sum_k (V_k - W_k) > kappa. The exact optimum is backward induction over the period the query is
sent (or never) and the period each key is hedged.
"""

from __future__ import annotations

import functools
import itertools
import math
import random


def r_own(t, pi, AK, AH, BH, s, h, P0=None):
    """Expected loss of an open key when the reply arrives at t; responses use its own value."""
    return pi * (1 - s) * min(h(t), AK) + min(pi * s * AK,
                                     pi * s * AH + (1 - pi) * BH + (pi * s + 1 - pi) * h(t))


def r_full(t, pi, AK, AH, BH, s, h, P0):
    """The same when the key may use the whole reply; P0 = P(no key of the notice changed)."""
    shown_none = s + (1 - s) * P0          # every key shown as stored
    return pi * (1 - s) * min(h(t), AK) + min(s * pi * AK,
                                     s * pi * AH + (shown_none - s * pi) * BH + shown_none * h(t))


def F(T, key, rho, s, h, R, P0):
    """Expected loss of 'hedge at T unless the reply came first' (T = tau: keep or hedge)."""
    tau, pi, AK, AH, BH = key
    LH = pi * AH + (1 - pi) * BH
    total, alive = 0.0, 1.0
    for d in range(1, T + 1):
        total += alive * rho * R(d, pi, AK, AH, BH, s, h, P0)
        alive *= 1 - rho
    end = min(pi * AK, LH + h(tau)) if T == tau else LH + h(T)
    return total + alive * end


def rule(keys, rho, s, h, kappa, R, P0):
    V = [min(pi * AK, pi * AH + (1 - pi) * BH + h(0)) for _, pi, AK, AH, BH in keys]
    W = [min(F(0, k, rho, s, h, R, P0), F(k[0], k, rho, s, h, R, P0)) for k in keys]
    save = sum(V) - sum(W)
    solo = [v - w for v, w in zip(V, W)]
    return (kappa + sum(W) if save > kappa else sum(V)), save, solo


def exact(keys, rho, s, h, kappa, R, P0, *, count_states=False):
    """Return optimal expected loss, with the memoized state count if requested."""
    n, T = len(keys), max(k[0] for k in keys)
    LH = [pi * AH + (1 - pi) * BH for _, pi, AK, AH, BH in keys]

    def open_keys(t, H):
        return [i for i in range(n) if not (H >> i) & 1 and keys[i][0] >= t]

    @functools.lru_cache(None)
    def V(t, q, H):          # no reply yet at the start of t; q: period sent (-1: not sent)
        if t > T:
            return 0.0
        if 0 <= q < t:
            got = sum(R(t, *keys[i][1:], s, h, P0) for i in open_keys(t, H))
            return rho * got + (1 - rho) * decide(t, q, H)
        return decide(t, q, H)

    def decide(t, q, H):
        op, best = open_keys(t, H), math.inf
        for send in ((0, 1) if q < 0 else (0,)):
            for r in range(len(op) + 1):
                for sub in itertools.combinations(op, r):
                    cost, H2 = kappa * send + sum(LH[i] + h(t) for i in sub), H
                    for i in sub:
                        H2 |= 1 << i
                    for i in op:                       # locking now and not hedged: keep
                        if keys[i][0] == t and not (H2 >> i) & 1:
                            cost += keys[i][1] * keys[i][2]
                            H2 |= 1 << i
                    best = min(best, cost + V(t + 1, t if send else q, H2))
        return best

    loss = V(0, -1, 0)
    return (loss, V.cache_info().currsize) if count_states else loss


SHAPES = {"constant": lambda c: (lambda t: c * (t > 0)), "linear": lambda c: (lambda t: c * t),
          "sqrt": lambda c: (lambda t: c * math.sqrt(t)), "cubic": lambda c: (lambda t: c * t ** 3 / 4)}


def instance(rng, shared):
    n = rng.choice((2, 3))
    pis = [rng.uniform(0.05, 0.95)] * n if shared else [rng.uniform(0.05, 0.95) for _ in range(n)]
    keys = tuple((rng.randint(1, 5), pis[i], rng.uniform(0.5, 5), rng.uniform(0, 1.5),
                  rng.uniform(0, 1.5)) for i in range(n))
    return keys, rng.uniform(0.1, 0.9), rng.choice((0.0, rng.uniform(0, 0.6))), \
        rng.uniform(0.005, 0.3), rng.uniform(0, 0.6)


def main(N=1000):
    ok = True
    # 1. Convex example after Proposition 4 (one key)
    key, h = (2, 0.5, 4.0, 0.5, 1.0), (lambda t: 0.2 * t ** 3)
    Fs = [F(T, key, 0.5, 0.0, h, r_own, None) for T in range(3)]
    lock = "keep" if 0.5 * 4.0 <= 0.5 * 0.5 + 0.5 * 1.0 + h(2) else "hedge"
    best = exact((key,), 0.5, 0.0, h, 0.0, r_own, None)
    print(f"convex example: F = {[round(x, 6) for x in Fs]}, at the lock: {lock}, exact optimum {best:.6f}")
    ok &= [round(x, 6) for x in Fs] == [0.75, 0.525, 0.75] and lock == "keep" and abs(best - 0.525) < 1e-12

    rng = random.Random(20261130)
    for label, shared in (("one pi for all keys (the paper's model)", True),
                          ("a pi per key, own-value responses (the study's replay)", False)):
        print(label)
        for shape, mk in SHAPES.items():
            above, worst, joint = 0, 0.0, 0
            for _ in range(N):
                keys, rho, s, c, kappa = instance(rng, shared)
                h = mk(c)
                e = exact(keys, rho, s, h, kappa, r_own, None)
                r, save, solo = rule(keys, rho, s, h, kappa, r_own, None)
                above += r - e > 1e-9
                worst = max(worst, (r - e) / max(e, 1e-12))
                joint += save > kappa and all(x <= kappa for x in solo)
            print(f"  {shape:8s} rule above exact in {above:4d} of {N}, worst relative gap {worst:.1e};"
                  f" query pays only jointly in {joint}")
            if shape != "cubic":
                ok &= above == 0 and worst < 1e-12

    # 3. What own-value responses leave out: the exact optimum with full-reply responses
    print("a pi per key: own-value rule against the full-reply optimum")
    for dep in ("independent", "comonotone"):
        for shape in ("linear",):
            gaps, better, rule_full_ok = [], 0, True
            for _ in range(N):
                keys, rho, s, c, kappa = instance(rng, False)
                h = SHAPES[shape](c)
                pis = [k[1] for k in keys]
                P0 = math.prod(1 - p for p in pis) if dep == "independent" else 1 - max(pis)
                own, _, _ = rule(keys, rho, s, h, kappa, r_own, None)
                full = exact(keys, rho, s, h, kappa, r_full, P0)
                rule_full_ok &= abs(rule(keys, rho, s, h, kappa, r_full, P0)[0] - full) < 1e-9
                better += own - full > 1e-9
                gaps.append((own - full) / max(own, 1e-12))
            gaps.sort()
            print(f"  {dep:11s} {shape}: full-reply optimum lower in {better} of {N}; relative gap median"
                  f" {gaps[N // 2]:.3f}, 90th percentile {gaps[int(N * .9)]:.3f}, max {gaps[-1]:.3f};"
                  f" Corollary 1 with full-reply values equals that optimum: {rule_full_ok}")
            ok &= rule_full_ok
    # with one pi and one change event the two responses coincide
    keys, rho, s, c, kappa = instance(random.Random(1), True)
    h = SHAPES["linear"](c)
    same = abs(exact(keys, rho, s, h, kappa, r_own, None)
               - exact(keys, rho, s, h, kappa, r_full, 1 - keys[0][1])) < 1e-12
    print(f"one pi, one change event: own-value and full-reply optima equal: {same}")
    ok &= same
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
