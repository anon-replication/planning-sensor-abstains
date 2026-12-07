"""Numerical checks for the costly-deferral result (Claude draft, 25 Nov 2026; standard library).

    python3 -I theory/check_costly_deferral.py

Model (one key; keys decouple once the query is sent, see theory/proofs.pdf, Theorem 1):
periods t = 0..tau (tau = lock time). Belief pi that the notice changed the state; with no
reply, pi stays fixed (the reply's arrival does not depend on the state). One confirmation,
sent at t = 0, arrives in period d >= 1 with probability rho (1 - rho)^(d - 1); it is fresh
with probability 1 - s and then reveals the state; stale replies report "no change".
Actions: keep (the standing plan; free, decided at tau), hedge (loss A_H on a change, B_H on a
quiet notice) or exact (loss 0, only after a fresh change reply). Changing the release at time
t costs h(t), nondecreasing. A change commits: after hedging, later replies are ignored.

Claim: if h is nondecreasing and concave, an optimal policy hedges at t = 0 or waits (for the
reply, else to tau); it never hedges at 0 < t < tau with no reply. The beliefs where hedging
at once is optimal form an interval. Convex h can make an interior hedge time optimal.
"""

from __future__ import annotations

import math
import random


def reply_value(t, pi, A_K, A_H, B_H, s, h):
    """Expected loss when the reply arrives at t (then act at t; nothing more arrives)."""
    fresh_change = pi * (1 - s) * min(h(t), A_K)  # exact release at h(t), or keep (7 Dec 2026 correction)
    no_change = min(pi * s * A_K,  # keep
                    pi * s * A_H + (1 - pi) * B_H + (pi * s + 1 - pi) * h(t))  # hedge now
    return fresh_change + no_change


def dp(pi, tau, rho, A_K, A_H, B_H, s, h):
    """Exact optimum by backward induction over periods with no reply yet.
    Returns (value, first time the optimal policy hedges with no reply, or None)."""
    L_H = pi * A_H + (1 - pi) * B_H
    W = min(pi * A_K, L_H + h(tau))  # at the lock time with no reply
    hedge_at = {tau: L_H + h(tau) < pi * A_K}
    V = W
    for t in range(tau - 1, -1, -1):
        wait = rho * reply_value(t + 1, pi, A_K, A_H, B_H, s, h) + (1 - rho) * V
        hedge = L_H + h(t)
        hedge_at[t] = hedge < wait - 1e-12
        V = min(hedge, wait)
    first = next((t for t in range(tau + 1) if hedge_at[t]), None)
    return V, first


def F(T, pi, tau, rho, A_K, A_H, B_H, s, h):
    """Expected loss of 'hedge at T unless a reply came first' (T = tau includes keep)."""
    L_H = pi * A_H + (1 - pi) * B_H
    total, alive = 0.0, 1.0
    for d in range(1, T + 1):
        total += alive * rho * reply_value(d, pi, A_K, A_H, B_H, s, h)
        alive *= 1 - rho
    end = min(pi * A_K, L_H + h(tau)) if T == tau else L_H + h(T)
    return total + alive * end


def instance(rng, shape):
    A_K = rng.uniform(1, 10)
    A_H = rng.uniform(0, A_K)
    B_H = rng.uniform(0, 5)
    s = rng.uniform(0, 0.9)
    rho = rng.uniform(0.05, 0.9)
    tau = rng.randint(1, 12)
    h0, c = rng.uniform(0, 2), rng.uniform(0, 3)
    h = {"constant": lambda t: h0,
         "linear": lambda t: h0 + c * t / tau,
         "concave": lambda t: h0 + c * math.sqrt(t / tau),
         "convex": lambda t: h0 + c * (t / tau) ** 3}[shape]
    return dict(tau=tau, rho=rho, A_K=A_K, A_H=A_H, B_H=B_H, s=s, h=h)


def main():
    rng = random.Random(20261125)
    print("1. Endpoint rule vs exact optimum (hedge at 0 or wait); 2,000 instances per shape")
    for shape in ("constant", "linear", "concave", "convex"):
        worst, interior = 0.0, 0
        for _ in range(2000):
            p = instance(rng, shape)
            pi = rng.uniform(0, 1)
            v, first = dp(pi, **p)
            endpoint = min(F(0, pi, **p), F(p["tau"], pi, **p))
            worst = max(worst, (endpoint - v) / max(v, 1e-9))
            interior += first is not None and 0 < first < p["tau"]
        print(f"   {shape:8s}: interior hedge optimal in {interior:4d}; "
              f"worst relative gap of endpoint rule {worst:.2e}")

    print("2. Hedge-now beliefs form an interval (grid of 401 beliefs, concave and linear h)")
    breaks = 0
    for shape in ("linear", "concave"):
        for _ in range(500):
            p = instance(rng, shape)
            now = [F(0, i / 400, **p) <= F(p["tau"], i / 400, **p) for i in range(401)]
            runs = sum(1 for a, b in zip(now, now[1:]) if a != b)
            breaks += runs > 2
    print(f"   instances where the hedge-now set is not one interval: {breaks} of 1,000")


if __name__ == "__main__":
    main()
