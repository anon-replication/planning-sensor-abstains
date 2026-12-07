"""Numerical checks for the multi-epoch release model (Proposition 3; proofs in theory/proofs.pdf).

    python3 -B -I theory/check_multi_epoch.py

Standard library only; no model calls. Compares closed forms and the one-step query rule with
the exact optimum from dynamic programming on random instances (fixed seeds).
"""
import functools
import itertools
import math
import random
def solve(pi, s, rho, kappa, taus, A, B, max_queries=99):
    K = len(taus); T = max(taus)
    def post(n):
        return pi * s**n / (pi * s**n + 1 - pi)
    def key_loss(k, p):
        return min(p * A[k][r] + (1 - p) * B[k][r] for r in (0, 1))
    @functools.lru_cache(None)
    def V(t, rel, flight, n, known, used):
        if rel == (1 << K) - 1:
            return 0.0
        p = 0.0 if known else post(n)
        best = math.inf
        due = [k for k in range(K) if not rel >> k & 1 and taus[k] == t]
        free = [k for k in range(K) if not rel >> k & 1 and taus[k] > t]
        # release a subset of free keys now (due keys must be released now)
        for m in range(len(free) + 1):
            for sub in itertools.combinations(free, m):
                ks = due + list(sub)
                cost = sum(0.0 if known else key_loss(k, p) for k in ks)
                nrel = rel
                for k in ks: nrel |= 1 << k
                if nrel == (1 << K) - 1:
                    best = min(best, cost); continue
                for q in ((0, 1) if (not flight and not known and used < max_queries) else (0,)):
                    c = cost + q * kappa
                    fl = flight or q
                    if fl:
                        pa = rho  # arrives during (t, t+1]
                        ch = p * (1 - s)
                        cont = pa * (ch * V(t + 1, nrel, 0, n, 1, used + q)
                                     + (1 - ch) * V(t + 1, nrel, 0, n + 1, 0, used + q)) \
                            + (1 - pa) * V(t + 1, nrel, 1, n, 0, used + q)
                        best = min(best, c + cont)
                    else:
                        best = min(best, c + V(t + 1, nrel, 0, n, known, used))
        return best
    return V(0, 0, 0, 0, 0, 0)

def closed_form_single(pi, s, rho, kappa, taus, A, B):
    """Defer every key to its lock time; query at t=0 iff sum_k Q_k G_k > kappa."""
    L = lambda k, p: min(p * A[k][r] + (1 - p) * B[k][r] for r in (0, 1))
    Ls = lambda k: min(pi * s * A[k][r] + (1 - pi) * B[k][r] for r in (0, 1))
    base = sum(L(k, pi) for k in range(len(taus)))
    gain = sum((1 - (1 - rho) ** taus[k]) * (L(k, pi) - Ls(k)) for k in range(len(taus)))
    return base - max(0.0, gain - kappa), base, gain


def myopic(pi, s, rho, kappa, taus, A, B):
    """Defer each key to its lock time; whenever idle and the change is not known, send a query
    iff sum over keys still open after t of Q_k(t) * G_k(pi_n) > kappa (one-step value)."""
    K = len(taus)
    post = lambda n: pi * s**n / (pi * s**n + 1 - pi)
    L = lambda k, p: min(p * A[k][r] + (1 - p) * B[k][r] for r in (0, 1))
    Ls = lambda k, p: min(p * s * A[k][r] + (1 - p) * B[k][r] for r in (0, 1))
    @functools.lru_cache(None)
    def W(t, flight, n, known):
        if t > max(taus): return 0.0
        p = 0.0 if known else post(n)
        cost = sum(0.0 if known else L(k, p) for k in range(K) if taus[k] == t)
        if t == max(taus): return cost
        q = 0
        if not flight and not known:
            gain = sum((1 - (1 - rho) ** (taus[k] - t)) * (L(k, p) - Ls(k, p))
                       for k in range(K) if taus[k] > t)
            q = gain > kappa
        if flight or q:
            ch = p * (1 - s)
            nxt = rho * (ch * W(t + 1, 0, n, 1) + (1 - ch) * W(t + 1, 0, n + 1, 0)) \
                + (1 - rho) * W(t + 1, 1, n, 0)
            return cost + q * kappa + nxt
        return cost + W(t + 1, 0, n, known)
    return W(0, 0, 0, 0)


def monotone(pi, s, rho, kappa, taus, A, B, nmax=12):
    """Monotone case: G_k(pi_n) is nonincreasing in n for every key (so a query that is not worth
    sending now is not worth sending after another 'no change' reply)."""
    post = lambda n: pi * s**n / (pi * s**n + 1 - pi)
    L = lambda k, p: min(p * A[k][r] + (1 - p) * B[k][r] for r in (0, 1))
    Ls = lambda k, p: min(p * s * A[k][r] + (1 - p) * B[k][r] for r in (0, 1))
    G = lambda k, p: L(k, p) - Ls(k, p)
    return all(G(k, post(n + 1)) <= G(k, post(n)) + 1e-12 for k in range(len(taus)) for n in range(nmax))



def pibar_condition(pi, s, A, B):
    """Sufficient condition for the monotone case, per key with A_K > A_H: pi <= pibar_k or
    A_H - B_H - s*A_K >= 0. Returns None if some key has A_K <= A_H."""
    out = []
    for (AK, AH), (_, BH) in zip(A, B):
        if AK <= AH:
            return None
        pibar = BH / (AK - AH + BH)
        out.append(pi <= pibar or AH - BH - s * AK >= 0)
    return all(out)


def instance(rng, kmax, tmax, wide):
    K = rng.randint(1, kmax)
    taus = tuple(sorted(rng.randint(1, tmax) for _ in range(K)))
    if wide:
        A = tuple((rng.uniform(0, 20), rng.uniform(0, 5)) for _ in range(K))
        B = tuple((0.0, rng.uniform(0, 5)) for _ in range(K))
        pi, s = rng.random(), rng.choice([0.0, rng.uniform(0, 1)])
        rho, kappa = rng.uniform(0.05, 1), rng.uniform(0, 3)
    else:
        lam = rng.uniform(1, 10)
        A = tuple((lam * rng.uniform(0.5, 1), rng.uniform(0, 1)) for _ in range(K))
        B = tuple((0.0, rng.uniform(0.2, 1.5)) for _ in range(K))
        pi, s = rng.random(), rng.uniform(0, .5)
        rho, kappa = rng.uniform(.1, .9), rng.uniform(0, 2)
    return pi, s, rho, kappa, taus, A, B


def main():
    rng = random.Random(1)
    worst = 0.0
    for _ in range(300):
        pi, s, rho, kappa, taus, A, B = instance(rng, 3, 5, False)
        dp1 = solve(pi, s, rho, kappa, taus, A, B, max_queries=1)
        cf = closed_form_single(pi, s, rho, kappa, taus, A, B)[0]
        worst = max(worst, abs(dp1 - cf))
    print(f"1. one query: max |DP - closed form| = {worst:.2e} over 300 instances")

    rng = random.Random(7)
    tab = {}
    worst_gap = 0.0
    for _ in range(1500):
        args = instance(rng, 4, 8, True)
        opt, my = solve(*args), myopic(*args)
        ok = my - opt <= 1e-9 * max(1.0, opt)
        worst_gap = max(worst_gap, (my - opt) / max(opt, 1e-9))
        key = (monotone(*args), ok)
        tab[key] = tab.get(key, 0) + 1
    print("2. repeated queries, (monotone case, one-step rule optimal): counts", dict(sorted(tab.items())),
          f"worst relative gap {worst_gap:.4f}")

    rng = random.Random(11)
    n = viol = 0
    for _ in range(20000):
        pi, s, rho, kappa, taus, A, B = instance(rng, 4, 8, True)
        c = pibar_condition(pi, s, A, B)
        if c is None:
            continue
        n += 1
        viol += c and not monotone(pi, s, rho, kappa, taus, A, B)
    print(f"3. sufficient condition true but case not monotone: {viol} of {n}")


if __name__ == "__main__":
    main()
