"""Independent state-level exact solver (Claude draft, 7 Dec 2026; standard library).

    python3 -I theory/check_state_level.py
 It never uses an R_t
formula: it enumerates the reply's arrival, freshness, the joint change pattern over keys and each changed
key's actual state, and chooses every post-reply action from the information actually revealed.

Model (paper, several epochs): keys k = 1..n with lock tau_k. Joint law over change patterns z in {0,1}^n.
Given z_k = 1, key k's state is one of m_k states with probabilities w_kj; keep loses L_kj in it, the hedge
loses H_kj, exact release loses 0 (all plus h(t) if a release is made at t; keep costs nothing). Given z_k = 0,
keep loses 0 and the hedge loses B_k. One confirmation, fee kappa, sent at q (or never); absolute arrival law
arr_q; fresh with prob 1 - s (reveals every key's state), stale otherwise (shows every key as stored). Before a
reply nothing is learned (arrival independent of the state), so an open-loop plan (q, hedge times T_k) is exact;
a key hedged before the reply ignores the reply (paper's convention). After a reply at a, each unhedged key acts
at once or keeps (h nondecreasing, nothing more to learn):
  per-key information: key k sees its own value only; whole: every key's value.
Exact joint optimum = min over q and over the JOINT vector of hedge times (no separability assumed).

Rule (paper's Corollary 1 with the corrected term): per key, F_k(0) vs F_k(tau_k) with
  R_k(t) = pi_k (1-s) E[min{h(t), L_K} | change] + min{ s pi_k A_K + (Q - s pi_k) * 0,
                                                       s pi_k A_H + (Q - s pi_k) B_k + Q h(t) },
  Q = s pi_k + 1 - pi_k (per key) or s + (1-s) P0 (whole); send at 0 iff sum(V_k - W_k) > kappa.
Variants compared: 'paper' (pi(1-s)h(t)), 'min-of-means' (pi(1-s) min{h(t), A_K}), 'corrected' (E[min])."""
import itertools, math, random

def key_stats(key):
    tau, states, B = key   # states: list of (w, L, H)
    AK = sum(w * L for w, L, _ in states); AH = sum(w * H for w, _, H in states)
    return tau, AK, AH, B

def m_fresh(key, x, variant):
    _, states, _ = key; AK = sum(w * L for w, L, _ in states)
    if variant == "paper": return x
    if variant == "minmean": return min(x, AK)
    return sum(w * min(x, L) for w, L, _ in states)

def exact_joint(keys, law, arrivals, s, h, kappa, whole):
    """law: dict pattern(tuple 0/1) -> prob. arrivals: dict q -> {a: p}. Returns optimum and argmin q."""
    n = len(keys); pis = [sum(p for z, p in law.items() if z[k]) for k in range(n)]
    def post_reply_loss(k, a, fresh, z):
        """Loss of key k (unhedged) when the reply arrives at a; z = true pattern; returns expectation over k's state."""
        tau, states, B = keys[k]
        if a > tau: return None
        if fresh and (whole and any(z) or (not whole and z[k])):    # key k's true state is known
            if z[k]: return sum(w * min(L, h(a)) for w, L, _ in states)  # keep vs exact (exact loss 0 + h)
            return 0.0                                                 # known unchanged: keep
        # shown as stored for key k (own value) or for every key (whole): posterior of change
        if whole:
            num = s * pis[k]; den = s + (1 - s) * law.get(tuple([0] * n), 0.0)
        else:
            num = s * pis[k]; den = s * pis[k] + 1 - pis[k]
        post = num / den if den > 0 else 0.0
        AK = sum(w * L for w, L, _ in states); AH = sum(w * H for w, _, H in states)
        keep = post * AK; hedge = post * AH + (1 - post) * B + h(a)
        return min(keep, hedge)
    def loss_given(q, T):
        arr = arrivals[q] if q is not None else {}
        tot = kappa if q is not None else 0.0
        for z, pz in law.items():
            for k in range(n):
                tau, states, B = keys[k]
                AKs = [(w, L, H) for w, L, H in states]
                # hedge at T[k] unless a usable reply came first; T[k] == tau: keep/hedge at the lock
                exp = 0.0; left = 1.0
                for a in sorted(arr):
                    if a > T[k] or a > tau: continue
                    p = arr[a]; left -= p
                    for fresh, pf in ((True, 1 - s), (False, s)):
                        if pf == 0: continue
                        # the loss of key k given this outcome depends on the info and k's own state
                        if fresh and (whole and any(z) or (not whole and z[k])):
                            v = sum(w * min(L, h(a)) for w, L, _ in states) if z[k] else 0.0
                        else:
                            # decision from the posterior, realised on k's true state
                            if whole: post = s * pis[k] / (s + (1 - s) * law.get(tuple([0] * n), 0.0))
                            else: post = s * pis[k] / (s * pis[k] + 1 - pis[k])
                            AK = sum(w * L for w, L, _ in states); AH = sum(w * H for w, _, H in states)
                            act_keep = post * AK <= post * AH + (1 - post) * B + h(a)
                            if act_keep: v = AK if z[k] else 0.0
                            else: v = (AH if z[k] else B) + h(a)
                        exp += p * pf * v
                AK = sum(w * L for w, L, _ in states); AH = sum(w * H for w, _, H in states)
                if T[k] < tau: end = (AH if z[k] else B) + h(T[k])
                else:
                    pi = pis[k]
                    end = (AK if z[k] else 0.0) if pi * AK <= pi * AH + (1 - pi) * B + h(tau) else (AH if z[k] else B) + h(tau)
                tot += pz * (exp + left * end)
        return tot
    best, arg = float("inf"), None
    for q in [None] + sorted(arrivals):
        for T in itertools.product(*[range(0, k[0] + 1) for k in keys]):
            v = loss_given(q, T)
            if v < best - 1e-12: best, arg = v, q
    return best, arg

def rule(keys, law, arr0, s, h, kappa, whole, variant):
    n = len(keys); P0 = law.get(tuple([0] * n), 0.0); V = []; W = []
    for k, key in enumerate(keys):
        tau, AK, AH, B = key_stats(key); pi = sum(p for z, p in law.items() if z[k])
        LH = pi * AH + (1 - pi) * B; Q = s + (1 - s) * P0 if whole else s * pi + 1 - pi
        def R(t): return pi * (1 - s) * m_fresh(key, h(t), variant) + min(s * pi * AK, s * pi * AH + (Q - s * pi) * B + Q * h(t))
        def F(T):
            acc = sum(arr0.get(a, 0) * R(a) for a in range(1, T + 1)); left = 1 - sum(arr0.get(a, 0) for a in range(1, T + 1))
            return acc + left * (min(pi * AK, LH + h(tau)) if T == tau else LH + h(T))
        V.append((min(pi * AK, LH + h(0)), 0 if LH + h(0) < pi * AK else tau)); W.append((min(F(0), F(tau)), 0 if F(0) < F(tau) else tau))
    send = kappa + sum(w for w, _ in W) < sum(v for v, _ in V)
    return send, [t for _, t in (W if send else V)]

def evaluate(keys, law, arrivals, s, h, kappa, whole, send, T):
    """True expected loss of a plan (send at 0 or never, hedge times T) under the state-level model."""
    saved = dict(arrivals)
    return exact_joint_fixed(keys, law, arrivals, s, h, kappa, whole, 0 if send else None, T)

def exact_joint_fixed(keys, law, arrivals, s, h, kappa, whole, q, T):
    import types
    best = None
    # reuse exact_joint's inner function by restricting the search space
    sub = {q: arrivals[q]} if q is not None else {}
    n = len(keys)
    def only(q_, T_): return q_ == q and tuple(T_) == tuple(T)
    # small re-implementation: evaluate one (q, T)
    return _loss(keys, law, sub, s, h, kappa, whole, q, T)

def _loss(keys, law, arrivals, s, h, kappa, whole, q, T):
    n = len(keys); pis = [sum(p for z, p in law.items() if z[k]) for k in range(n)]
    P0 = law.get(tuple([0] * n), 0.0)
    arr = arrivals[q] if q is not None else {}
    tot = kappa if q is not None else 0.0
    for z, pz in law.items():
        for k in range(n):
            tau, states, B = keys[k]; AK = sum(w * L for w, L, _ in states); AH = sum(w * H for w, _, H in states)
            exp = 0.0; left = 1.0
            for a in sorted(arr):
                if a > T[k] or a > tau: continue
                p = arr[a]; left -= p
                for fresh, pf in ((True, 1 - s), (False, s)):
                    if fresh and (whole and any(z) or (not whole and z[k])):
                        v = sum(w * min(L, h(a)) for w, L, _ in states) if z[k] else 0.0
                    else:
                        post = s * pis[k] / (s + (1 - s) * P0) if whole else s * pis[k] / (s * pis[k] + 1 - pis[k])
                        if post * AK <= post * AH + (1 - post) * B + h(a): v = AK if z[k] else 0.0
                        else: v = (AH if z[k] else B) + h(a)
                    exp += p * pf * v
            if T[k] < tau: end = (AH if z[k] else B) + h(T[k])
            else:
                pi = pis[k]
                end = (AK if z[k] else 0.0) if pi * AK <= pi * AH + (1 - pi) * B + h(tau) else (AH if z[k] else B) + h(tau)
            tot += pz * (exp + left * end)
    return tot

def exact_opt(keys, law, arrivals, s, h, kappa, whole):
    best, arg = float("inf"), None
    for q in [None] + sorted(arrivals):
        for T in itertools.product(*[range(0, k[0] + 1) for k in keys]):
            v = _loss(keys, law, arrivals, s, h, kappa, whole, q, T)
            if v < best - 1e-12: best, arg = v, q
    return best, arg

def geom(rho, q, H): return {q + d: rho * (1 - rho) ** (d - 1) for d in range(1, H + 2)}
SHAPES = {"constant": lambda c: (lambda t: c), "linear": lambda c: (lambda t: c * t), "sqrt": lambda c: (lambda t: c * math.sqrt(t))}

def inst(rng, multistate):
    n = rng.choice((1, 2, 3))
    keys = []
    for _ in range(n):
        m = rng.choice((2, 3)) if multistate else 1
        ws = [rng.random() for _ in range(m)]; sw = sum(ws)
        states = [(w / sw, rng.uniform(0.02, 3), rng.uniform(0, 1.5)) for w in ws]
        keys.append((rng.randint(1, 4), states, rng.uniform(0, 1.5)))
    pats = list(itertools.product((0, 1), repeat=n)); ps = [rng.random() for _ in pats]; sp = sum(ps)
    law = {z: p / sp for z, p in zip(pats, ps)}
    return keys, law, rng.uniform(0.1, 0.9), rng.choice((0.0, rng.uniform(0, 0.6))), rng.uniform(0.02, 1.0), rng.uniform(0, 0.6)

def main(N=600):
    rng = random.Random(20261209)
    for multistate in (False, True):
        print(f"== {'several changed states per key (keep loss varies)' if multistate else 'one changed state per key'}")
        for shape, mk in SHAPES.items():
            for whole in (False, True):
                cnt = {"paper": [0, 0.0], "minmean": [0, 0.0], "corrected": [0, 0.0]}; arg_ok = 0
                for _ in range(N):
                    keys, law, rho, s, c, kappa = inst(rng, multistate); h = mk(c); H = max(k[0] for k in keys)
                    arrivals = {q: geom(rho, q, H) for q in range(0, H + 1)}
                    ex, arg = exact_opt(keys, law, arrivals, s, h, kappa, whole); arg_ok += arg in (None, 0)
                    for v in cnt:
                        send, T = rule(keys, law, arrivals[0], s, h, kappa, whole, v)
                        val = _loss(keys, law, arrivals, s, h, kappa, whole, 0 if send else None, T)
                        if val - ex > 1e-9: cnt[v][0] += 1; cnt[v][1] = max(cnt[v][1], (val - ex) / max(ex, 1e-12))
                print(f"  {shape:8s} {'whole' if whole else 'per-key'}: exact optimum sends at 0 or never in {arg_ok}/{N}; rule above exact: "
                      + "; ".join(f"{v} {a} (worst {b:.3f})" for v, (a, b) in cnt.items()), flush=True)
    # paper's worked examples, recomputed
    h = lambda t: 0.1 * t
    key2 = (1, [(1.0, 4.0, 0.5)], 1.0); key1 = (1, [(1.0, 4.0, 0.5)], 1.0)
    law = {(0, 0): .25, (0, 1): .25, (1, 0): .25, (1, 1): .25}; arr = {0: {1: 1.0}}
    for whole in (False, True):
        tot = _loss([key1, key2], law, arr, 0.5, h, 0.0, whole, 0, (1, 1)) / 2
        print(f"two-week example, week loss with the reply ({'whole' if whole else 'own value'}): {tot:.4f}")
    print(f"two-week example, week loss without confirmation: {_loss([key2], {(0,): .5, (1,): .5}, {}, 0.5, h, 0.0, False, None, (0,)):.4f}")
    hc = lambda t: 0.2 * t ** 3; key = (2, [(1.0, 4.0, 0.5)], 1.0); law1 = {(0,): .5, (1,): .5}; arr = {0: geom(0.5, 0, 4)}
    print("convex witness F(0), F(1), F(2):", [round(_loss([key], law1, arr, 0.0, hc, 0.0, False, 0, (T,)), 4) for T in (0, 1, 2)])

if __name__ == "__main__":
    main()
