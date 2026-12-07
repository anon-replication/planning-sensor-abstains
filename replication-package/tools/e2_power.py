"""E2 design: simulated power of H1 at candidate sample sizes. No model is called.

    cd replication-package && uv run python tools/e2_power.py            # about 25 minutes

H1 (data/e2/PROTOCOL_DRAFT.md, section 8): for a model, Λ̂_B > Λ̂_A, where Λ̂ = a_c / a_q is the
ratio of abstention rates on change and no_change test notices, each rate with 0.5 added to
its cells (Haldane), and the claim is supported if the 95% bootstrap interval (resampling
notices) of log Λ̂_B − log Λ̂_A lies above 0.

Simulated data, one model at a time:
- notices: 13 change categories and 4 no_change categories, n test notices per category
  (no_change categories get m times n), each read `REPEATS` times under each contract;
- each notice has its own abstention propensity, drawn from a Beta distribution with the
  stratum's mean and concentration kappa (small kappa: notices differ a lot, so repeats of
  one notice agree); `paired`: the same quantile under A and B (a notice hard under A is hard
  under B), or, as a conservative check, independent quantiles;
- abstentions are binomial in the repeats.

Grid: change rate under A, a_c ∈ {0.70, 0.95}; no_change rate under A, a_q ∈ {0.60, 0.90} (the
e1v2 pilot gave 0.69 to 0.98 and, on its no-change notices, 0.56 to 0.94); the drop in a_q
under B, Δq ∈ {0, 0.2, 0.4, 0.6}; the drop in a_c under B, δc ∈ {0, 0.1} (B may turn some
abstentions on change notices into wrong no_change readings, which lowers Λ_B); kappa ∈ {4, 20};
paired ∈ {yes, no}; n ∈ {7, 10, 14}; m ∈ {1, 2}. Δq = 0, δc = 0 is the null: its rejection
rate checks the test.

Writes results/e2_design/power.json and prints the main table.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
N_CHANGE_CATS, N_QUIET_CATS, REPEATS = 13, 4, 2


def propensity(mean: float, kappa: float, u: np.ndarray) -> np.ndarray:
    mean = float(np.clip(mean, 0.02, 0.98))
    return beta.ppf(u, mean * kappa, (1 - mean) * kappa)


def log_lambda(kc, nc, kq, nq):
    return np.log((kc + 0.5) / (nc + 1)) - np.log((kq + 0.5) / (nq + 1))


def one_study(rng, n_c, n_q, acA, acB, aqA, aqB, kappa, boot, paired=True):
    """True if the bootstrap interval of log Λ̂_B − log Λ̂_A lies above 0."""
    u_c, u_q = rng.random(n_c), rng.random(n_q)
    v_c, v_q = (u_c, u_q) if paired else (rng.random(n_c), rng.random(n_q))
    k = {key: rng.binomial(REPEATS, propensity(mean, kappa, u))
         for key, mean, u in (("cA", acA, u_c), ("cB", acB, v_c),
                              ("qA", aqA, u_q), ("qB", aqB, v_q))}
    wc = rng.multinomial(n_c, np.full(n_c, 1 / n_c), size=boot)
    wq = rng.multinomial(n_q, np.full(n_q, 1 / n_q), size=boot)
    nc, nq = n_c * REPEATS, n_q * REPEATS
    d = (log_lambda(wc @ k["cB"], nc, wq @ k["qB"], nq)
         - log_lambda(wc @ k["cA"], nc, wq @ k["qA"], nq))
    return np.percentile(d, 2.5) > 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=250)
    ap.add_argument("--boot", type=int, default=800)
    ap.add_argument("--seed", type=int, default=20261122)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    grid = itertools.product((7, 10, 14), (1, 2), (0.70, 0.95), (0.60, 0.90),
                             (0.0, 0.2, 0.4, 0.6), (0.0, 0.1), (4.0, 20.0), (True, False))
    rows = []
    for n, m, acA, aqA, dq, dc, kappa, paired in grid:
        n_c, n_q = N_CHANGE_CATS * n, N_QUIET_CATS * n * m
        aqB, acB = max(aqA - dq, 0.02), acA - dc
        hits = sum(one_study(rng, n_c, n_q, acA, acB, aqA, aqB, kappa, args.boot, paired)
                   for _ in range(args.sims))
        p = hits / args.sims
        rows.append({"n_test_per_category": n, "no_change_multiplier": m,
                     "test_change_notices": n_c, "test_no_change_notices": n_q,
                     "a_c_A": acA, "a_c_B": round(acB, 2), "a_q_A": aqA, "a_q_B": round(aqB, 2),
                     "delta_q": dq, "delta_c": dc, "kappa": kappa, "paired": paired,
                     "power": p, "mc_se": round((p * (1 - p) / args.sims) ** 0.5, 3)})
    out = ROOT / "results" / "e2_design" / "power.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tool": "tools/e2_power.py", "sims": args.sims,
                               "boot": args.boot, "seed": args.seed, "repeats": REPEATS,
                               "model_calls": 0, "rows": rows}, indent=1) + "\n")

    def get(**kw):
        return next(r for r in rows if all(r[k] == v for k, v in kw.items()))
    print("power of H1 (share of studies whose 95% interval lies above 0), one model")
    for kappa, paired in itertools.product((4.0, 20.0), (True, False)):
        print(f"\nkappa {kappa:g}, {'paired' if paired else 'independent'}  "
              f"(a_c,A 0.95, a_q,A 0.90)")
        print("  n  m  no-chg | null | dq .2 | dq .4 | dq .6 | dq .4, dc .1")
        for n, m in itertools.product((7, 10, 14), (1, 2)):
            base = dict(n_test_per_category=n, no_change_multiplier=m, a_c_A=0.95,
                        a_q_A=0.90, kappa=kappa, paired=paired)
            cells = [get(**base, delta_q=0.0, delta_c=0.0)] + \
                    [get(**base, delta_q=dq, delta_c=0.0) for dq in (0.2, 0.4, 0.6)] + \
                    [get(**base, delta_q=0.4, delta_c=0.1)]
            print(f"  {n:2d} {m}  {N_QUIET_CATS * n * m:5d}  | "
                  + " | ".join(f"{c['power']:5.2f}" for c in cells))
    print(f"\n{len(rows)} cells, {args.sims} studies each, {args.boot} bootstrap resamples; "
          f"written to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
