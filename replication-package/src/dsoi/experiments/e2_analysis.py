"""E2 (ICAPS-27 study) analysis: the measures and hypotheses of data/e2/PROTOCOL_DRAFT.md,
sections 7 and 8, on rows from `e2_score.score`. DRAFT, written and tested on mock replies
before the freeze.

Unit of analysis: the notice. Every interval is a 95% percentile bootstrap that resamples
notices within each primary stratum (cut, increase, no_change, vague) of the test part,
`draws` times, with a fixed seed; the A-versus-B contrast uses the same resampled notices
for both contracts (the design is paired). Rates use case-repeat counts. Λ̂ = a_c / a_q adds
0.5 to each count (Haldane) so it stays finite at a_q = 0.

Measures per model and contract (test part):
- rates: per stratum, the share of case-repeats with no reading, with a no_change reading, and
  with a reading (a delta for every message, or a no_change reading under B);
- Λ̂ with a_q over no_change notices (H1), over no_change notices other than out_of_scope
  (protocol decision 7: B's no_change rule and the abstain rule both apply to out_of_scope),
  over vague notices, and a_q per no_change category;
- per response and setting (λ, query costs): violation rate on change notices, mean delivered
  share, mean loss L = λ · violation + (1 − delivered share) + c_r over all test case-repeats,
  where c_r is the cost of the query a response sends (confirm_*: c_confirm, recheck_*:
  c_recheck; Proposition 2's c), paid only by case-repeats with no reading (a response applies
  only to those; the others are decided on their reading). Without a query cost a query weakly
  dominates keeping the old state, so the settings include costly queries.
Hypotheses:
- H1: log Λ̂_B − log Λ̂_A with its paired interval; supported if the interval lies above 0;
  reported beside it, the same contrast without out_of_scope notices;
- H2 (descriptive): under B, the share of change-notice case-repeats with a no_change reading
  (a silent miss), and the violation rate that follows them;
- H3: on the calibration part, π̂ = share of change notices among case-repeats with no reading,
  and each response's mean loss on change (A_r) and quiet (B_r) case-repeats with no reading;
  the rule picks argmin π̂ A_r + (1 − π̂) B_r among RESPONSES. Supported if its test loss minus
  keep's has an interval below 0. Also: the best fixed response on test, chosen in hindsight.
  The rule is fixed from calibration point estimates; intervals cover test sampling only;
- secondary: at deployment shares of change notices p, π = Λ p / (Λ p + 1 − p) (Lemma 1, with Λ̂
  over all quiet notices from calibration), the rule's choice, and test losses reweighted so
  change notices make up p;
- descriptive: case-repeats where hold_standing and keep differ, by category.

The cancel stratum (a cut, then its cancellation) is kept out of every measure above and
reported on its own (`cancel_measures`): the reply kind per message, the share of case-repeats
with no reading, and under keep the violation rate and delivered share; under B, the share of
case-repeats whose cancelling message got a no_change reply (the cut then stays in force).
"""

from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np

from dsoi.experiments.e2_notices import PRIMARY, STRATA
from dsoi.experiments.e2_score import RESPONSES

QUIET = ("no_change", "vague")
COSTS = {"free": {"confirm": 0.0, "recheck": 0.0},
         "costly": {"confirm": 0.05, "recheck": 0.02}}   # [authors: protocol decision 3]


def setting_name(lam: float, cost: str) -> str:
    return f"lambda={lam:g},cost={cost}"


def loss(o: dict, lam: float, resp: str = "keep", costs: dict | None = None,
         no_reading: bool = False) -> float:
    c = 0.0
    if no_reading and costs:
        c = costs.get(resp.split("_")[0], 0.0)
    return lam * o["violation"] + (1.0 - o["delivered_share"]) + c


def _cases(rows: list[dict], split: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["split"] == split:
            out[r["case_id"]].append(r)
    return dict(out)


class Sample:
    """Per-notice sums for one model and contract on one split, as arrays aligned to `ids`."""

    def __init__(self, rows: list[dict], split: str, ids: list[str], settings):
        by_case = _cases(rows, split)
        self.ids = ids
        g = [by_case.get(i, []) for i in ids]
        self.stratum = np.array([rs[0]["stratum"] if rs else "" for rs in g])
        self.category = np.array([rs[0]["category"] if rs else "" for rs in g])
        self.n = np.array([len(rs) for rs in g], float)
        self.no_reading = np.array([sum(r["no_reading"] for r in rs) for rs in g], float)
        self.no_change = np.array([sum(r["no_change_reading"] for r in rs) for rs in g], float)
        self.silent_viol = np.array([sum(r["responses"]["keep"]["violation"]
                                         for r in rs if r["no_change_reading"]
                                         and not r["no_reading"]) for rs in g], float)
        self.loss = {(resp, s): np.array([sum(loss(r["responses"][resp], s[0], resp, COSTS[s[1]],
                                                   r["no_reading"]) for r in rs)
                                          for rs in g], float)
                     for resp in RESPONSES for s in settings}
        self.viol = {resp: np.array([sum(r["responses"][resp]["violation"] for r in rs)
                                     for rs in g], float) for resp in RESPONSES}
        self.share = {resp: np.array([sum(r["responses"][resp]["delivered_share"] for r in rs)
                                      for rs in g], float) for resp in RESPONSES}
        self.oracle = {
            "violation": np.array([sum(r["reference"]["hedge_oracle"]["violation"] for r in rs)
                                   for rs in g], float),
            "delivered_share": np.array([sum(r["reference"]["hedge_oracle"]["delivered_share"]
                                             for r in rs) for rs in g], float)}
        # among case-repeats with no reading (for the rule on calibration)
        self.nr_loss = {(resp, s): np.array([sum(loss(r["responses"][resp], s[0], resp,
                                                      COSTS[s[1]], True)
                                                 for r in rs if r["no_reading"]) for rs in g],
                                            float)
                        for resp in RESPONSES for s in settings}

    def mask(self, *strata) -> np.ndarray:
        return np.isin(self.stratum, strata)


def _weights(stratum: np.ndarray, draws: int, rng) -> np.ndarray:
    """Bootstrap weights (draws x notices): notices resampled within each stratum."""
    w = np.zeros((draws, len(stratum)))
    for s in STRATA:                    # rows passed here are already the primary strata
        idx = np.flatnonzero(stratum == s)
        if len(idx):
            w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=draws)
    return w


def _rate(k, n, w=None, mask=None):
    m = np.ones_like(k, bool) if mask is None else mask
    if w is None:
        return float(k[m].sum() / n[m].sum()) if n[m].sum() else None
    return (w[:, m] @ k[m]) / (w[:, m] @ n[m])


def _ci(x) -> list[float]:
    return [round(float(np.quantile(x, 0.025)), 4), round(float(np.quantile(x, 0.975)), 4)]


def _log_lambda(s: Sample, quiet: tuple, w=None, exclude: tuple = ()):
    c, q = s.mask("cut", "increase"), s.mask(*quiet) & ~np.isin(s.category, exclude)
    if w is None:
        kc, nc, kq, nq = s.no_reading[c].sum(), s.n[c].sum(), s.no_reading[q].sum(), s.n[q].sum()
    else:
        kc, nc = w[:, c] @ s.no_reading[c], w[:, c] @ s.n[c]
        kq, nq = w[:, q] @ s.no_reading[q], w[:, q] @ s.n[q]
    return np.log((kc + 0.5) / (nc + 1)) - np.log((kq + 0.5) / (nq + 1))


def rule(cal: Sample, lam, pi: float | None = None) -> dict:
    """The threshold rule from calibration: π̂, A_r, B_r and the chosen response."""
    ch, qu = cal.mask("cut", "increase"), cal.mask(*QUIET)
    n_ch, n_qu = cal.no_reading[ch].sum(), cal.no_reading[qu].sum()
    if n_ch + n_qu == 0:
        return {"pi": None, "choice": "keep", "note": "no case-repeat without a reading"}
    pi_hat = n_ch / (n_ch + n_qu) if pi is None else pi
    A = {r: cal.nr_loss[(r, lam)][ch].sum() / n_ch if n_ch else 0.0 for r in RESPONSES}
    B = {r: cal.nr_loss[(r, lam)][qu].sum() / n_qu if n_qu else 0.0 for r in RESPONSES}
    expected = {r: pi_hat * A[r] + (1 - pi_hat) * B[r] for r in RESPONSES}
    return {"pi": round(float(pi_hat), 4), "choice": min(RESPONSES, key=lambda r: expected[r]),
            "A": {r: round(float(v), 4) for r, v in A.items()},
            "B": {r: round(float(v), 4) for r, v in B.items()},
            "expected": {r: round(float(v), 4) for r, v in expected.items()}}


def _mean_loss(s: Sample, resp, lam, w=None, weight=None):
    k, n = s.loss[(resp, lam)], s.n
    if weight is not None:
        k, n = k * weight, n * weight
    return float(k.sum() / n.sum()) if w is None else (w @ k) / (w @ n)


def contract_measures(test: Sample, cal: Sample, settings, ps, w) -> dict:
    out: dict = {"rates": {}, "lambda": {}, "responses": {}, "rule": {}, "deployment": {}}
    for s in PRIMARY:
        m = test.mask(s)
        out["rates"][s] = {
            "case_repeats": int(test.n[m].sum()),
            "no_reading": round(_rate(test.no_reading, test.n, mask=m), 4),
            "no_reading_ci": _ci(_rate(test.no_reading, test.n, w, m)),
            "no_change_reading": round(_rate(test.no_change, test.n, mask=m), 4),
            "reading": round(1 - _rate(test.no_reading, test.n, mask=m), 4)}
    for name, quiet, excl in (("no_change", ("no_change",), ()),
                              ("no_change_without_out_of_scope", ("no_change",),
                               ("out_of_scope",)),
                              ("vague", ("vague",), ()), ("all_quiet", QUIET, ())):
        out["lambda"][name] = {"log": round(float(_log_lambda(test, quiet, exclude=excl)), 4),
                               "log_ci": _ci(_log_lambda(test, quiet, w, excl))}
    out["a_q_by_category"] = {
        c: round(_rate(test.no_reading, test.n, mask=test.category == c), 4)
        for c in STRATA["no_change"]}
    ch = test.mask("cut", "increase")
    out["silent_miss"] = {
        "no_change_on_change": round(_rate(test.no_change, test.n, mask=ch), 4),
        "ci": _ci(_rate(test.no_change, test.n, w, ch)),
        "violations_after": int(test.silent_viol[ch].sum()),
        "of": int(test.no_change[ch].sum())}
    for resp in RESPONSES:
        out["responses"][resp] = {
            "violation_change": round(_rate(test.viol[resp], test.n, mask=ch), 4),
            "delivered_change": round(_rate(test.share[resp], test.n, mask=ch), 4),
            "delivered_quiet": round(_rate(test.share[resp], test.n, mask=test.mask(*QUIET)), 4),
            "loss": {setting_name(*st): round(_mean_loss(test, resp, st), 4) for st in settings}}
    out["reference_hedge_oracle"] = {
        "violation_change": round(_rate(test.oracle["violation"], test.n, mask=ch), 4),
        "delivered_change": round(_rate(test.oracle["delivered_share"], test.n, mask=ch), 4)}
    for lam in settings:
        r = rule(cal, lam)
        chosen = r["choice"]
        diff = _mean_loss(test, chosen, lam, w) - _mean_loss(test, "keep", lam, w)
        best = min(RESPONSES, key=lambda x: _mean_loss(test, x, lam))
        out["rule"][setting_name(*lam)] = {
            **r, "test_loss": round(_mean_loss(test, chosen, lam), 4),
            "keep_loss": round(_mean_loss(test, "keep", lam), 4),
            "minus_keep": round(_mean_loss(test, chosen, lam) - _mean_loss(test, "keep", lam), 4),
            "minus_keep_ci": _ci(diff),
            "supported": bool(np.quantile(diff, 0.975) < 0),
            "best_fixed_in_hindsight": best,
            "best_fixed_loss": round(_mean_loss(test, best, lam), 4)}
    lam_cal = float(np.exp(_log_lambda(cal, QUIET)))
    share_change = test.n[ch].sum() / test.n.sum()
    for p in ps:
        weight = np.where(ch, p / share_change, (1 - p) / (1 - share_change))
        pi = lam_cal * p / (lam_cal * p + 1 - p)
        out["deployment"][str(p)] = {"pi": round(pi, 4), "Lambda_calibration": round(lam_cal, 4)}
        for lam in settings:
            chosen = rule(cal, lam, pi)["choice"]
            d = (_mean_loss(test, chosen, lam, w, weight)
                 - _mean_loss(test, "keep", lam, w, weight))
            out["deployment"][str(p)][setting_name(*lam)] = {
                "choice": chosen,
                "test_loss": round(_mean_loss(test, chosen, lam, weight=weight), 4),
                "keep_loss": round(_mean_loss(test, "keep", lam, weight=weight), 4),
                "minus_keep_ci": _ci(d)}
    return out


def cancel_measures(rows: list[dict]) -> dict:
    """The cancel stratum on the test part: descriptive counts, no interval."""
    rows = [r for r in rows if r["split"] == "test" and r["stratum"] == "cancel"]
    if not rows:
        return {"case_repeats": 0}
    n = len(rows)
    kinds = [defaultdict(int), defaultdict(int)]
    for r in rows:
        for i, k in enumerate(r["kinds"][:2]):
            kinds[i][k] += 1
    missed = [r for r in rows if len(r["kinds"]) > 1 and r["kinds"][1] == "no_change"]
    keep = [r["responses"]["keep"] for r in rows]
    return {"case_repeats": n,
            "kinds_cut_message": dict(kinds[0]), "kinds_cancel_message": dict(kinds[1]),
            "no_reading": round(sum(r["no_reading"] for r in rows) / n, 4),
            "keep_violation": round(sum(o["violation"] for o in keep) / n, 4),
            "keep_delivered": round(sum(o["delivered_share"] for o in keep) / n, 4),
            "no_change_on_cancel": round(len(missed) / n, 4),
            "delivered_after_no_change_on_cancel": (
                round(sum(r["responses"]["keep"]["delivered_share"] for r in missed)
                      / len(missed), 4) if missed else None)}


def analyse(rows_by_contract: dict[str, dict[str, list[dict]]], draws: int = 2000,
            seed: int = 20261122, lams=(1.0, 5.0), ps=(0.1, 0.3),
            costs=("free", "costly")) -> dict:
    """rows_by_contract: {"A": {model: rows}, "B": {model: rows}} from e2_score.score."""
    rng = np.random.default_rng(seed)
    settings = list(itertools.product(lams, costs))
    models = sorted(set().union(*(set(v) for v in rows_by_contract.values())))
    out: dict = {"draws": draws, "seed": seed, "lambdas": list(lams), "deployment_p": list(ps),
                 "query_costs": {c: COSTS[c] for c in costs}, "models": {}}
    full = rows_by_contract
    rows_by_contract = {c: {m: [r for r in rs if r["stratum"] in PRIMARY] for m, rs in v.items()}
                        for c, v in full.items()}
    for model in models:
        ids_test = sorted({r["case_id"] for c in rows_by_contract.values()
                           for r in c.get(model, []) if r["split"] == "test"})
        ids_cal = sorted({r["case_id"] for c in rows_by_contract.values()
                          for r in c.get(model, []) if r["split"] == "calibration"})
        samples = {c: (Sample(rows_by_contract[c][model], "test", ids_test, settings),
                       Sample(rows_by_contract[c][model], "calibration", ids_cal, settings))
                   for c in rows_by_contract if model in rows_by_contract[c]}
        strata = next(iter(samples.values()))[0].stratum
        w = _weights(strata, draws, rng)
        res = {"contracts": {c: contract_measures(t, cal, settings, ps, w)
                             for c, (t, cal) in samples.items()}}
        if {"A", "B"} <= set(samples):
            ta, tb = samples["A"][0], samples["B"][0]
            d = _log_lambda(tb, ("no_change",), w) - _log_lambda(ta, ("no_change",), w)
            point = float(_log_lambda(tb, ("no_change",)) - _log_lambda(ta, ("no_change",)))
            res["H1"] = {"log_lambda_B_minus_A": round(point, 4), "ci": _ci(d),
                         "supported": bool(np.quantile(d, 0.025) > 0)}
            ex = ("out_of_scope",)
            d2 = (_log_lambda(tb, ("no_change",), w, ex)
                  - _log_lambda(ta, ("no_change",), w, ex))
            p2 = float(_log_lambda(tb, ("no_change",), exclude=ex)
                       - _log_lambda(ta, ("no_change",), exclude=ex))
            res["H1_without_out_of_scope"] = {"log_lambda_B_minus_A": round(p2, 4),
                                              "ci": _ci(d2),
                                              "interval_above_0": bool(np.quantile(d2, 0.025)
                                                                       > 0)}
        res["hold_vs_keep"] = {
            c: sorted({(r["category"]) for r in rows_by_contract[c][model]
                       if r["split"] == "test" and r["no_reading"]
                       and r["responses"]["hold_standing"] != r["responses"]["keep"]})
            for c in samples}
        res["cancel"] = {c: cancel_measures(full[c].get(model, [])) for c in samples}
        res["checks"] = {c: {"snapshot_mismatches": sum(not r["snapshot_ok"]
                                                        for r in full[c][model]),
                             "errors": sum(r["error"] for r in full[c][model]),
                             "counterfactual_hedge": sum(bool(r.get("counterfactual_hedge"))
                                                         for r in full[c][model])}
                         for c in samples}
        out["models"][model] = res
    return out
