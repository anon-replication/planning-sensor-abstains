"""E2 protocol v2: reply types, per-type decisions, weekly outcomes, the vague-truth variant,
the one-step rule (e2_decisions) and the multi-epoch replay (e2_epochs). Mock replies only."""

import pytest

from dsoi.experiments.e1v2_run import load_replies
from dsoi.experiments.e2_notices import (
    VAGUE_CHANGE_PROB,
    generate,
    is_change,
    seed_from_token,
    stratum,
    vague_variant,
)
from dsoi.experiments.e2_run import E2MockBackend, run

SEED = seed_from_token("e2-test-token-v2")


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    from dsoi.experiments.e2_score import score
    tmp = tmp_path_factory.mktemp("e2v2")
    cases = generate(3, 3, SEED, {"no_change": 4, "cancel": 2})
    rows = {}
    for c in "AB":
        run(cases, E2MockBackend(contract=c), ["m"], 1, tmp / f"{c}.jsonl", "test")
        rows[c] = score(cases, load_replies(tmp / f"{c}.jsonl"), c)["m"]
    return cases, rows


def test_vague_variant_is_seeded_and_touches_only_vague_notices():
    cases = generate(5, 7, SEED)
    a = [vague_variant(c, 7) for c in cases]
    assert a == [vague_variant(c, 7) for c in cases]          # fixed by the seed
    for before, after in zip(cases, a, strict=True):
        if stratum(before) != "vague":
            assert after == before
        elif is_change(after):
            assert after.truth["plant:X"] and "sensitivity truth" in after.statement
            assert after.messages == before.messages
    vague = [c for c in a if stratum(c) == "vague"]
    share = sum(is_change(c) for c in vague) / len(vague)
    assert abs(share - VAGUE_CHANGE_PROB) < 0.3
    assert not any(is_change(c) for c in cases if stratum(c) == "vague")   # primary truth


def test_rows_carry_reply_type_menu_and_weekly_outcomes(scored):
    from dsoi.experiments.e2_score import MENUS, RESPONSES
    _, rows = scored
    for c in "AB":
        for r in rows[c]:
            assert r["reply_type"] in MENUS
            if r["reply_type"] == "none":
                assert set(r["decisions"]) == set(RESPONSES)
            else:
                assert set(r["decisions"]) == {"accept", "hedge", "confirm_0.5", "confirm_0.9"}
            assert r["no_reading"] == (r["reply_type"] == "none")
            wk = r["weekly"]
            for part in ("default", "standing", "hedge", "hedge_floor", "exact"):
                assert len(wk[part]["week_violation"]) == len(wk[part]["week_delivered"]) == 10
            assert len(wk["differs"]) == len(wk["in_scope"]) == 10
            # a violated week makes the plan violate
            if any(wk["default"]["week_violation"]):
                assert wk["default"]["violation"] == 1.0
            # the exact re-read never violates; the floor hedge (minimum 500, below every true
            # capacity the generator makes) violates only where the domain hedge does too,
            # i.e. in weeks the scope read from the text missed
            assert not any(wk["exact"]["week_violation"])
            if r["reply_type"] == "none":
                for f, d in zip(wk["hedge_floor"]["week_violation"],
                                wk["hedge"]["week_violation"], strict=True):
                    assert f <= d
            if r["reply_type"] != "none":     # a reading's confirm falls back to the reading
                t, a = r["weekly"]["exact"], r["decisions"]["accept"]
                assert r["decisions"]["confirm_0.9"]["violation"] == pytest.approx(
                    0.9 * t["violation"] + 0.1 * a["violation"])
    assert {r["reply_type"] for r in rows["B"]} >= {"reading", "no_change", "none"}
    assert "no_change" not in {r["reply_type"] for r in rows["A"]}


def test_one_step_rule_reports_every_setting(scored):
    from dsoi.experiments.e2_decisions import MENU, TYPES, evaluate, settings
    _, rows = scored
    res = evaluate(rows["B"], rows["B"], draws=100)
    assert len(res["settings"]) == len(settings()) * 3
    for v in res["settings"].values():
        assert set(v["rule"]["choice"]) == set(TYPES)
        assert all(v["rule"]["choice"][t] in MENU[t] for t in TYPES)
        assert v["best_in_hindsight"]["mean_loss"] <= min(v["mean_loss"].values()) + 1e-9
        for d in v["rule_minus"].values():
            assert d["ci"][0] - 1e-9 <= d["diff"] <= d["ci"][1] + 1e-9
        assert sum(v["reply_type_share"].values()) == pytest.approx(1.0, abs=1e-3)


def test_epoch_plan_is_hedge_now_or_wait_under_linear_cost():
    from dsoi.experiments.e2_epochs import h_fn, plan
    est = {"pi": 0.4, "A": {"K": 0.6, "H": 0.1, "E": 0.0}, "B": {"K": 0.0, "H": 0.1, "E": 0.0}}
    for c in (0.0, 0.002, 0.02):
        pl = plan(est, 8, 0.3, 0.2, h_fn(c, "linear"))
        assert min(pl["F"]) == pytest.approx(min(pl["F"][0], pl["F"][-1]))   # Proposition 4
    # waiting is free and a reply is likely: wait to the lock time
    assert plan(est, 8, 0.5, 0.0, h_fn(0.0, "linear"))["F"][-1] < plan(
        est, 8, 0.5, 0.0, h_fn(0.0, "linear"))["F"][0]


def test_epoch_replay_bounds_and_baselines(scored):
    from dsoi.experiments.e2_epochs import Keys, estimate, losses
    _, rows = scored
    cal, test = Keys(rows["B"], "calibration"), Keys(rows["B"], "test")
    setting = {"rho": 0.5, "s": 0.2, "c": 0.002, "shape": "linear", "kappa": 0.05, "lam": 5.0}
    ls = losses(test, estimate(cal, 5.0, 0.5), setting)
    assert (ls["keep"] == test.key_loss("default", 5.0).sum(axis=1)).all()
    for pol in ("rule", "dp", "keep", "hedge_now", "always_hold", "confirm_wait"):
        assert (ls["oracle"] <= ls[pol] + 1e-9).all()
    assert set(ls["query"]) <= {0.0, 1.0}


def test_epoch_evaluate_runs_on_one_setting(scored):
    from dsoi.experiments.e2_epochs import PRIMARY_SETTING, evaluate
    _, rows = scored
    res = evaluate(rows["B"], grid={k: (v,) for k, v in PRIMARY_SETTING.items()}, draws=100)
    assert len(res["settings"]) == 3
    for v in res["settings"].values():
        assert 0.0 <= v["rule_keys_hedged_now"] <= 1.0
        assert v["mean_loss"]["oracle"] <= v["mean_loss"]["rule"] + 1e-9
