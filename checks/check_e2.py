"""Recompute every E2 number in the ICAPS-27 study section from the frozen analysis files.

    python3 -I checks/check_e2.py      # from the repository root

Reads
  results/e2/analysis.json         (local readers and Laya; H1 and H2 of the frozen protocol)
  results/e2_claude/analysis.json  (amendment 1: Claude readers, extra analysis)
  results/e2_full_precision/analysis.json  (post hoc recount without rounding; used for every count of
                                   intervals above zero or ties, see its README)
  results/e2/replies-{A,B}.jsonl   (completeness counts)
and compares each value with EXPECTED, the values as printed in the section. Exits 1 on any
difference. No model calls.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "replication-package"

READERS = [("llama3.1:8b/B", "Llama 3.1 8B"), ("phi4/B", "Phi-4 14B"),
           ("qwen2.5:7b-instruct/B", "Qwen2.5 7B"), ("laya", "Laya")]
CLAUDE = [("claude-haiku-5-5/B", "Haiku 5.5"), ("claude-sonnet-5-5/B", "Sonnet 5.5"),
          ("claude-opus-5-5/B", "Opus 5.5")]

# As printed in the section (table rows: H1 of 24, rule, keep, always_hold, rule - keep [CI],
# settings below keep of 288, LR of an abstention, keys hedged now, keys waiting).
EXPECTED = {
    "Llama 3.1 8B": ("24", "0.160", "0.280", "0.155", "-0.120 [-0.163, -0.078]", "216", "0.94", "0.15", "0.68"),
    "Phi-4 14B": ("19", "0.056", "0.096", "0.077", "-0.040 [-0.078, -0.007]", "168", "0.04", "0.16", "0.29"),
    "Qwen2.5 7B": ("21", "0.198", "0.304", "0.210", "-0.105 [-0.159, -0.059]", "234", "0.15", "0.14", "0.42"),
    "Laya": ("24", "0.186", "0.537", "0.179", "-0.351 [-0.387, -0.314]", "210", "17.81", "0.00", "1.00"),
    "Haiku 5.5": ("12", "0.016", "0.016", "0.064", "0.000 [0.000, 0.000]", "0", "0.03", "0.00", "0.00"),
    "Sonnet 5.5": ("12", "0.011", "0.011", "0.061", "0.000 [0.000, 0.000]", "0", "0.01", "0.00", "0.00"),
    "Opus 5.5": ("12", "0.015", "0.012", "0.060", "0.003 [-0.001, 0.004]", "0", "0.04", "0.00", "0.09"),
}
# In the text.
EXPECTED_TEXT = {
    "h1_contract_A": {"Llama 3.1 8B": 23, "Phi-4 14B": 15, "Qwen2.5 7B": 21},
    "rule_minus_hold": {"Llama 3.1 8B": "0.005 [-0.002, 0.012]", "Phi-4 14B": "-0.021 [-0.028, -0.012]",
                        "Qwen2.5 7B": "-0.012 [-0.020, -0.001]", "Laya": "0.007 [0.003, 0.010]"},
    "both_regimes_of_288": {"Llama 3.1 8B": 279, "Phi-4 14B": 255, "Qwen2.5 7B": 274, "Laya": 51},
    "error_cycles_B": {"Llama 3.1 8B": 13, "Phi-4 14B": 4, "Qwen2.5 7B": 97},
    "replies": 3672, "max_tokens": 1, "laya": 275, "laya_repeat": 28, "laya_repeat_differ": 0,
    "claude_replies": 3672, "claude_rule_below_hold_primary": 3,
    "laya_quiet": 70, "sonnet_change": 182,
    # (H1 of 24, rule - keep at the primary setting, settings of 288 below keep)
    "vague": {"Llama 3.1 8B": (24, "-0.137", 221), "Phi-4 14B": (21, "-0.065", 190),
              "Qwen2.5 7B": (21, "-0.119", 246), "Laya": (24, "-0.382", 210)},
    # settings below keep, (zero-output hedge, floor hedge), of 144 each
    "floor_below_keep": {"Llama 3.1 8B": (109, 107), "Phi-4 14B": (90, 78),
                         "Qwen2.5 7B": (117, 117), "Laya": (105, 105)},
    "floor_max_shift": "0.002",
    # (convex settings, settings where the endpoint rule loses more than the best hedge time)
    "convex_above_dp": {"Llama 3.1 8B": (288, 40), "Phi-4 14B": (288, 15),
                        "Qwen2.5 7B": (288, 6), "Laya": (288, 22)},
    "convex_max_gap": 0.005,
    # One step, comparisons without a hypothesis (protocol section 7):
    # rule below accept_confirm (language models), below / equal to confirm_all,
    # equal to the best fixed policy in hindsight, and its largest gap above it.
    "below_accept_confirm": {"Llama 3.1 8B": 24, "Phi-4 14B": 23, "Qwen2.5 7B": 24},
    "below_confirm_all": {"Llama 3.1 8B": 12, "Phi-4 14B": 11, "Qwen2.5 7B": 10, "Laya": 1},
    "equal_confirm_all": {"Llama 3.1 8B": 10, "Phi-4 14B": 9, "Qwen2.5 7B": 11, "Laya": 17},
    "equal_best": {"Llama 3.1 8B": 22, "Phi-4 14B": 22, "Qwen2.5 7B": 18, "Laya": 24},
    "best_max_gap": "0.068",
    # Several epochs, the 288 linear-cost settings: rule below always_hold, and above it.
    "hold_grid": {"Llama 3.1 8B": (110, 111), "Phi-4 14B": (144, 9), "Qwen2.5 7B": (274, 0), "Laya": (58, 117)},
    # Several epochs, 288 linear-cost settings: rule below confirm_wait and hedge_now; rule above keep
    # (interval above 0) and the largest such difference; the same for the hosted models.
    "below_confirm_wait": {"Llama 3.1 8B": 272, "Phi-4 14B": 286, "Qwen2.5 7B": 288, "Laya": 283},
    "below_hedge_now": {"Llama 3.1 8B": 288, "Phi-4 14B": 288, "Qwen2.5 7B": 285, "Laya": 288},
    "above_keep": {"Llama 3.1 8B": 3, "Phi-4 14B": 12, "Qwen2.5 7B": 8, "Laya": 15},
    "above_keep_max": 0.010,
    "claude_above_keep": {"Haiku 5.5": 0, "Sonnet 5.5": 0, "Opus 5.5": 26},
    "claude_above_keep_max": 0.015,
    # Design: calibration and test notices per truth class (cancel scored apart).
    "split": {"calibration": (65, 30), "test": (91, 70)},
    # Laya's abstentions on test: change and quiet notices (the LR 17.81 rests on these).
    "laya_abstain": (11, 91, 0, 70),
    # Readings that missed the truth (test), and one-step settings where the rule did not accept readings.
    "readings_missing": {"Llama 3.1 8B": (94, 191), "Phi-4 14B": (43, 209), "Qwen2.5 7B": (103, 236)},
    "readings_not_accepted": {"Llama 3.1 8B": 24, "Phi-4 14B": 21, "Qwen2.5 7B": 22},
    # Largest share of the rule's one-step gain over accept_keep recovered by accept_confirm.
    "abstention_only_share": {"Llama 3.1 8B": "0.29", "Phi-4 14B": "0.05", "Qwen2.5 7B": "0.18"},
    # Laya, primary several-epoch setting: every quiet notice in the high bin; query share.
    "laya_query_share": 1.0,
    # Figure fig:primary: its data files copy the primary-setting differences; the rule is below
    # confirm-and-wait for every reader (interval below 0).
    "fig_primary_dir": "figures/data",
}


def f3(x):
    s = f"{x:.3f}"
    return "0.000" if s == "-0.000" else s


def ci(d):
    return f"{f3(d['diff'])} [{f3(d['ci'][0])}, {f3(d['ci'][1])}]"


def row(v):
    h2, p = v["H2"], v["H2"]["primary"]
    ml = p["mean_loss"]
    lr = v["measures"]["likelihood_ratio"]["none"]
    return (str(v["H1"]["supported"]), f3(ml["rule"]), f3(ml["keep"]), f3(ml["always_hold"]),
            ci(p["rule_minus"]["keep"]), str(h2["rule_below_keep"]),
            f"{lr:.2f}", f"{p['rule_keys_hedged_now']:.2f}", f"{p['rule_keys_waiting']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    root = ap.parse_args().root
    loc = json.loads((root / "results/e2/analysis.json").read_text())["readers"]
    cla = json.loads((root / "results/e2_claude/analysis.json").read_text())["readers"]
    fp = json.loads((root / "results/e2_full_precision/analysis.json").read_text())
    locf, claf = fp["local"], fp["hosted"]
    bad = []

    print("Table (contract B; primary multi-epoch setting)")
    for key, name in READERS + CLAUDE:
        got = row((loc | cla)[key])
        print(f"  {name:12s}", " | ".join(got))
        if got != EXPECTED[name]:
            bad.append(f"{name}: printed {EXPECTED[name]}, computed {got}")

    t = EXPECTED_TEXT
    for key, name in READERS[:3]:
        a = loc[key.replace("/B", "/A")]
        if a["H1"]["supported"] != t["h1_contract_A"][name]:
            bad.append(f"{name} H1 under A")
        if loc[key]["quality"]["error_cycles"] != t["error_cycles_B"][name]:
            bad.append(f"{name} error cycles")
    for key, name in READERS:
        v = loc[key]
        if ci(v["H2"]["primary"]["rule_minus"]["always_hold"]) != t["rule_minus_hold"][name]:
            bad.append(f"{name} rule - always_hold: {ci(v['H2']['primary']['rule_minus']['always_hold'])}")
        if v["H2"]["descriptive"]["settings_with_both_regimes"] != t["both_regimes_of_288"][name]:
            bad.append(f"{name} both regimes")
    if loc["laya"]["quality"]["case_repeats"] != t["laya"]:
        bad.append("Laya case-repeats")
    rep = loc["laya"] and json.loads((root / "results/e2/analysis.json").read_text())["laya_repeat"]
    if (rep["repeated"], rep["differ"]) != (t["laya_repeat"], t["laya_repeat_differ"]):
        bad.append("Laya repeat sample")
    below = sum(cla[k]["H2"]["primary"]["rule_minus"]["always_hold"]["rule_lower"] for k, _ in CLAUDE)
    if below != t["claude_rule_below_hold_primary"]:
        bad.append("Claude rule below always_hold")
    # Caption: the ratio is Haldane-adjusted; Laya never abstained on a quiet notice (0 of 70),
    # Sonnet never on a change notice (0 of 182).
    for v, strata, n in ((loc["laya"], ("no_change", "vague"), t["laya_quiet"]),
                         (cla["claude-sonnet-5-5/B"], ("cut", "increase"), t["sonnet_change"])):
        m = v["measures"]
        side = "quiet" if strata[0] == "no_change" else "change"
        if any(m["reply_type_share_by_stratum"][s]["none"] for s in strata) or m[side] != n:
            bad.append(f"no abstention on {side} notices ({n})")

    rows = [json.loads(line) for c in "AB" for line in
            (root / f"results/e2/replies-{c}.jsonl").read_text().splitlines()]
    if len(rows) != t["replies"] or sum(r["stop_reason"] == "max_tokens" for r in rows) != t["max_tokens"]:
        bad.append("local reply counts")
    crow = sum(len((root / f"results/e2_claude/replies-{c}.jsonl").read_text().splitlines()) for c in "AB")
    if crow != t["claude_replies"]:
        bad.append("Claude reply count")

    # Sensitivity paragraph (protocol 6.4 and 8): vague truth, floor hedge, convex cost.
    an = json.loads((root / "results/e2/analysis.json").read_text())
    P = "rho=0.5,s=0.2,c=0.002,shape=linear,kappa=0.05,lam=5.0,hedge=domain,p=test"
    F = P.replace("hedge=domain", "hedge=floor")
    shift = []
    for key, name in READERS:
        r, v = loc[key], an["vague_variant"][key]
        got = (v["H1"]["supported"], f3(v["H2"]["primary"]["rule_minus"]["keep"]["diff"]),
               v["H2"]["rule_below_keep"])
        if got != t["vague"][name]:
            bad.append(f"{name} vague truth: printed {t['vague'][name]}, computed {got}")
        below = r["H2"]["rule_below_keep_settings"]
        e = r["epochs"]["settings"]
        got = (sum("hedge=domain" in s for s in below), sum("hedge=floor" in s for s in below))
        if got != t["floor_below_keep"][name]:
            bad.append(f"{name} floor below keep: printed {t['floor_below_keep'][name]}, computed {got}")
        shift.append(abs(e[F]["rule_minus"]["keep"]["diff"] - e[P]["rule_minus"]["keep"]["diff"]))
        gaps = list(r["H2"]["convex_gap_rule_minus_dp"].values())
        got = (len(gaps), sum(g["diff"] > 0 for g in gaps))
        if got != t["convex_above_dp"][name]:
            bad.append(f"{name} convex gap: printed {t['convex_above_dp'][name]}, computed {got}")
        if max(g["diff"] for g in gaps) > t["convex_max_gap"]:
            bad.append(f"{name} convex gap above {t['convex_max_gap']}")
    if f3(max(shift)) != t["floor_max_shift"]:
        bad.append(f"floor shift at the primary setting: {max(shift)}")

    # One step against the protocol's other fixed policies; several epochs against always_hold.
    gaps = []
    for key, name in READERS:
        S = loc[key]["one_step"]["settings"]
        tie = lambda r: abs(r["diff"]) <= 1e-12 and max(abs(r["ci"][0]), abs(r["ci"][1])) <= 1e-12
        S = locf[key]["one_step"]["settings"]  # full precision for ties and intervals above 0
        if key != "laya":
            n = sum(s["rule_minus"]["accept_confirm"]["rule_lower"] for s in S.values())
            if n != t["below_accept_confirm"][name]:
                bad.append(f"{name} below accept_confirm: {n}")
            for k, s in S.items():  # a tie with confirm_all is a free confirmation, all replies confirmed
                if tie(s["rule_minus"]["confirm_all"]) and ("cost=free" not in k or
                        any(v != "confirm" for v in s["rule"]["choice"].values())):
                    bad.append(f"{name} tie with confirm_all outside a free confirmation: {k}")
        ca = [s["rule_minus"]["confirm_all"] for s in S.values()]
        got = (sum(r["rule_lower"] for r in ca), sum(tie(r) for r in ca), sum(r["ci"][0] > 0 for r in ca))
        if got != (t["below_confirm_all"][name], t["equal_confirm_all"][name], 0):
            bad.append(f"{name} confirm_all (below, equal, above): {got}")
        g = [s["mean_loss"]["rule"] - s["best_in_hindsight"]["mean_loss"] for s in S.values()]
        gaps += g
        if sum(abs(x) < 5e-5 for x in g) != t["equal_best"][name]:
            bad.append(f"{name} equal to the best in hindsight")
        lin = [v["rule_minus"]["always_hold"] for k, v in locf[key]["epochs"]["settings"].items()
               if "shape=linear" in k]
        got = (sum(r["rule_lower"] for r in lin), sum(r["ci"][0] > 0 for r in lin))
        if len(lin) != 288 or got != t["hold_grid"][name]:
            bad.append(f"{name} always_hold over the grid: {len(lin)} settings, {got}")
    if f3(max(gaps)) != t["best_max_gap"]:
        bad.append(f"largest gap above the best in hindsight: {max(gaps)}")

    # Several epochs against confirm_wait, hedge_now and keep (adverse side), all readers.
    def linear(v):
        return [s["rule_minus"] for k, s in v["epochs"]["settings"].items() if "shape=linear" in k]
    worst = []
    for key, name in READERS:
        lin = linear(locf[key])
        for b, field in (("confirm_wait", "below_confirm_wait"), ("hedge_now", "below_hedge_now")):
            n = sum(r[b]["rule_lower"] for r in lin)
            if n != t[field][name]:
                bad.append(f"{name} below {b}: {n}")
        above = [r["keep"]["diff"] for r in lin if r["keep"]["ci"][0] > 0]
        worst += above
        if len(above) != t["above_keep"][name]:
            bad.append(f"{name} above keep: {len(above)}")
    if max(worst) > t["above_keep_max"]:
        bad.append(f"largest difference above keep: {max(worst)}")
    worst = []
    for key, name in CLAUDE:
        above = [r["keep"]["diff"] for r in linear(claf[key]) if r["keep"]["ci"][0] > 0]
        worst += above
        if len(above) != t["claude_above_keep"][name]:
            bad.append(f"{name} above keep: {len(above)}")
    if max(worst) > t["claude_above_keep_max"]:
        bad.append(f"hosted, largest difference above keep: {max(worst)}")

    # Design split, Laya counts, readings and where the gain comes from.
    cases = [json.loads(line) for line in (root / "data/e2/cases.jsonl").read_text().splitlines()]
    for part in ("calibration", "test"):
        ch = sum(c["split"] == part and c["expect"] == "change" for c in cases)
        qu = sum(c["split"] == part and c["expect"] != "change" and c["category"] != "cancel" for c in cases)
        if (ch, qu) != t["split"][part]:
            bad.append(f"{part} split: {(ch, qu)}")
    ka, n_c, kq, n_q = t["laya_abstain"]
    lm = loc["laya"]["measures"]
    lr = ((ka + 0.5) / (n_c + 2)) / ((kq + 0.5) / (n_q + 2))   # 0.5 per reply type, four types
    if (lm["change"], lm["quiet"]) != (n_c, n_q) or f"{lr:.2f}" != f"{lm['likelihood_ratio']['none']:.2f}":
        bad.append(f"Laya abstentions {t['laya_abstain']} do not give its ratio {lm['likelihood_ratio']['none']}")
    for key, name in READERS[:3]:
        m = loc[key]["measures"]["readings_missing_truth"]
        if (m["missing"], m["readings"]) != t["readings_missing"][name]:
            bad.append(f"{name} readings missing the truth: {m}")
        S = loc[key]["one_step"]["settings"]
        if sum(s["rule"]["choice"]["reading"] != "accept" for s in S.values()) != t["readings_not_accepted"][name]:
            bad.append(f"{name} settings where readings were not accepted")
        sh = [(s["mean_loss"]["accept_keep"] - s["mean_loss"]["accept_confirm"]) /
              (s["mean_loss"]["accept_keep"] - s["mean_loss"]["rule"])
              for s in S.values() if s["mean_loss"]["accept_keep"] - s["mean_loss"]["rule"] > 1e-9]
        if f"{max(sh):.2f}" != t["abstention_only_share"][name]:
            bad.append(f"{name} abstention-only share: {max(sh):.2f}")
    # fig:primary: the CSVs are exact copies of the stored values; confirm-and-wait all below 0.
    figdir = root.parent / t["fig_primary_dir"]
    names = dict(READERS)
    for comp in ("keep", "always_hold", "confirm_wait"):
        rows = [r for r in csv.reader((figdir / f"primary_{comp}.csv").read_text().splitlines())
                if r and not r[0].startswith("#")][1:]
        raw = json.loads((root / "results/e2/analysis.json").read_text(), parse_float=str)["readers"]
        rawc = json.loads((root / "results/e2_claude/analysis.json").read_text(), parse_float=str)["readers"]
        want = [[names[k], raw[k]["H2"]["primary"]["rule_minus"][comp]["diff"],
                 *raw[k]["H2"]["primary"]["rule_minus"][comp]["ci"]] for k, _ in READERS]
        want += [[n, rawc[k]["H2"]["primary"]["rule_minus"][comp]["diff"],
                  *rawc[k]["H2"]["primary"]["rule_minus"][comp]["ci"]] for k, n in CLAUDE]
        if rows != want:
            bad.append(f"fig:primary data for {comp} differ from analysis.json")
    # fig:sensitivity: its data files copy the stored rule-minus-always-hold differences.
    short = {"llama3.1:8b/B": "llama", "phi4/B": "phi4", "qwen2.5:7b-instruct/B": "qwen", "laya": "laya"}
    for k, _ in READERS:
        rows = [r for r in csv.reader((figdir / f"sens_hold_{short[k]}.csv").read_text().splitlines())
                if r and not r[0].startswith("#")][1:]
        want = []
        for s, sl in (("0.0", "Stale 0"), ("0.2", "Stale 0.2"), ("0.5", "Stale 0.5")):
            for rho, rl in (("0.2", "Arrival 0.2"), ("0.5", "Arrival 0.5")):
                key = f"rho={rho},s={s},c=0.002,shape=linear,kappa=0.05,lam=5.0,hedge=domain,p=test"
                r = raw[k]["epochs"]["settings"][key]["rule_minus"]["always_hold"]
                want.append([sl, rl, r["diff"], *r["ci"]])
        if rows != want:
            bad.append(f"fig:sensitivity data for {k} differ from analysis.json")
    # caption: Phi-4 and Qwen below always-hold, Laya above it, in every setting shown.
    for k, sign in (("phi4/B", -1), ("qwen2.5:7b-instruct/B", -1), ("laya", 1)):
        S = loc[k]["epochs"]["settings"]
        for s in ("0.0", "0.2", "0.5"):
            for rho in ("0.2", "0.5"):
                iv = S[f"rho={rho},s={s},c=0.002,shape=linear,kappa=0.05,lam=5.0,hedge=domain,p=test"]["rule_minus"]["always_hold"]["ci"]
                if not (iv[1] < 0 if sign < 0 else iv[0] > 0):
                    bad.append(f"fig:sensitivity caption: {k} s={s} rho={rho} not clearly {'below' if sign < 0 else 'above'}")
    if not all(loc[k]["H2"]["primary"]["rule_minus"]["confirm_wait"]["rule_lower"] for k, _ in READERS):
        bad.append("fig:primary caption: rule not below confirm-and-wait for every reader")
    # fig:threshold: posterior after a missing reading and the rule's choice, as stored
    # (the response losses A, B are re-derived and asserted by figures/scripts/threshold_losses.py).
    th = {}
    for r in csv.DictReader(l for l in (figdir / "threshold_losses.csv").read_text().splitlines()
                            if not l.startswith("#")):
        th.setdefault(r["reader"], set()).add((r["pi_test"], r["choice"]))
    for k, name in READERS:
        rule = loc[k]["one_step"]["settings"]["lambda=5,cost=costly,env=optimistic,p=test"]["rule"]
        if th[name] != {(f"{rule['pi']['none']:.4f}", rule["choice"]["none"])}:
            bad.append(f"fig:threshold data for {name}: {th[name]}")
    lay = loc["laya"]["epochs"]["settings"][P]
    quiet_high = all(lm["reply_type_share_by_stratum"][s]["high"] == 1.0 for s in ("no_change", "vague"))
    if lay["rule_query_share"] != t["laya_query_share"] or not quiet_high:
        bad.append("Laya: quiet notices not all high, or query share not 1")

    # Several epochs: share of keep's loss the rule removes (exploratory; intervals in the
    # deliverables' stats/relative_reduction.csv, made with the study's bootstrap).
    share = {name: round(100 * (1 - loc[k]["epochs"]["settings"][P]["mean_loss"]["rule"]
                                / loc[k]["epochs"]["settings"][P]["mean_loss"]["keep"]))
             for k, name in READERS}
    lm = sorted(v for n, v in share.items() if n != "Laya")
    if (lm[0], lm[-1], share["Laya"]) != (35, 43, 65):
        bad.append(f"Several epochs: share of keep's loss removed {share}")

    # Limitations: exploratory nested bootstrap (calibration notices resampled, rule refitted),
    # stats/nested_bootstrap.csv made by stats/nested_bootstrap.py from the stored replies.
    nb = {(r["reader"], r["comparator"]): r for r in csv.DictReader(
        l for l in (Path(__file__).resolve().parents[1] / "stats/nested_bootstrap.csv").read_text().splitlines()
        if not l.startswith("#"))}
    iv = {k: (float(r["nested_lo"]), float(r["nested_hi"])) for k, r in nb.items()}
    if tuple(round(x, 3) for x in iv[("Phi-4 14B", "keep")]) != (-0.077, 0.001):
        bad.append(f"Limitations: Phi-4 nested interval against keep {iv[('Phi-4 14B', 'keep')]}")
    if not all(iv[(n, "keep")][1] < 0 for n in ("Llama 3.1 8B", "Qwen2.5 7B", "Laya")):
        bad.append("Limitations: a nested interval against keep other than Phi-4's reaches 0")
    ah = [n for _, n in READERS if iv[(n, "always_hold")][0] <= 0 <= iv[(n, "always_hold")][1]]
    if ah != ["Llama 3.1 8B", "Phi-4 14B", "Qwen2.5 7B"] or not iv[("Laya", "always_hold")][0] > 0:
        bad.append(f"Limitations: nested intervals against always-hold containing 0: {ah}")
    cw = [n for _, n in READERS if iv[(n, "confirm_wait")][0] <= 0 <= iv[(n, "confirm_wait")][1]]
    if cw != ["Llama 3.1 8B"]:
        bad.append(f"Limitations: nested intervals against confirm-and-wait containing 0: {cw}")
    # the calibration-fixed columns must equal the stored study intervals
    for k, name in READERS:
        for c in ("keep", "always_hold", "confirm_wait"):
            st = loc[k]["epochs"]["settings"][P]["rule_minus"][c]["ci"]
            r = nb[(name, c)]
            if [round(float(r["study_lo"]), 5), round(float(r["study_hi"]), 5)] != st:
                bad.append(f"nested_bootstrap.csv study interval for {name} {c} != stored {st}")

    # Grid counts split by query cost (kappa = 0 free, 0.05 costly), as printed in Several epochs:
    # below keep 138 to 144 (free) and 30 to 90 (costly); below always-hold with a free query only for Qwen (130).
    by_kappa = {"Llama 3.1 8B": {"0.0": (141, 0), "0.05": (75, 110)}, "Phi-4 14B": {"0.0": (138, 0), "0.05": (30, 144)},
                "Qwen2.5 7B": {"0.0": (144, 130), "0.05": (90, 144)}, "Laya": {"0.0": (144, 0), "0.05": (66, 58)}}
    for key, name in READERS:
        for kap, want in by_kappa[name].items():
            sub = [s["rule_minus"] for k, s in loc[key]["epochs"]["settings"].items()
                   if "shape=linear" in k and f"kappa={kap}," in k]
            got = (sum(r["keep"]["rule_lower"] for r in sub), sum(r["always_hold"]["rule_lower"] for r in sub))
            if len(sub) != 144 or got != want:
                bad.append(f"{name} kappa={kap} (below keep, below always_hold): {len(sub)} settings, {got}")
    lo = {k: min(v[k][0] for v in by_kappa.values()) for k in ("0.0", "0.05")}
    hi = {k: max(v[k][0] for v in by_kappa.values()) for k in ("0.0", "0.05")}
    if (lo["0.0"], hi["0.0"], lo["0.05"], hi["0.05"]) != (138, 144, 30, 90):
        bad.append("printed kappa ranges for keep")
    if [n for n, v in by_kappa.items() if v["0.0"][1] > 0] != ["Qwen2.5 7B"]:
        bad.append("free query: below always_hold for a reader other than Qwen")

    # Design, One step: test case-repeats with no reading (contract B) where holding ended exactly
    # like keep (prop1b), and for Phi-4 the two one-step baselines coincide in all 24 settings.
    hold_keep = {"Llama 3.1 8B": (65, 78), "Phi-4 14B": (28, 28), "Qwen2.5 7B": (54, 56)}
    for key, name in READERS[:3]:
        pb = loc[key]["prop1b"]
        if (pb["hold_equals_keep"], pb["no_reading"]) != hold_keep[name]:
            bad.append(f"{name} hold = keep after no reading: {pb['hold_equals_keep']} of {pb['no_reading']}")
        same = [abs(v["mean_loss"]["accept_hold"] - v["mean_loss"]["accept_keep"]) < 1e-12
                for v in loc[key]["one_step"]["settings"].values()]
        if len(same) != 24 or all(same) != (name == "Phi-4 14B"):
            bad.append(f"{name} one-step baselines coincide in {sum(same)} of {len(same)} settings")

    if bad:
        print("MISMATCH:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("every number matches")


if __name__ == "__main__":
    main()
