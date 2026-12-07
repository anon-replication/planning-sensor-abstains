"""Post hoc: share of the variance of each contrast across reader x setting explained by reader, by each
setting factor, and by reader x kappa (sequential sums of squares in cell means; descriptive only)."""
import csv, sys, collections, itertools
rows = [r for r in csv.DictReader(l for l in open(sys.argv[1]) if not l.startswith("#"))]
for con in ["rule vs calibration-free policy", "selective vs unconditional query", "calibrated vs fixed responses", "rule vs keep"]:
    R = [r for r in rows if r["contrast"] == con]; y = [float(r["diff"]) for r in R]; m = sum(y) / len(y)
    tot = sum((v - m) ** 2 for v in y)
    def ss(keys):
        g = collections.defaultdict(list)
        for r, v in zip(R, y): g[tuple(r[k] for k in keys)].append(v)
        return sum(len(vs) * (sum(vs) / len(vs) - m) ** 2 for vs in g.values()) / tot
    parts = {f: ss([f]) for f in ["reader", "kappa", "lam", "p", "s", "rho", "c", "hedge"]}
    parts["reader x kappa"] = ss(["reader", "kappa"]); parts["reader x kappa x lam x p"] = ss(["reader", "kappa", "lam", "p"])
    print(f"{con}: " + ", ".join(f"{k} {v:.0%}" for k, v in parts.items()))
