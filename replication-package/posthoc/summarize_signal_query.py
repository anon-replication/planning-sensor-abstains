"""Post hoc: better/comparable/worse counts for the rule against signal-query, by setting factor.
Usage: python3 -I summarize_signal_query.py signal_query_grid.csv"""
import csv,sys,collections
rows=[r for r in csv.DictReader(l for l in open(sys.argv[1]) if not l.startswith("#"))]
def cls(r): return "better" if float(r["hi_sq"])<0 else ("worse" if float(r["lo_sq"])>0 else "comparable")
for rd in ["Llama","Phi-4","Qwen","Laya"]:
    R=[r for r in rows if r["reader"]==rd]; c=collections.Counter(cls(r) for r in R)
    print(f"== {rd}: rule better {c['better']}, comparable {c['comparable']}, worse {c['worse']} of {len(R)}")
    for f in ["kappa","lam","s","rho","c","hedge","p"]:
        print(f"   {f:6s} "+"   ".join(f"{v}: "+"/".join(str(collections.Counter(cls(r) for r in R if r[f]==v)[k]) for k in ("better","comparable","worse")) for v in sorted(set(r[f] for r in R))))
