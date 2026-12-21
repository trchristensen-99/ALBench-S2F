"""Read the CAMEO deposit for the Gosai evoloop search and say what the search actually did.

WHY: the "0.90" that gets quoted for CAMEO's agentic search is a FULL-DATA retrain of the
top 20 on all 668,946 training rows, not a search result; the search itself (40% = 267,578
rows) peaked at test pearson_mean 0.88927. Conflating the two overstates the search by about
one point, and the deposit is the only place the distinction is recorded. This also pulls out
the mechanism facts we compare our own loop against -- lineage depth, recipe fixity, how
params and wall-clock grew over the run -- so none of them is quoted from memory.

Usage: python analyze_cameo_gosai_deposit_dec21.py [gosai40.json]
  fetch from github.com/cameo-db/cameo-db.github.io/studies if absent.
"""

from __future__ import annotations

import json
import statistics as st
import sys
from collections import Counter

PATH = sys.argv[1] if len(sys.argv) > 1 else "/tmp/gosai40.json"
d = json.load(open(PATH))
M = {m["id"]: m for m in d["models"]}
T = d["training"]
R = d["runs"]
search = [
    r
    for r in R
    if r["id"].startswith("trial-") and r.get("kind") == "train" and r["performance"].get("test")
]
full = [r for r in R if r["id"].startswith("full-C") and r["id"] != "full-C1"]
base_full = [r for r in R if r["id"] == "full-C1"]


def stats(x, n, f="{:,.4g}"):
    x = [q for q in x if q is not None]
    if not x:
        return
    print(
        f"   {n:22s} n={len(x):3d} min={f.format(min(x))} med={f.format(st.median(x))} max={f.format(max(x))}"
    )


def blk(rs, tag):
    print(f"\n== {tag} (n={len(rs)})")
    for k in ("pearson_K562", "pearson_mean", "r2_mean"):
        stats([r["performance"]["test"].get(k) for r in rs], "test " + k, "{:.5f}")
    stats([r["performance"].get("parameters") for r in rs], "params")
    stats([r["performance"].get("epochs_run") for r in rs], "epochs_run", "{:.0f}")
    stats([r["performance"].get("training_minutes") for r in rs], "train_min (A4000!)", "{:.1f}")


blk(search, "SEARCH TRIALS, 40% data (267,578 rows)")


def idx(r):
    return int(r["id"].split("-")[1])


ss = sorted(search, key=idx)
n = len(ss)
t = n // 3
blk(ss[:t], "  search, FIRST third (trials 1-~100)")
blk(ss[-t:], "  search, LAST third")
blk(full, "TOP-20 FULL-DATA RETRAIN, 100% (668,946 rows)")
blk(base_full, "MPRA-LegNet baseline retrained on 100%")
mf = [r for r in R if r["id"] == "malinois-full"]
blk(mf, "Malinois retrained on 100%")

bv = max(search, key=lambda r: r["performance"].get("valid", {}).get("r2_mean", -9))
print(
    f"\nSEARCH best_run (their pick, valid r2_mean) = {d['experiment']['conclusions']['best_run']}; my val-argmax = {bv['id']}"
)
pf = bv["performance"]
print(
    f"   test pearson_K562={pf['test']['pearson_K562']:.5f}  pearson_mean={pf['test']['pearson_mean']:.5f}  r2_mean={pf['test']['r2_mean']:.5f} params={pf['parameters']:,} min={pf['training_minutes']}"
)
bt = max(search, key=lambda r: r["performance"]["test"]["pearson_K562"])
print(
    f"   search max test pearson_K562 (test-peeking) = {bt['id']} {bt['performance']['test']['pearson_K562']:.5f}"
)
bf = max(full, key=lambda r: r["performance"]["test"]["pearson_K562"])
print(
    f"   full-retrain max test pearson_K562 = {bf['id']} {bf['performance']['test']['pearson_K562']:.5f} pmean={bf['performance']['test']['pearson_mean']:.5f}"
)

print("\n== LINEAGE DEPTH ==")


def depth(mid):
    dd = 0
    seen = set()
    while mid in M and M[mid].get("parent") and mid not in seen:
        seen.add(mid)
        mid = M[mid]["parent"]
        dd += 1
    return dd


top20 = [r["model"] for r in full]
dp = [depth(m) for m in top20]
print("  top-20 retrained models, edit-depth from a root:", sorted(dp))
print("  med", st.median(dp), "max", max(dp))
allm = sorted({r["model"] for r in search})
dpa = [depth(m) for m in allm]
print(
    f"  all {len(allm)} search models: depth med {st.median(dpa)} max {max(dpa)}; with a parent {sum(1 for m in allm if M[m].get('parent'))}/{len(allm)}"
)
print("  depth histogram:", sorted(Counter(dpa).items()))

print("\n== RECIPE FIXITY ==")


def key(tid):
    s = T[tid]["settings"]
    return (
        s.get("optimizer"),
        s.get("lr"),
        s.get("weight_decay"),
        s.get("batch_size"),
        s.get("epochs"),
        s.get("patience"),
        s.get("plateau_patience"),
    )


kc = Counter(key(r["training"]) for r in search if r["training"] in T)
print(f"  {len(kc)} distinct core recipes over {sum(kc.values())} search trials")
for k, c in kc.most_common(6):
    print("   ", c, "x", k)
print(
    f"  modal recipe covers {kc.most_common(1)[0][1]}/{sum(kc.values())} = {100 * kc.most_common(1)[0][1] / sum(kc.values()):.1f}%"
)
print(f"  training-config objects: {len(T)}")

print("\n== MOVE TYPES / history ==")
print(" move:", Counter(r.get("history", {}).get("move") for r in search).most_common(12))
print(" purpose:", Counter(r.get("history", {}).get("purpose") for r in search).most_common(12))
print(
    " predicted_effect reported:",
    sum(
        1
        for r in search
        if r.get("history", {}).get("predicted_effect") not in (None, "not_reported")
    ),
)
print(" distinct models:", len({r["model"] for r in search}), "over", len(search), "trials")
print(" distinct hypotheses:", len({r.get("history", {}).get("hypothesis") for r in search}))
print(" distinct lineages:", len(d["experiment"]["search"]["lineages"]))

print("\n== SAME-MODEL REPEATS (recipe/seed variance within one architecture) ==")
by = {}
for r in search:
    by.setdefault(r["model"], []).append(r)
sp = []
for m, rs in by.items():
    if len(rs) > 1:
        v = [x["performance"]["test"]["pearson_K562"] for x in rs]
        sp.append(max(v) - min(v))
print(
    f"  {len(sp)} models run >1x; within-model test-K562 spread: med {st.median(sp):.4f} max {max(sp):.4f}"
)
