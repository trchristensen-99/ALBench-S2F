"""Three-way comparison: our ar129 architecture loop vs tuned MPRA-LegNet vs (offline) CAMEO.

WHY this script exists: the headline number for "agentic architecture search" has been
quoted from three sources that are not on the same label scale and not even on the same
size grid. This collects OUR side -- every stored student prediction from the ar129 loop
and from the tuned-LegNet benches -- scores them all the same way (Pearson r on the
genomic test set against oracle_v3 K562 labels), and stacks them with the canonical
positive-ElasticNetCV blend rather than a plain mean, which collapses on uneven quality.

Size is selected by EXACT suffix: `*d30000*` also matches `d300000`, and that glob has
already produced a wrong headline here once.
"""

from __future__ import annotations

import json
import os
import sys
from glob import glob

import numpy as np

sys.path.insert(0, "/grid/wsbs/home_norepl/christen/ALBench-S2F")
from albench.ensemble.stack import fit_elasticnet_stack  # noqa: E402

EVAL = "/grid/koo/home/christen/nov25_extra/eval_multicell"
AR129 = "/grid/koo/home/christen/nov25_extra/outputs/ar129"
PB89 = "/grid/koo/home/christen/nov25_extra/outputs/pb89"
ME132 = "/grid/koo/home/christen/nov25_extra/outputs/me132"


def r(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


gen = np.load(f"{EVAL}/genomic_oracle.multicell.npz", allow_pickle=True)
val = np.load(f"{EVAL}/val_V0.multicell.npz", allow_pickle=True)
Y_TEST = np.asarray(gen["k562_label"], float)
Y_VAL = np.asarray(val["k562_label"], float)
print(f"test genomic n={Y_TEST.size}  val_V0 n={Y_VAL.size}", flush=True)


def collect(cell):
    out = []
    for npz in sorted(glob(os.path.join(cell, "*.npz"))):
        base = npz[:-4]
        meta_p = base + "_meta.json"
        if not os.path.exists(meta_p):
            continue
        try:
            z = np.load(npz, allow_pickle=True)
            if "test_pred_genomic" not in z.files or "val_pred" not in z.files:
                continue
            tp = np.asarray(z["test_pred_genomic"], float)
            vp = np.asarray(z["val_pred"], float)
            if tp.shape != Y_TEST.shape or vp.shape != Y_VAL.shape:
                print(f"  SHAPE SKIP {npz}: test {tp.shape} val {vp.shape}")
                continue
            if not (np.isfinite(tp).all() and np.isfinite(vp).all()):
                continue
            m = json.load(open(meta_p))
        except Exception as e:  # noqa: BLE001
            print(f"  READ FAIL {npz}: {e}")
            continue
        tc = m.get("train_config") or {}
        out.append(
            dict(
                cell=os.path.basename(cell),
                mid=m.get("model_id", os.path.basename(base)),
                params=m.get("n_params"),
                epochs=m.get("epochs_trained"),
                minutes=(m.get("train_time_sec") or 0) / 60.0,
                idea=m.get("idea"),
                opt=m.get("optimizer_used") or tc.get("optimizer"),
                lr=tc.get("lr"),
                wd=tc.get("weight_decay"),
                bs=tc.get("batch_size"),
                ep_req=tc.get("epochs"),
                sched=tc.get("lr_schedule"),
                seed=m.get("seed"),
                test=r(tp, Y_TEST),
                val=r(vp, Y_VAL),
                tp=tp,
                vp=vp,
            )
        )
    return out


def summarize(name, recs, verbose=True):
    if not recs:
        print(f"\n### {name}: NO MODELS")
        return None
    t = np.array([x["test"] for x in recs])
    v = np.array([x["val"] for x in recs])
    p = np.array([x["params"] if x["params"] else np.nan for x in recs], float)
    e = np.array([x["epochs"] if x["epochs"] else np.nan for x in recs], float)
    mn = np.array([x["minutes"] for x in recs], float)
    best_i = int(np.argmax(t))
    valsel_i = int(np.argmax(v))
    val_X = np.stack([x["vp"] for x in recs])
    test_X = np.stack([x["tp"] for x in recs])
    _, stk = fit_elasticnet_stack(val_X, Y_VAL, test_X)
    stk_r = r(stk, Y_TEST)
    mean_r = r(test_X.mean(0), Y_TEST)
    res = dict(
        name=name,
        n=len(recs),
        best=float(t.max()),
        valsel=float(t[valsel_i]),
        median=float(np.median(t)),
        min=float(t.min()),
        stack=stk_r,
        plain_mean=mean_r,
        params_med=float(np.nanmedian(p)),
        params_max=float(np.nanmax(p)),
        epochs_med=float(np.nanmedian(e)),
        minutes_med=float(np.nanmedian(mn)),
        minutes_max=float(np.nanmax(mn)),
        sd=float(t.std(ddof=1)) if len(t) > 1 else float("nan"),
    )
    print(f"\n### {name}   n_models={len(recs)}")
    print(
        f"  test r : best {t.max():.4f} | val-selected {t[valsel_i]:.4f} | median {np.median(t):.4f} | min {t.min():.4f} | sd {res['sd']:.4f}"
    )
    print(f"  ENSEMBLE: ElasticNetCV stack {stk_r:.4f}   (plain mean {mean_r:.4f})")
    print(
        f"  params : median {np.nanmedian(p):,.0f}  max {np.nanmax(p):,.0f}  min {np.nanmin(p):,.0f}"
    )
    print(f"  epochs : median {np.nanmedian(e):.0f}  max {np.nanmax(e):.0f}")
    print(f"  minutes: median {np.nanmedian(mn):.1f}  max {np.nanmax(mn):.1f}")
    if verbose:
        print(
            f"  BEST   : {recs[best_i]['cell']}/{recs[best_i]['mid']} params={recs[best_i]['params']:,} ep={recs[best_i]['epochs']} min={recs[best_i]['minutes']:.1f}"
        )
        print(f"           idea: {str(recs[best_i]['idea'])[:140]}")
        print(
            f"  VALSEL : {recs[valsel_i]['cell']}/{recs[valsel_i]['mid']} test={t[valsel_i]:.4f} val={v[valsel_i]:.4f}"
        )
    return res


def suffix_group(root, suffix):
    cells = []
    for d in sorted(glob(os.path.join(root, "*"))):
        if not os.path.isdir(d):
            continue
        b = os.path.basename(d)
        if suffix == "":
            if not any(b.endswith(s) for s in ("_d30000", "_d100000", "_d300000")):
                cells.append(d)
        elif b.endswith(suffix):
            cells.append(d)
    return cells


RESULTS = {}

print("\n" + "=" * 90)
print("PART 1 -- OUR ARCHITECTURE LOOP (ar129)")
print("=" * 90)
for suffix, label in [("_d300000", "300k"), ("_d100000", "100k"), ("_d30000", "30k"), ("", "10k")]:
    cells = suffix_group(AR129, suffix)
    print(f"\n--- ar129 size {label}: {len(cells)} cells ---")
    pooled = []
    for c in cells:
        recs = collect(c)
        pooled += recs
        if recs:
            t = np.array([x["test"] for x in recs])
            print(
                f"   {os.path.basename(c):45s} n={len(recs):3d} best={t.max():.4f} med={np.median(t):.4f}"
            )
    RESULTS[f"ar129_{label}"] = summarize(f"ar129 ALL CELLS POOLED @ {label}", pooled)
    # distinct ideas (refinement check)
    ideas = [x["idea"] for x in pooled if x["idea"]]
    print(f"  distinct ideas: {len(set(ideas))} of {len(ideas)} models")
    # recipe spread
    for key in ("opt", "lr", "wd", "bs", "ep_req", "sched"):
        vals = {}
        for x in pooled:
            vals[x[key]] = vals.get(x[key], 0) + 1
        print(f"  recipe[{key}]: {dict(sorted(vals.items(), key=lambda kv: -kv[1])[:6])}")
    if pooled:
        cap = max(x["minutes"] for x in pooled)
        n_near = sum(1 for x in pooled if x["minutes"] > 0.95 * 120)
        print(f"  walltime: max {cap:.1f} min, models >114 min (95% of a 120-min cap): {n_near}")

print("\n" + "=" * 90)
print("PART 2 -- TUNED MPRA-LegNet")
print("=" * 90)
ln300 = []
for p in ("pilotA", "pilotB", "pilotC"):
    c = f"{PB89}/{p}/bench38_ln_e300_wd05_300k_c20"
    recs = collect(c)
    for x in recs:
        x["cell"] = f"{p}/{os.path.basename(c)}"
    print(
        f"  {p}: n={len(recs)} seeds={[x['seed'] for x in recs]} test={[round(x['test'], 4) for x in recs]}"
    )
    ln300 += recs
RESULTS["legnet_300k"] = summarize("TUNED MPRA-LegNet @ 300k (9 seeds)", ln300)
for d, lab in [("legnet_d100000", "100k"), ("legnet_d30000", "30k"), ("legnet_d10000", "10k")]:
    recs = collect(f"{ME132}/{d}")
    RESULTS[f"legnet_{lab}"] = summarize(f"TUNED MPRA-LegNet @ {lab}", recs)

print("\n" + "=" * 90)
print("PART 3 -- HEAD TO HEAD at 300k (oracle-label scale, K562 genomic test)")
print("=" * 90)
hdr = f"{'source':38s} {'n':>4s} {'best':>7s} {'valsel':>7s} {'median':>7s} {'stack':>7s} {'params_med':>11s} {'ep_med':>7s} {'min_med':>8s}"
print(hdr)
for k in (
    "ar129_300k",
    "legnet_300k",
    "ar129_100k",
    "legnet_100k",
    "ar129_30k",
    "legnet_30k",
    "ar129_10k",
    "legnet_10k",
):
    x = RESULTS.get(k)
    if not x:
        continue
    print(
        f"{k:38s} {x['n']:4d} {x['best']:7.4f} {x['valsel']:7.4f} {x['median']:7.4f} {x['stack']:7.4f} {x['params_med']:11,.0f} {x['epochs_med']:7.0f} {x['minutes_med']:8.1f}"
    )

print("\n--- COMBINED ar129 + LegNet stack @ 300k ---")
both = RESULTS and None
allrecs = []
for suffix in ["_d300000"]:
    for c in suffix_group(AR129, suffix):
        allrecs += collect(c)
allrecs += ln300
summarize("ar129 + tuned-LegNet COMBINED @ 300k", allrecs, verbose=False)

json.dump(
    {k: v for k, v in RESULTS.items() if v},
    open("/grid/koo/home/christen/nov25_extra/outputs/three_way_summary.json", "w"),
    indent=1,
)
print("\nwrote /grid/koo/home/christen/nov25_extra/outputs/three_way_summary.json")
