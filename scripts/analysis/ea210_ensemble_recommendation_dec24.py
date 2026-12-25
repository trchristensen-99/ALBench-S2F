"""Choose the ensemble to deploy: diverse, high-performing, and as cheap to retrain as possible (arm ea210).

WHY this exists. The students in this study are retrained on every candidate training corpus, so
the cost of ONE member is multiplied by the number of corpora under test. That makes parameter
count a first-class term in the objective, not a footnote, and it makes "take the top-k by
validation Pearson" the wrong rule: the top of the ar195 table is dominated by 10-40M-parameter
networks whose advantage over a 1.3M LegNet is smaller than the gain from stacking two cheap
members.

WHY NOT just rank the four sources against each other. Three label scales are in play and only two
of them are the same scale:

  * ar195 / cx181 / evoloop_k562 report K562 Pearson against ORACLE_V3 labels on the genomic
    reservoir, trained on D rows of that reservoir.
  * mc180 (our tuned LegNet) and the PI's EvoLoop teachers and students report 3-cell Pearson
    against the REAL Gosai measurement on chr7+13, trained on ~640-670k real rows.

The oracle-vs-real offset was measured at +0.0399 and it SHRINKS as the model improves, so it is
not a constant anyone may add. This script therefore ranks only inside a scale, and reports the
second scale from ev200's re-score (which put the EvoLoop weights and our LegNet seeds on ONE row
set) rather than inventing a conversion. Anything that crosses the two is reported as a caveat,
never as a rank.

WHY THE RESIDUAL-CORRELATION BASELINE IS A REPLICATE AND NOT A FAMILY LABEL. Two models from the
same ar195 cell share a proposer context and an elite lineage, so their residuals correlate about
0.02 higher than two models of the same configuration trained in independent runs. Measuring
diversity against the within-cell number manufactures a false positive for any outside member.
ar195 contains explicit `_rep2` / `_rep3` sibling cells for several configurations, so the honest
floor is measurable here rather than assumed, and the script reports all three strata
(within-cell, rep-sibling, unrelated-cell) side by side.

WHY DIVERSITY IS NEVER A FILTER. A low residual correlation is also what a broken model looks
like: large unstructured error decorrelates from everything. A gate on decorrelation selected
AGAINST quality here before (kept-member mean residual r 0.808 against 0.798 over all
candidates), and the user rejected it for that reason. Selection is the non-negative fit on the
validation set; the residual-correlation matrix is computed and reported as a DESCRIPTIVE check
on whether the candidates we generated are actually different.

WHY CAPACITY IS NOT READ AS A TREND WITHOUT `stop_reason`. 57% of ar195 models are
`truncated_by_time`, and corr(params, truncated) = +0.38 while corr(params, val_r) = -0.057. Some
big models are UNFINISHED, not worse. Every capacity statement here is recomputed inside the
converged subset as well as over all candidates, and `unknown` is counted as a value.

Usage (one CPU job, ~10 min, no GPU):
    python scripts/analysis/ea210_ensemble_recommendation_dec24.py --out ea210.json
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

K = os.environ.get("K", "/grid/koo/home/christen/nov25_extra")
PRIMARY_D = 300000


def pear(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def arr_hash(a) -> str:
    return hashlib.sha1(np.ascontiguousarray(np.asarray(a, np.float32)).tobytes()).hexdigest()[:12]


# --------------------------------------------------------------------------- inventory


def load_candidates(verbose=True):
    """Every model with saved val_pred/test_pred, with its meta and its label-set fingerprint."""
    cands = []
    srcs = []
    for cell in sorted(os.listdir(f"{K}/outputs/ar195")):
        srcs.append(("ar195", cell, f"{K}/outputs/ar195/{cell}"))
    for arm in ("arm1",):
        p = f"{K}/outputs/evoloop_k562/{arm}"
        if os.path.isdir(p):
            srcs.append(("evoloop", arm, p))
    if os.path.isdir(f"{K}/outputs/cx181"):
        srcs.append(("cx181", "cx181", f"{K}/outputs/cx181"))
    # c1 is the loop's own top-8 architectures retrained with the tuned-LegNet recipe at three
    # INDEPENDENT seeds each. Its val/test rows hash identical to ar195's, and those 8x3 triplets
    # are the only same-configuration independent replicates on this scale, so they carry the
    # honest residual-correlation floor that within-cell ar195 pairs cannot.
    if os.path.isdir(f"{K}/outputs/c1_top8_tuned"):
        srcs.append(("c1", "c1_top8_tuned", f"{K}/outputs/c1_top8_tuned"))

    lab_cache = {}
    for source, cell, d in srcs:
        labp = f"{d}/labels.npz"
        if not os.path.exists(labp):
            continue
        if labp not in lab_cache:
            L = np.load(labp)
            lab_cache[labp] = {k: L[k] for k in L.files}
        lab = lab_cache[labp]
        vl = lab["val_labels"]
        vl = vl[:, 0] if vl.ndim > 1 else vl
        vh, th = arr_hash(vl), arr_hash(lab["test_oracle"])
        for mp in sorted(glob.glob(f"{d}/*_meta.json")):
            npzp = mp[: -len("_meta.json")] + ".npz"
            if not os.path.exists(npzp):
                continue
            try:
                m = json.load(open(mp))
            except Exception:
                continue
            m.pop("source", None)
            cands.append(
                dict(
                    source=source,
                    cell=cell,
                    model_id=m.get("model_id", Path(mp).stem.replace("_meta", "")),
                    npz=npzp,
                    labels=labp,
                    val_hash=vh,
                    test_hash=th,
                    n_params=int(m.get("n_params", 0) or 0),
                    val_r=float(m.get("val_pearson", np.nan) or np.nan),
                    test_oracle_r=float(m.get("test_oracle_pearson", np.nan) or np.nan),
                    stop_reason=m.get("stop_reason", "unknown"),
                    truncated=m.get("truncated_by_time", None),
                    converged=m.get("converged", None),
                    epochs_trained=m.get("epochs_trained", None),
                    epochs_requested=m.get("epochs_requested", None),
                    train_time_sec=float(m.get("train_time_sec", np.nan) or np.nan),
                    optimizer=m.get("optimizer_used", m.get("train_config", {}).get("optimizer")),
                    seed=m.get("seed", None),
                    lineage_depth=m.get("lineage_depth", None),
                    parent=m.get("parent_model_id", None),
                    col=int(m.get("test_scored_column", 0) or 0),
                    D=int(m.get("D", 0) or 0),
                    idea=(m.get("idea") or m.get("cameo_name") or "")[:90],
                    gpu=m.get("gpu", ""),
                )
            )
    # D is in the ar195 cell name, not always in the meta
    for c in cands:
        if c["D"] == 0:
            mm = re.search(r"_d(\d+)$", c["cell"])
            c["D"] = (
                int(mm.group(1)) if mm else (PRIMARY_D if c["source"] in ("cx181", "c1") else 0)
            )
    if verbose:
        print(f"[inventory] {len(cands)} candidates with predictions")
    return cands, lab_cache


def base_cell(cell: str) -> str:
    """Strip the explicit replicate marker so rep-sibling cells share a key."""
    return re.sub(r"_rep\d+", "", cell)


# --------------------------------------------------------------------------- stacking


def nnls_fit(P, y):
    """Non-negative least squares with intercept; the fit IS the member selection."""
    from scipy.optimize import nnls

    A = np.concatenate([P, np.ones((P.shape[0], 1))], 1)
    w, _ = nnls(A, y)
    return w


def stack_eval(Pv, yv, Pt, yt):
    w = nnls_fit(Pv, yv)
    pv = Pv @ w[:-1] + w[-1]
    pt = Pt @ w[:-1] + w[-1]
    return pear(pv, yv), pear(pt, yt), w


def boot_ci(pred, y, n=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    rs = [pear(pred[s], y[s]) for s in (rng.choice(idx, len(idx), True) for _ in range(n))]
    return float(np.std(rs)), float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))


def greedy_frontier(Pv, yv, Pt, yt, params, names, max_k=24):
    """Forward selection on the VALIDATION stack only; test is read out, never selected on."""
    chosen, rows, rem = [], [], list(range(Pv.shape[1]))
    for _ in range(min(max_k, Pv.shape[1])):
        best = None
        for j in rem:
            s = chosen + [j]
            vr, _, _ = stack_eval(Pv[:, s], yv, Pt[:, s], yt)
            if best is None or vr > best[0]:
                best = (vr, j)
        if best is None:
            break
        chosen.append(best[1])
        rem.remove(best[1])
        vr, tr, w = stack_eval(Pv[:, chosen], yv, Pt[:, chosen], yt)
        rows.append(
            dict(
                k=len(chosen),
                added=names[best[1]],
                total_params=int(sum(params[j] for j in chosen)),
                val_r=vr,
                test_oracle_r=tr,
                members=[names[j] for j in chosen],
                weights=[float(x) for x in w[:-1]],
            )
        )
        print(
            f"  k={len(chosen):2d} +{names[best[1]][:44]:44s} "
            f"params={sum(params[j] for j in chosen) / 1e6:6.2f}M val={vr:.4f} test={tr:.4f}"
        )
    return rows


def budget_frontier(Pv, yv, Pt, yt, params, names, budgets):
    """Same forward selection, but a candidate may not be added if it breaks the budget."""
    out = []
    for B in budgets:
        chosen, tot, rem = [], 0, [j for j in range(Pv.shape[1]) if params[j] <= B]
        while True:
            best = None
            for j in rem:
                if tot + params[j] > B:
                    continue
                s = chosen + [j]
                vr, _, _ = stack_eval(Pv[:, s], yv, Pt[:, s], yt)
                if best is None or vr > best[0]:
                    best = (vr, j)
            if best is None:
                break
            if chosen:
                prev, _, _ = stack_eval(Pv[:, chosen], yv, Pt[:, chosen], yt)
                if best[0] <= prev + 1e-5:
                    break
            chosen.append(best[1])
            tot += params[best[1]]
            rem.remove(best[1])
        if not chosen:
            continue
        vr, tr, w = stack_eval(Pv[:, chosen], yv, Pt[:, chosen], yt)
        pt = Pt[:, chosen] @ w[:-1] + w[-1]
        sd, lo, hi = boot_ci(pt, yt)
        out.append(
            dict(
                budget=int(B),
                k=len(chosen),
                total_params=int(tot),
                val_r=vr,
                test_oracle_r=tr,
                test_boot_sd=sd,
                test_ci=[lo, hi],
                members=[names[j] for j in chosen],
                member_params=[int(params[j]) for j in chosen],
                weights=[float(x) for x in w[:-1]],
            )
        )
        print(
            f"[budget {B / 1e6:6.2f}M] k={len(chosen):2d} used={tot / 1e6:6.2f}M "
            f"val={vr:.4f} test={tr:.4f} (+-{sd:.4f})"
        )
    return out


# --------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ea210_ensemble_recommendation.json")
    ap.add_argument("--D", type=int, default=PRIMARY_D)
    ap.add_argument("--max_k", type=int, default=24)
    a = ap.parse_args()

    cands, labs = load_candidates()
    res = {"n_candidates_all": len(cands)}

    # ---- what is in the table, and does it share one eval row set
    by_src = {}
    for c in cands:
        by_src.setdefault(c["source"], []).append(c)
    res["by_source"] = {k: len(v) for k, v in by_src.items()}
    res["D_counts"] = {}
    for c in cands:
        res["D_counts"][str(c["D"])] = res["D_counts"].get(str(c["D"]), 0) + 1
    print("[by source]", res["by_source"])
    print("[by D]", res["D_counts"])

    vh = {}
    for c in cands:
        vh.setdefault((c["val_hash"], c["test_hash"]), []).append(c["source"] + "/" + c["cell"])
    res["label_groups"] = {f"{k[0]}|{k[1]}": sorted(set(v)) for k, v in vh.items()}
    print(f"[label sets] {len(vh)} distinct (val_hash, test_hash) groups")
    for k, v in vh.items():
        print(f"   {k[0]}|{k[1]}  n_cells={len(set(v))}  e.g. {sorted(set(v))[:3]}")

    # ---- stop_reason / truncation / capacity, over ALL candidates
    sr = {}
    for c in cands:
        sr[str(c["stop_reason"])] = sr.get(str(c["stop_reason"]), 0) + 1
    res["stop_reason_counts"] = sr
    print("[stop_reason]", sr)

    P = np.array([c["n_params"] for c in cands], float)
    V = np.array([c["val_r"] for c in cands], float)
    T = np.array([1.0 if c["truncated"] else 0.0 for c in cands])
    res["corr_params_val_all"] = pear(P, V)
    res["corr_params_truncated_all"] = pear(P, T)
    conv = [i for i, c in enumerate(cands) if not c["truncated"]]
    res["n_converged"] = len(conv)
    res["corr_params_val_converged"] = pear(P[conv], V[conv])
    print(
        f"[capacity] all: corr(params,val)={res['corr_params_val_all']:.3f} "
        f"corr(params,trunc)={res['corr_params_truncated_all']:.3f} | "
        f"converged only (n={len(conv)}): corr(params,val)={res['corr_params_val_converged']:.3f}"
    )

    # ---- primary pool: one D, one label set
    pool = [c for c in cands if c["D"] == a.D]
    if not pool:
        raise SystemExit(f"no candidates at D={a.D}")
    # keep the single largest label group so every column is on identical rows
    g = {}
    for c in pool:
        g.setdefault((c["val_hash"], c["test_hash"]), []).append(c)
    key = max(g, key=lambda k: len(g[k]))
    dropped = [c["model_id"] for c in pool if (c["val_hash"], c["test_hash"]) != key]
    pool = g[key]
    res["primary"] = dict(
        D=a.D, n=len(pool), label_key=f"{key[0]}|{key[1]}", n_dropped_other_labelset=len(dropped)
    )
    print(f"[primary] D={a.D}: {len(pool)} candidates on label set {key}; dropped {len(dropped)}")

    lab = labs[pool[0]["labels"]]
    yv = lab["val_labels"]
    yv = yv[:, 0] if yv.ndim > 1 else yv
    yt = np.asarray(lab["test_oracle"], np.float64)
    yv = np.asarray(yv, np.float64)

    Pv = np.zeros((len(yv), len(pool)))
    Pt = np.zeros((len(yt), len(pool)))
    keep = []
    for i, c in enumerate(pool):
        d = np.load(c["npz"])
        vp, tp = d["val_pred"], d["test_pred"]
        vp = vp[:, c["col"]] if vp.ndim > 1 else vp
        tp = tp[:, c["col"]] if tp.ndim > 1 else tp
        if len(vp) != len(yv) or len(tp) != len(yt) or not np.isfinite(vp).all():
            continue
        Pv[:, len(keep)] = vp
        Pt[:, len(keep)] = tp
        keep.append(c)
    Pv, Pt = Pv[:, : len(keep)], Pt[:, : len(keep)]
    pool = keep
    names = [f"{c['source']}:{c['cell']}:{c['model_id']}" for c in pool]
    params = [c["n_params"] for c in pool]
    print(f"[loaded] {len(pool)} prediction columns, val n={len(yv)}, test n={len(yt)}")

    # recompute val/test r from the predictions themselves (never trust the stamped number)
    for i, c in enumerate(pool):
        c["val_r_recomputed"] = pear(Pv[:, i], yv)
        c["test_r_recomputed"] = pear(Pt[:, i], yt)
    # The stamped val_pearson is the BEST epoch; val_pred is whatever epoch was saved. Where the
    # two disagree the stamped number is not the number the saved predictions can reproduce, so
    # every figure below is built from the predictions and the gap is reported, not smoothed over.
    gaps = np.array([abs(c["val_r_recomputed"] - c["val_r"]) for c in pool])
    res["recompute_vs_stamped_maxdiff"] = float(np.nanmax(gaps))
    res["n_stamped_gap_gt_0.005"] = int((gaps > 0.005).sum())
    res["n_stamped_gap_gt_0.001"] = int((gaps > 0.001).sum())
    res["stamped_gap_offenders"] = [
        dict(
            name=f"{pool[i]['source']}:{pool[i]['cell']}:{pool[i]['model_id']}",
            stamped=pool[i]["val_r"],
            recomputed=pool[i]["val_r_recomputed"],
            stop_reason=pool[i]["stop_reason"],
        )
        for i in np.argsort(-gaps)[:10]
        if gaps[i] > 0.005
    ]
    print(
        f"[check] max |recomputed - stamped| val r = {res['recompute_vs_stamped_maxdiff']:.2e}; "
        f"{res['n_stamped_gap_gt_0.005']} models differ by >0.005, "
        f"{res['n_stamped_gap_gt_0.001']} by >0.001"
    )

    # ---- residual correlation, stratified by how related two members are
    Rv = Pv - yv[:, None]
    Rv = (Rv - Rv.mean(0)) / (Rv.std(0) + 1e-12)
    C = (Rv.T @ Rv) / len(yv)

    def arch_key(c):
        """c1 model ids are <arch>_s<seed>; strip the seed so a triplet shares one key."""
        return re.sub(r"_s\d+$", "", c["model_id"])

    strata = {
        "SAME_CONFIG_INDEPENDENT_SEEDS": [],  # the honest floor
        "within_cell": [],  # shares proposer context + elite lineage: NOT the floor
        "rep_sibling": [],
        "unrelated_cell": [],
        "ar195_vs_cx181": [],
        "ar195_vs_evoloop": [],
        "ar195_vs_c1": [],
        "cx181_internal": [],
        "cx181_vs_legnet": [],
        "legnet_seed_pair": [],
    }
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            si, sj = pool[i]["source"], pool[j]["source"]
            ci, cj = pool[i]["cell"], pool[j]["cell"]
            mi, mj = pool[i]["model_id"].lower(), pool[j]["model_id"].lower()
            v = float(C[i, j])
            # same configuration, different independent seed -- the floor every diversity
            # claim must clear. c1 (8 archs x 3 seeds) and cx181 (5 archs x 2 seeds) both have it.
            if si == sj and si in ("c1", "cx181") and arch_key(pool[i]) == arch_key(pool[j]):
                strata["SAME_CONFIG_INDEPENDENT_SEEDS"].append(v)
                if "legnet" in mi:
                    strata["legnet_seed_pair"].append(v)
                continue
            if si == "cx181" and sj == "cx181":
                strata["cx181_internal"].append(v)
                if ("legnet" in mi) != ("legnet" in mj):
                    strata["cx181_vs_legnet"].append(v)
            elif {si, sj} == {"ar195", "cx181"}:
                strata["ar195_vs_cx181"].append(v)
            elif {si, sj} == {"ar195", "evoloop"}:
                strata["ar195_vs_evoloop"].append(v)
            elif {si, sj} == {"ar195", "c1"}:
                strata["ar195_vs_c1"].append(v)
            elif si == "ar195" and sj == "ar195":
                if ci == cj:
                    strata["within_cell"].append(v)
                elif base_cell(ci) == base_cell(cj):
                    strata["rep_sibling"].append(v)
                else:
                    strata["unrelated_cell"].append(v)
    res["residual_corr_strata"] = {
        k: dict(
            n=len(v),
            mean=float(np.mean(v)) if v else None,
            p10=float(np.percentile(v, 10)) if v else None,
            p90=float(np.percentile(v, 90)) if v else None,
        )
        for k, v in strata.items()
    }
    print("[residual corr on val]")
    for k, s in res["residual_corr_strata"].items():
        if s["n"]:
            print(
                f"   {k:20s} n={s['n']:6d} mean={s['mean']:.4f}  p10={s['p10']:.4f} p90={s['p90']:.4f}"
            )

    # ---- single-member table, best first
    tbl = sorted(
        [
            dict(
                name=names[i],
                params=params[i],
                val_r=pool[i]["val_r_recomputed"],
                test_oracle_r=pool[i]["test_r_recomputed"],
                stop_reason=pool[i]["stop_reason"],
                truncated=pool[i]["truncated"],
                source=pool[i]["source"],
                train_time_sec=pool[i]["train_time_sec"],
                idea=pool[i]["idea"],
            )
            for i in range(len(pool))
        ],
        key=lambda r: -r["val_r"],
    )
    res["single_members_top30"] = tbl[:30]
    res["single_members_best_per_Mparam"] = sorted(
        [r for r in tbl if r["params"] > 0], key=lambda r: -(r["val_r"] / np.log10(r["params"]))
    )[:15]
    print("[top 10 single members by val r]")
    for r in tbl[:10]:
        print(
            f"   {r['val_r']:.4f} test={r['test_oracle_r']:.4f} {r['params'] / 1e6:7.2f}M "
            f"{str(r['stop_reason']):10s} {r['name'][:58]}"
        )

    # ---- replicate floor: independent runs of the SAME configuration
    # Only c1 and cx181 hold genuine replicates: the SAME architecture and recipe at a different
    # seed. An ar195 model_id repeated across `_rep` sibling cells is NOT a replicate -- the
    # proposer writes a different network at each index of each run, so pairing on the id
    # compares two different architectures and inflates the "seed noise" several-fold.
    reps = {}
    for i, c in enumerate(pool):
        if c["source"] in ("c1", "cx181"):
            reps.setdefault((c["source"], arch_key(c)), []).append(i)
    pairs = [
        (v[x], v[y])
        for v in reps.values()
        if len(v) >= 2
        for x in range(len(v))
        for y in range(x + 1, len(v))
    ]
    res["replicate_by_arch"] = {
        f"{k[0]}:{k[1]}": dict(
            n=len(v),
            val_r=[pool[i]["val_r_recomputed"] for i in v],
            sd=float(np.std([pool[i]["val_r_recomputed"] for i in v], ddof=1))
            if len(v) > 1
            else None,
        )
        for k, v in sorted(reps.items())
        if len(v) > 1
    }
    for k, v in res["replicate_by_arch"].items():
        print(f"   replicate {k:34s} n={v['n']} sd(val r)={v['sd']:.5f}")
    if pairs:
        d = [pool[i]["val_r_recomputed"] - pool[j]["val_r_recomputed"] for i, j in pairs]
        res["replicate_pair_val_r_sd"] = float(np.std(d) / np.sqrt(2))
        res["replicate_pair_val_r_absmean"] = float(np.mean(np.abs(d)))
        res["n_replicate_pairs"] = len(pairs)
        print(
            f"[replicates] {len(pairs)} same-config independent-seed pairs, "
            f"per-run sd of val r = {res['replicate_pair_val_r_sd']:.4f} "
            f"(mean |delta| {res['replicate_pair_val_r_absmean']:.4f})"
        )

    # ---- the frontier
    print("[greedy frontier, selection on validation only]")
    res["greedy_frontier"] = greedy_frontier(Pv, yv, Pt, yt, params, names, a.max_k)
    budgets = [0.5e6, 1e6, 2e6, 4e6, 8e6, 16e6, 32e6, 64e6, 128e6]
    print("[parameter-budget frontier]")
    res["budget_frontier"] = budget_frontier(Pv, yv, Pt, yt, params, names, budgets)

    # ---- controls: what you get without the loop, and without the outside members
    def subset_stack(mask, label):
        idx = [i for i in range(len(pool)) if mask(pool[i])]
        if len(idx) < 1:
            return None
        rows = greedy_frontier(
            Pv[:, idx],
            yv,
            Pt[:, idx],
            yt,
            [params[i] for i in idx],
            [names[i] for i in idx],
            min(a.max_k, len(idx)),
        )
        print(f"   -> {label}: best val={max(r['val_r'] for r in rows):.4f}")
        return rows

    print("[control: ar195 only]")
    res["ctrl_ar195_only"] = subset_stack(lambda c: c["source"] == "ar195", "ar195 only")
    print("[control: cx181 only (CAMEO architectures + tuned LegNet on our data)]")
    res["ctrl_cx181_only"] = subset_stack(lambda c: c["source"] == "cx181", "cx181 only")
    print("[control: LegNet seeds only]")
    res["ctrl_legnet_only"] = subset_stack(
        lambda c: "legnet" in c["model_id"].lower(), "legnet only"
    )
    print("[control: cheap only, <= 2M params]")
    res["ctrl_cheap_2M"] = subset_stack(lambda c: 0 < c["n_params"] <= 2_000_000, "<=2M")
    print("[control: no outside architectures -- our loop + our LegNet only]")
    res["ctrl_no_cameo"] = subset_stack(
        lambda c: c["source"] in ("ar195", "c1") or "legnet" in c["model_id"].lower(),
        "ours only (loop + LegNet)",
    )
    print("[control: CAMEO architectures excluded from cx181, everything else in]")
    res["ctrl_drop_cameo_only"] = subset_stack(
        lambda c: not (c["source"] == "cx181" and "legnet" not in c["model_id"].lower()),
        "all but CAMEO",
    )

    # ---- the other test views for the chosen ensembles (OOD etc.), read out not selected on
    # `lab` came out of lab_cache, which stores a plain dict -- not the NpzFile it was read from,
    # so it has .keys() and no .files. Getting this wrong threw away a completed 30-minute run
    # after every control had already printed, because the JSON is only written at the end.
    views = [k for k in lab if k.startswith("oracle_") or k == "test_oracle"]
    res["extra_views"] = {}
    best = max(res["budget_frontier"], key=lambda r: r["val_r"]) if res["budget_frontier"] else None
    for tag, rows in (("best_budget", [best] if best else []),):
        for r in rows:
            idx = [names.index(n) for n in r["members"]]
            w = np.array(r["weights"])
            out = {}
            for v in views:
                key = "test_pred" if v == "test_oracle" else "test_pred_" + v[len("oracle_") :]
                yy = np.asarray(lab[v], np.float64)
                acc = np.zeros(len(yy))
                ok = True
                for wi, i in zip(w, idx):
                    d = np.load(pool[i]["npz"])
                    if key not in d.files:
                        ok = False
                        break
                    pp = d[key]
                    pp = pp[:, pool[i]["col"]] if pp.ndim > 1 else pp
                    if len(pp) != len(yy):
                        ok = False
                        break
                    acc += wi * pp
                if ok:
                    out[v] = pear(acc, yy)
            res["extra_views"][tag] = out
            print(
                f"[{tag} on every oracle view] " + " ".join(f"{k}={v:.4f}" for k, v in out.items())
            )

    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(f"[done] wrote {a.out}")


if __name__ == "__main__":
    main()
