"""The human K562 landscape: how wide is it, and what menu of ensembles does it support (arm hb215)?

WHY a fourth human script and not a re-run of ea213. ea213 answered a yes/no question -- does
EvoLoop earn a seat beside the incumbent -- over three arms and 25 designs, and it answered it with
ONE recommendation. Two things changed. Five EvoLoop arms (41 designs) are now on disk, so the
"does the search add anything" question has 64% more evidence behind it. And the question asked of
the pool is different: the deliverable is a WIDE SELECTION at several cost points, not a winner.
A script that prints one recommended set cannot answer "what else is there, how much does it cost,
and is it actually a different model or the same one twice".

WHAT IS NEW HERE, AND WHY EACH PIECE IS NEEDED

1. A PERFORMANCE DISTRIBUTION instead of a top-25 table. "765 models" is not a landscape; the
   number that matters is how many clear a bar that is worth clearing, and from where. So the
   candidates are counted against a LADDER of validation bars (including the incumbent's weakest
   member, which is the bar a new member must clear to be worth adding) and cross-tabulated by
   source, parameter decade and training cost. A family contributing 300 models and 0 above the
   bar is not breadth.

2. CLUSTERING ON RESIDUAL CORRELATION, NOT ON FAMILY LABELS. CAMEO's nine architecture classes
   correlated 0.966-0.994: the label said nine families, the residuals said one. So the pool is
   agglomerated (average linkage, distance = 1 - residual r) and cut at the MEASURED replicate
   floor -- the residual correlation between two independent seeds of the same configuration.
   Two models that merge below that cut are, to a stack, one model run twice. The count of
   clusters surviving that cut IS the width of the landscape, and it is reported over the
   quality-floored subset because a decorrelated residual is also what an unconverged model looks
   like.

3. A MENU AT DECLARED COST POINTS. Every entry carries val r, test r against BOTH label sets
   (oracle and measured -- the 0.0418 offset is flat across 0.88-0.96 and must never be bridged
   with a constant), a bootstrap sd, a paired bootstrap against the incumbent on the SAME
   resamples, total parameters, total GPU-minutes, and how many of its members are truncated
   (a truncated run's recorded time is its CAP: a lower bound on what it would really cost).

4. THE OOD VIEW IS READ FOR EVERY MENU ENTRY, NEVER SELECTED ON. OOD is the one endpoint that
   rewarded capacity (0.7359 -> 0.7962 for a 64M nine-member set), so a menu that reports only
   in-distribution test r hides the one axis where the expensive options earn their cost.

WHAT IS CARRIED OVER UNCHANGED, because it was right: the Gram-matrix NNLS stacker, the paired
bootstrap, the two-validation-row-set guard (a stack fitted on one row set and read on the other
is void), and never reading a capacity number without `stop_reason` beside it.

Usage (one CPU job, ~60 min, no GPU):
    python scripts/analysis/hb215_human_landscape_dec30.py --out hb215.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls
from scipy.spatial.distance import squareform

K = os.environ.get("K", "/grid/koo/home/christen/nov25_extra")
D_PRIMARY = 300000
EVO_ARMS = ("arm1", "arm2", "arm3", "arm4", "arm5")
# The incumbent's third member, named exactly. endswith() silently collects all seven
# `*_w1x8_n2_d300000` cells and turns a 3-member reference into a 9-member one.
INCUMBENT_MID = ("w1x8_n2_d300000", "r01_arch_06")


def pear(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


class Stacker:
    """NNLS over column subsets via the Gram matrix.

    Forming A^T A once turns each subset fit from O(n k^2) into O(k^3), which is what makes a
    greedy frontier over 800 candidates on 29,449 rows minutes rather than hours. nnls on the
    Cholesky factor against solve(R^T, A^T y) is the SAME least-squares problem, not an
    approximation.
    """

    def __init__(self, P: np.ndarray, y: np.ndarray):
        self.A = np.concatenate([P, np.ones((len(y), 1))], 1)
        self.y = np.asarray(y, np.float64)
        self.G = self.A.T @ self.A
        self.c = self.A.T @ self.y
        self.n_cols = P.shape[1]

    def fit(self, idx) -> np.ndarray:
        j = list(idx) + [self.n_cols]
        G = self.G[np.ix_(j, j)]
        G = G + np.eye(len(j)) * (1e-12 * max(np.trace(G), 1.0))
        try:
            R = cholesky(G, lower=False)
        except np.linalg.LinAlgError:
            w, _ = nnls(self.A[:, j], self.y)
            return w
        z = solve_triangular(R.T, self.c[j], lower=True)
        w, _ = nnls(R, z)
        return w

    def val_r(self, idx) -> float:
        w = self.fit(idx)
        j = list(idx) + [self.n_cols]
        return pear(self.A[:, j] @ w, self.y)


def paired_boot(pa, pb, y, n=600, seed=0):
    """r(a) - r(b) on the SAME resamples: the shared row noise cancels, the spread is the delta's."""
    rng = np.random.default_rng(seed)
    i = np.arange(len(y))
    d = np.array(
        [
            pear(pa[s], y[s]) - pear(pb[s], y[s])
            for s in (rng.choice(i, len(i), True) for _ in range(n))
        ]
    )
    return dict(
        delta=float(pear(pa, y) - pear(pb, y)),
        sd=float(d.std()),
        ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        frac_positive=float((d > 0).mean()),
    )


def boot_sd(pred, y, n=600, seed=0) -> float:
    rng = np.random.default_rng(seed)
    i = np.arange(len(y))
    return float(
        np.std([pear(pred[s], y[s]) for s in (rng.choice(i, len(i), True) for _ in range(n))])
    )


def q(v, p):
    return float(np.nanpercentile(np.asarray(v, float), p)) if len(v) else None


# --------------------------------------------------------------------------- inventory


def load_pool(D: int, rowset: str = "major"):
    """Every candidate at one D that shares ONE validation row set, with predictions loaded.

    `rowset` picks WHICH set. Two exist at D=300k: the big one (the `sz_*`/`cp_chrtrain_*` cells
    carved their validation differently), and a stack fitted on one and read on the other is
    meaningless. The default is the larger group; `minor` runs the same readout over the smaller
    one, so the ~250 models that every recommendation has to exclude get a landscape of their own
    instead of disappearing from the inventory. The two results are NEVER compared number to
    number -- different validation rows means different r.
    """
    dirs = sorted(glob.glob(f"{K}/outputs/ar195/*_d{D}"))
    dirs += [f"{K}/outputs/cx181", f"{K}/outputs/c1_top8_tuned"]
    dirs += [f"{K}/outputs/evoloop_k562/{a}" for a in EVO_ARMS]

    groups, meta_by_dir = {}, {}
    for d in dirs:
        lp = f"{d}/labels.npz"
        if not os.path.isdir(d) or not os.path.exists(lp):
            continue
        L = {k: v for k, v in np.load(lp).items()}
        vl = L["val_labels"]
        vl = vl[:, 0] if vl.ndim > 1 else vl
        key = (len(vl), float(np.asarray(vl, np.float64).sum()))
        groups.setdefault(key, []).append(d)
        meta_by_dir[d] = L
    order = sorted(groups, key=lambda k: -len(groups[k]))
    main = order[0] if rowset == "major" else order[min(1, len(order) - 1)]
    kept_dirs = groups[main]
    dropped = {str(k): [Path(x).name for x in v] for k, v in groups.items() if k != main}

    lab = meta_by_dir[kept_dirs[0]]
    yv = np.asarray(
        lab["val_labels"][:, 0] if lab["val_labels"].ndim > 1 else lab["val_labels"], np.float64
    )
    yo = np.asarray(lab["test_oracle"], np.float64)
    yt = np.asarray(lab["test_true"], np.float64)

    srcmap = {"cx181": "cx181", "c1_top8_tuned": "c1"}
    srcmap.update({a: "evoloop" for a in EVO_ARMS})

    cands = []
    for d in sorted(kept_dirs):
        cell = Path(d).name
        src = srcmap.get(cell, "ar195")
        for mp in sorted(glob.glob(f"{d}/*_meta.json")):
            npzp = mp[: -len("_meta.json")] + ".npz"
            if not os.path.exists(npzp):
                continue
            try:
                m = json.load(open(mp))
                z = np.load(npzp)
            except Exception:
                continue
            if "val_pred" not in z.files or "test_pred" not in z.files:
                continue
            col = int(m.get("test_scored_column", 0) or 0)
            vp, tp = z["val_pred"], z["test_pred"]
            vp = vp[:, col] if vp.ndim > 1 else vp
            tp = tp[:, col] if tp.ndim > 1 else tp
            if len(vp) != len(yv) or len(tp) != len(yo):
                continue
            if not (np.isfinite(vp).all() and np.isfinite(tp).all()):
                continue
            mid = m.get("model_id", Path(mp).stem.replace("_meta", ""))
            cands.append(
                dict(
                    name=f"{src}:{cell}:{mid}",
                    src=src,
                    cell=cell,
                    mid=mid,
                    npz=npzp,
                    col=col,
                    params=int(m.get("n_params", 0) or 0),
                    train_min=round(float(m.get("train_time_sec", 0) or 0) / 60, 1),
                    stop=str(m.get("stop_reason", "unknown")),
                    trunc=m.get("truncated_by_time", None),
                    gpu_class=str(m.get("gpu_class", m.get("gpu", "")) or ""),
                    design=m.get("evoloop_design", None),
                    seed=m.get("seed", None),
                    idea=(m.get("idea") or m.get("cameo_name") or "")[:90],
                    vp=np.asarray(vp, np.float64),
                    tp=np.asarray(tp, np.float64),
                )
            )
    for c in cands:
        c["val_r"] = pear(c["vp"], yv)
        c["test_oracle_r"] = pear(c["tp"], yo)
        c["test_meas_r"] = pear(c["tp"], yt)
    # A model whose validation prediction has zero variance scores NaN. It is COUNTED below but
    # removed from every ranking: NaN sort keys break Python's ordering invariant, so one of them
    # in the list makes an unrelated filter change which members a "top 3" returns.
    degenerate = [c["name"] for c in cands if not np.isfinite(c["val_r"])]
    cands = [c for c in cands if np.isfinite(c["val_r"])]
    return cands, yv, yo, yt, dropped, lab, degenerate


def base_cell(cell: str) -> str:
    return re.sub(r"_rep\d+", "", cell)


def arch_key(c) -> str:
    return re.sub(r"_s\d+$", "", c["mid"])


# --------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="hb215.json")
    ap.add_argument("--D", type=int, default=D_PRIMARY)
    ap.add_argument("--max_k", type=int, default=16)
    ap.add_argument("--rowset", choices=("major", "minor"), default="major")
    a = ap.parse_args()

    cands, yv, yo, yt, dropped, lab, degenerate = load_pool(a.D, a.rowset)
    res = {
        "D": a.D,
        "rowset": a.rowset,
        "n_candidates": len(cands),
        "val_n": len(yv),
        "test_n": len(yo),
        "dropped_other_val_rowset": dropped,
        "n_degenerate_zero_variance_val_pred": len(degenerate),
        "degenerate_models": degenerate[:40],
        "oracle_views_available": sorted(k for k in lab if k.startswith("oracle_")),
    }
    if degenerate:
        print(f"[degenerate] {len(degenerate)} models have a constant validation prediction")
        print("   ", degenerate[:10])
    by_src = {}
    for c in cands:
        by_src.setdefault(c["src"], []).append(c)
    res["by_source"] = {k: len(v) for k, v in sorted(by_src.items())}
    print(f"[loaded] {len(cands)} candidates at D={a.D}; val n={len(yv)} test n={len(yo)}")
    print("[by source]", res["by_source"])
    print("[oracle views]", res["oracle_views_available"])
    if dropped:
        print("[dropped, different validation row set]", dropped)

    sr = {}
    for c in cands:
        sr[c["stop"]] = sr.get(c["stop"], 0) + 1
    n_trunc = sum(1 for c in cands if c["trunc"])
    res["stop_reason_counts"] = sr
    res["n_truncated"] = n_trunc
    res["n_truncation_unknown"] = sum(1 for c in cands if c["trunc"] is None)
    print(f"[stop_reason] {sr}")
    print(
        f"[truncation] {n_trunc}/{len(cands)} = {100 * n_trunc / len(cands):.0f}% truncated_by_time"
    )

    # ------------------------------------------------------------------ 1. the distribution
    lg = sorted([c for c in cands if "legnet_tuned" in c["mid"]], key=lambda c: -c["val_r"])
    incumbent_member = [
        c for c in cands if (c["cell"], c["mid"]) == INCUMBENT_MID and c["src"] == "ar195"
    ]
    if len(incumbent_member) != 1:
        print(f"[warn] incumbent member matched {len(incumbent_member)}, expected 1")
    inc_members = lg[:2] + incumbent_member
    if not inc_members:
        # the minor row set contains neither the tuned LegNets nor the incumbent's ar195 member,
        # so there is no incumbent to reference; its own best 3 stand in as the local reference
        # and the comparison is INTERNAL to this row set, never against the major set's numbers.
        inc_members = sorted(cands, key=lambda c: -c["val_r"])[:3]
        print("[note] no incumbent in this row set; using its own best 3 as the local reference")
    weakest_inc = min(m["val_r"] for m in inc_members) if inc_members else float("nan")
    res["incumbent_members"] = [
        dict(name=m["name"], val_r=m["val_r"], params=m["params"], train_min=m["train_min"])
        for m in inc_members
    ]
    res["incumbent_weakest_member_val_r"] = weakest_inc
    print(f"[incumbent] weakest member val r = {weakest_inc:.4f} (the bar a new member must clear)")

    V = np.array([c["val_r"] for c in cands], float)
    bars = sorted(
        {
            round(float(np.nanpercentile(V, 50)), 4),
            round(float(np.nanpercentile(V, 75)), 4),
            round(float(np.nanpercentile(V, 90)), 4),
            0.9500,
            0.9600,
            round(float(weakest_inc), 4),
            0.9650,
            round(float(max(c["val_r"] for c in cands)), 4),
        }
    )
    dist = []
    print(f"\n[performance distribution] n above each validation bar, by source")
    hdr = f"{'val_r bar':>10s} {'ALL':>5s} " + " ".join(f"{s:>9s}" for s in sorted(by_src))
    print(hdr)
    for b in bars:
        row = {"bar": b, "all": int((V >= b).sum())}
        for s in sorted(by_src):
            row[s] = int(sum(1 for c in by_src[s] if c["val_r"] >= b))
        dist.append(row)
        print(f"{b:10.4f} {row['all']:5d} " + " ".join(f"{row[s]:9d}" for s in sorted(by_src)))
    res["distribution_ladder"] = dist
    res["distribution_ladder_note"] = (
        f"the {weakest_inc:.4f} row is the incumbent's weakest member: a candidate below it is "
        "not an upgrade to the incumbent however decorrelated it is"
    )

    res["per_source_summary"] = {}
    print("\n[per source] val r quantiles, parameters, cost, truncation")
    print(
        f"{'source':10s} {'n':>5s} {'p50':>7s} {'p90':>7s} {'max':>7s} {'maxOracle':>10s} "
        f"{'medParM':>8s} {'medMin':>7s} {'%trunc':>7s}"
    )
    for s, v in sorted(by_src.items()):
        vr = [c["val_r"] for c in v]
        d = dict(
            n=len(v),
            val_p50=q(vr, 50),
            val_p90=q(vr, 90),
            val_max=float(np.nanmax(vr)),
            best_test_oracle_r=max(v, key=lambda c: c["val_r"])["test_oracle_r"],
            best_test_meas_r=max(v, key=lambda c: c["val_r"])["test_meas_r"],
            median_params=float(np.median([c["params"] for c in v])),
            median_train_min=float(np.median([c["train_min"] for c in v])),
            total_train_min=round(sum(c["train_min"] for c in v), 1),
            frac_truncated=float(np.mean([1.0 if c["trunc"] else 0.0 for c in v])),
            n_above_incumbent_weakest=int(sum(1 for c in v if c["val_r"] >= weakest_inc)),
        )
        res["per_source_summary"][s] = d
        print(
            f"{s:10s} {d['n']:5d} {d['val_p50']:7.4f} {d['val_p90']:7.4f} {d['val_max']:7.4f} "
            f"{d['best_test_oracle_r']:10.4f} {d['median_params'] / 1e6:8.2f} "
            f"{d['median_train_min']:7.1f} {100 * d['frac_truncated']:7.0f}"
        )

    # capacity, read only with stop_reason beside it
    P = np.array([c["params"] for c in cands], float)
    T = np.array([1.0 if c["trunc"] else 0.0 for c in cands])
    conv = [i for i, c in enumerate(cands) if c["trunc"] is False]
    res["capacity"] = dict(
        corr_params_val_all=pear(P, V),
        corr_params_truncated_all=pear(P, T),
        n_never_truncated=len(conv),
        corr_params_val_converged=pear(P[conv], V[conv]) if len(conv) > 3 else None,
    )
    print(f"[capacity] {res['capacity']}")

    # cost structure: best achievable val r inside parameter and GPU-minute decades
    def bucket_table(key, edges, label):
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            v = [c for c in cands if lo <= c[key] < hi]
            if not v:
                continue
            b = max(v, key=lambda c: c["val_r"])
            rows.append(
                dict(
                    lo=lo,
                    hi=hi,
                    n=len(v),
                    best_val_r=b["val_r"],
                    best_test_oracle_r=b["test_oracle_r"],
                    best_name=b["name"],
                    frac_truncated=float(np.mean([1.0 if c["trunc"] else 0.0 for c in v])),
                )
            )
        print(f"\n[best single model inside each {label} band]")
        for r in rows:
            print(
                f"   [{r['lo']:>9.4g},{r['hi']:>9.4g}) n={r['n']:4d} best val={r['best_val_r']:.4f} "
                f"oracle={r['best_test_oracle_r']:.4f} trunc={100 * r['frac_truncated']:3.0f}%  {r['best_name'][:52]}"
            )
        return rows

    res["best_by_param_band"] = bucket_table(
        "params", [0, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8, 1e12], "parameter"
    )
    res["best_by_cost_band"] = bucket_table(
        "train_min", [0, 15, 30, 60, 120, 240, 480, 1e9], "GPU-minute"
    )

    # ------------------------------------------------------------------ 2. diversity structure
    Pv = np.stack([c["vp"] for c in cands], 1)
    Rv = Pv - yv[:, None]
    Rv = (Rv - Rv.mean(0)) / (Rv.std(0) + 1e-12)
    C = (Rv.T @ Rv) / len(yv)

    def strata_over(sel):
        s = {
            k: []
            for k in (
                "SAME_CONFIG_INDEPENDENT_SEEDS",
                "SAME_DESIGN_CROSS_ARM_same_seed",
                "within_cell",
                "rep_sibling",
                "unrelated_cell",
                "evoloop_internal_diff_design",
                "evoloop_cross_arm_diff_design",
                "ar195_vs_evoloop",
                "legnet_vs_evoloop",
                "legnet_vs_ar195",
                "cameo_vs_cameo",
            )
        }
        for ii in range(len(sel)):
            for jj in range(ii + 1, len(sel)):
                i, j = sel[ii], sel[jj]
                ci, cj = cands[i], cands[j]
                v = float(C[i, j])
                lgi = "legnet" in ci["mid"].lower()
                lgj = "legnet" in cj["mid"].lower()
                if (
                    ci["src"] == cj["src"]
                    and ci["src"] in ("c1", "cx181")
                    and arch_key(ci) == arch_key(cj)
                ):
                    s["SAME_CONFIG_INDEPENDENT_SEEDS"].append(v)
                    continue
                if (
                    ci["src"] == "evoloop"
                    and cj["src"] == "evoloop"
                    and ci["design"] is not None
                    and ci["design"] == cj["design"]
                    and ci["cell"] != cj["cell"]
                ):
                    s["SAME_DESIGN_CROSS_ARM_same_seed"].append(v)
                    continue
                if ci["src"] == "evoloop" and cj["src"] == "evoloop":
                    s["evoloop_internal_diff_design"].append(v)
                    if ci["cell"] != cj["cell"]:
                        s["evoloop_cross_arm_diff_design"].append(v)
                elif {ci["src"], cj["src"]} == {"ar195", "evoloop"}:
                    s["ar195_vs_evoloop"].append(v)
                elif ci["src"] == "ar195" and cj["src"] == "ar195":
                    if ci["cell"] == cj["cell"]:
                        s["within_cell"].append(v)
                    elif base_cell(ci["cell"]) == base_cell(cj["cell"]):
                        s["rep_sibling"].append(v)
                    else:
                        s["unrelated_cell"].append(v)
                elif ci["src"] == "cx181" and cj["src"] == "cx181" and not lgi and not lgj:
                    s["cameo_vs_cameo"].append(v)
                if lgi != lgj:
                    other = cj if lgi else ci
                    if other["src"] == "evoloop":
                        s["legnet_vs_evoloop"].append(v)
                    elif other["src"] == "ar195":
                        s["legnet_vs_ar195"].append(v)
        return {
            k: dict(
                n=len(v),
                mean=float(np.mean(v)) if v else None,
                p10=float(np.percentile(v, 10)) if v else None,
                p90=float(np.percentile(v, 90)) if v else None,
            )
            for k, v in s.items()
        }

    allsel = list(range(len(cands)))
    floor_q = float(np.nanpercentile(V, 75))
    qsel = [i for i in allsel if cands[i]["val_r"] >= floor_q]
    res["quality_floor_val_r"] = floor_q
    res["n_above_quality_floor"] = len(qsel)
    res["residual_corr_all"] = strata_over(allsel)
    res["residual_corr_quality_floored"] = strata_over(qsel)
    qsrc = {}
    for i in qsel:
        qsrc[cands[i]["src"]] = qsrc.get(cands[i]["src"], 0) + 1
    res["above_quality_floor_by_source"] = qsrc
    print(f"\n[quality floor] val r >= {floor_q:.4f} keeps {len(qsel)}/{len(cands)}; {qsrc}")
    print(f"{'stratum':40s} {'n(all)':>8s} {'mean':>8s} {'n(Q)':>7s} {'mean(Q)':>8s}")
    for k in res["residual_corr_all"]:
        x, qq = res["residual_corr_all"][k], res["residual_corr_quality_floored"][k]
        print(
            f"  {k:38s} {x['n']:8d} {('%.4f' % x['mean']) if x['mean'] is not None else '  --  ':>8s} "
            f"{qq['n']:7d} {('%.4f' % qq['mean']) if qq['mean'] is not None else '  --  ':>8s}"
        )

    rep_floor = res["residual_corr_all"]["SAME_CONFIG_INDEPENDENT_SEEDS"]["mean"]
    if rep_floor is None:
        # no same-config replicate pair in this row set: the floor is NOT invented from a
        # different stratum, it is reported absent and the cuts fall back to fixed values.
        print("\n[replicate residual floor] UNMEASURABLE here: no same-config replicate pair")
    else:
        print(
            f"\n[replicate residual floor] two independent seeds of ONE configuration correlate "
            f"{rep_floor:.4f}. Anything merging below that cut is, to a stack, the same model twice."
        )

    # ---- agglomerative clustering at the replicate floor, and at stricter cuts
    def cluster_report(sel, tag):
        if len(sel) < 3:
            return None
        sub = C[np.ix_(sel, sel)]
        sub = np.clip((sub + sub.T) / 2, -1, 1)
        Dm = 1.0 - sub
        np.fill_diagonal(Dm, 0.0)
        Dm[Dm < 0] = 0.0
        Z = linkage(squareform(Dm, checks=False), method="average")
        out = []
        cuts = [rep_floor, 0.85, 0.90, 0.95] if rep_floor is not None else [0.80, 0.85, 0.90, 0.95]
        for cut_r in cuts:
            labels = fcluster(Z, t=1.0 - cut_r, criterion="distance")
            nk = int(labels.max())
            comp = {}
            best = {}
            for li, i in zip(labels, sel):
                comp.setdefault(int(li), []).append(i)
            for li, members in comp.items():
                b = max(members, key=lambda i: cands[i]["val_r"])
                best[int(li)] = dict(
                    n=len(members),
                    best_name=cands[b]["name"],
                    best_val_r=cands[b]["val_r"],
                    best_params=cands[b]["params"],
                    sources=sorted({cands[i]["src"] for i in members}),
                )
            big = sorted(best.items(), key=lambda kv: -kv[1]["n"])[:8]
            out.append(
                dict(
                    cut_residual_r=float(cut_r),
                    n_clusters=nk,
                    n_singletons=int(sum(1 for v in best.values() if v["n"] == 1)),
                    largest=[dict(cluster=k2, **v) for k2, v in big],
                )
            )
            print(
                f"   [{tag}] merge below residual r={cut_r:.4f} -> {nk} clusters "
                f"({sum(1 for v in best.values() if v['n'] == 1)} singletons) over {len(sel)} models"
            )
        return out

    print("\n[diversity structure] average-linkage on 1 - residual r")
    res["clusters_all"] = cluster_report(allsel, "all")
    res["clusters_quality_floored"] = cluster_report(qsel, "Q")

    # the width that actually matters: distinct clusters among models above the incumbent's bar
    hi = [i for i in allsel if cands[i]["val_r"] >= weakest_inc]
    res["n_above_incumbent_bar"] = len(hi)
    res["clusters_above_incumbent_bar"] = cluster_report(hi, "above-incumbent")
    if hi:
        srcs = {}
        for i in hi:
            srcs[cands[i]["src"]] = srcs.get(cands[i]["src"], 0) + 1
        res["above_incumbent_bar_by_source"] = srcs
        print(f"   models at/above the incumbent's weakest member: {len(hi)} -> {srcs}")

    # ------------------------------------------------------------------ 3. the EvoLoop question
    evo = [c for c in cands if c["src"] == "evoloop"]
    res["evoloop_arms"] = {}
    print(f"\n[EvoLoop: {len(evo)} designs over {len({c['cell'] for c in evo})} arms]")
    for arm in EVO_ARMS:
        v = [c for c in cands if c["cell"] == arm]
        if not v:
            continue
        b = max(v, key=lambda c: c["val_r"])
        d = dict(
            n=len(v),
            best_name=b["name"],
            best_design=b["design"],
            best_val_r=b["val_r"],
            best_test_oracle_r=b["test_oracle_r"],
            best_params=b["params"],
            median_val_r=float(np.median([c["val_r"] for c in v])),
            n_above_incumbent_weakest=int(sum(1 for c in v if c["val_r"] >= weakest_inc)),
            n_above_quality_floor=int(sum(1 for c in v if c["val_r"] >= floor_q)),
            total_train_min=round(sum(c["train_min"] for c in v), 1),
            gpu_classes=sorted({c["gpu_class"] for c in v}),
        )
        res["evoloop_arms"][arm] = d
        print(
            f"   {arm}: n={d['n']} best val={d['best_val_r']:.4f} ({d['best_params'] / 1e6:.2f}M) "
            f"median={d['median_val_r']:.4f} above-incumbent-bar={d['n_above_incumbent_weakest']} "
            f"cost={d['total_train_min']:.0f}min {d['gpu_classes']}"
        )
    res["evoloop_total_train_min"] = round(sum(c["train_min"] for c in evo), 1)
    res["evoloop_n_above_incumbent_bar"] = int(sum(1 for c in evo if c["val_r"] >= weakest_inc))
    res["evoloop_n_above_quality_floor"] = int(sum(1 for c in evo if c["val_r"] >= floor_q))
    print(
        f"   ALL FIVE ARMS: {len(evo)} designs, {res['evoloop_total_train_min']:.0f} GPU-min, "
        f"{res['evoloop_n_above_incumbent_bar']} at/above the incumbent's weakest member, "
        f"{res['evoloop_n_above_quality_floor']} above the pool's 75th-percentile quality floor"
    )

    # ------------------------------------------------------------------ 4. the menu
    fitter = Stacker(Pv, yv)
    Pt = np.stack([c["tp"] for c in cands], 1)
    idx_of = {c["name"]: i for i, c in enumerate(cands)}
    sets = {}

    def pick(pred, n, exclude=()):
        pool = sorted([c for c in cands if pred(c)], key=lambda c: -c["val_r"])
        out, seen = [], set()
        for c in pool:
            if c["name"] in exclude:
                continue
            k = (c["cell"], c["mid"].rsplit("_", 1)[0])
            if k in seen:
                continue
            seen.add(k)
            out.append(c)
            if len(out) == n:
                break
        return out

    def score(tag, members, quiet=False):
        if not members:
            return None
        idx = [idx_of[m["name"]] for m in members]
        w = fitter.fit(idx)
        pv = Pv[:, idx] @ w[:-1] + w[-1]
        pt = Pt[:, idx] @ w[:-1] + w[-1]
        r = dict(
            tag=tag,
            k=len(members),
            total_params=int(sum(m["params"] for m in members)),
            total_train_min=round(sum(m["train_min"] for m in members), 1),
            n_truncated=sum(1 for m in members if m["trunc"]),
            val_r=pear(pv, yv),
            test_oracle_r=pear(pt, yo),
            test_oracle_sd=boot_sd(pt, yo),
            test_meas_r=pear(pt, yt),
            test_meas_sd=boot_sd(pt, yt),
            n_zero_weight=int(sum(1 for x in w[:-1] if x <= 1e-9)),
            weights=[float(x) for x in w[:-1]],
            members=[m["name"] for m in members],
            member_sources=[m["src"] for m in members],
            member_params=[m["params"] for m in members],
            member_train_min=[m["train_min"] for m in members],
            member_stop=[m["stop"] for m in members],
        )
        r["_pt"] = pt
        sets[tag] = r
        if not quiet:
            print(
                f"[{tag:44s}] k={r['k']:2d} {r['total_params'] / 1e6:7.2f}M {r['total_train_min']:7.0f}min "
                f"val={r['val_r']:.4f} oracle={r['test_oracle_r']:.4f}+-{r['test_oracle_sd']:.4f} "
                f"meas={r['test_meas_r']:.4f} w0={r['n_zero_weight']} trunc={r['n_truncated']}"
            )
        return r

    print("\n[named candidate sets]")
    score("A1 single tuned LegNet", lg[:1])
    score("A2 2x tuned LegNet seeds", lg[:2])
    inc = score("A3 INCUMBENT 2xLegNet+ar195", inc_members)
    ref_pred = inc["_pt"] if inc else None
    hrnet = [c for c in cands if c["mid"].startswith("cx181_hrnet_10m")]
    hrnet = sorted(hrnet, key=lambda c: -c["val_r"])
    score("A4 INCUMBENT + hrnet_10m", inc_members + hrnet[:1])
    score("A5 INCUMBENT + 2x hrnet_10m seeds", inc_members + hrnet[:2])
    score("B1 best single any source", pick(lambda c: True, 1))
    score("B2 best 3 ar195 <=3M", pick(lambda c: c["src"] == "ar195" and c["params"] <= 3e6, 3))
    score("B3 best 3 any source", pick(lambda c: True, 3))
    score("B4 best 5 any source", pick(lambda c: True, 5))
    score("B5 best 8 any source", pick(lambda c: True, 8))
    score("C1 all CAMEO (cx181)", [c for c in cands if c["src"] == "cx181"])
    score("C2 best EvoLoop single", pick(lambda c: c["src"] == "evoloop", 1))
    score(
        "C3 one per EvoLoop arm (5)",
        [
            max([c for c in evo if c["cell"] == arm], key=lambda c: c["val_r"])
            for arm in EVO_ARMS
            if any(c["cell"] == arm for c in evo)
        ],
    )
    score("C4 all 41 EvoLoop", evo)
    score("C5 INCUMBENT + best EvoLoop", inc_members + pick(lambda c: c["src"] == "evoloop", 1))
    score(
        "C6 INCUMBENT + 5 EvoLoop (1/arm)",
        inc_members
        + [
            max([c for c in evo if c["cell"] == arm], key=lambda c: c["val_r"])
            for arm in EVO_ARMS
            if any(c["cell"] == arm for c in evo)
        ],
    )
    # one member per residual cluster above the quality floor: the maximally-distinct set the
    # landscape actually supports, rather than one member per family NAME
    if res["clusters_quality_floored"]:
        sub = C[np.ix_(qsel, qsel)]
        sub = np.clip((sub + sub.T) / 2, -1, 1)
        Dm = 1.0 - sub
        np.fill_diagonal(Dm, 0.0)
        Dm[Dm < 0] = 0.0
        Z = linkage(squareform(Dm, checks=False), method="average")
        for cut_r in [x for x in (rep_floor, 0.90) if x is not None]:
            labels = fcluster(Z, t=1.0 - cut_r, criterion="distance")
            byc = {}
            for li, i in zip(labels, qsel):
                byc.setdefault(int(li), []).append(i)
            reps = [max(v, key=lambda i: cands[i]["val_r"]) for v in byc.values()]
            reps = sorted(reps, key=lambda i: -cands[i]["val_r"])[: a.max_k]
            score(f"D one/cluster cut_r={cut_r:.3f} k<={a.max_k}", [cands[i] for i in reps])

    # ---- frontiers in both cost units
    def budget_frontier(budgets, cost_of, tag):
        out = []
        for B in budgets:
            chosen, tot, prev = [], 0.0, -2.0
            rem = [i for i in range(len(cands)) if cost_of(cands[i]) <= B]
            while True:
                bestj, bestv = None, -2.0
                for j in rem:
                    if tot + cost_of(cands[j]) > B:
                        continue
                    v = fitter.val_r(chosen + [j])
                    if v > bestv:
                        bestj, bestv = j, v
                if bestj is None or (chosen and bestv <= prev + 1e-5):
                    break
                chosen.append(bestj)
                tot += cost_of(cands[bestj])
                rem.remove(bestj)
                prev = bestv
                if len(chosen) >= a.max_k:
                    break
            if not chosen:
                continue
            r = score(f"{tag} {B:g}", [cands[j] for j in chosen])
            r["budget"], r["used"] = float(B), float(tot)
            out.append(r)
        return out

    print("\n[frontier: total parameter budget]")
    res["frontier_params"] = budget_frontier(
        [1e6, 2e6, 4e6, 8e6, 16e6, 32e6, 64e6], lambda c: c["params"], "PARAM"
    )
    print("[frontier: total GPU-minute budget] (a truncated run's time is its CAP, a lower bound)")
    res["frontier_gpumin"] = budget_frontier(
        [30, 60, 120, 240, 480, 960, 1920], lambda c: max(c["train_min"], 0.1), "GPUMIN"
    )

    # ---- every set against the incumbent on the SAME resamples
    res["vs_incumbent"] = {}
    if ref_pred is not None:
        print("\n[paired bootstrap vs the incumbent, test ORACLE r]")
        for tag, r in sets.items():
            if tag == inc["tag"]:
                continue
            pb = paired_boot(r["_pt"], ref_pred, yo)
            pbm = paired_boot(r["_pt"], ref_pred, yt)
            res["vs_incumbent"][tag] = dict(oracle=pb, measured=pbm)
            verdict = "REAL" if abs(pb["delta"]) > 2 * pb["sd"] else "noise"
            print(
                f"   {tag:46s} d_oracle={pb['delta']:+.4f}+-{pb['sd']:.4f} "
                f"d_meas={pbm['delta']:+.4f}+-{pbm['sd']:.4f} P(>0)={pb['frac_positive']:.2f} {verdict}"
            )

    # ---- every menu entry on every other oracle view: read out, never selected on
    views = sorted(k for k in lab if k.startswith("oracle_"))
    res["extra_views"] = {}
    print("\n[other oracle views for every candidate set] (read out, never selected on)")
    for tag, r in sets.items():
        idx = [idx_of[n] for n in r["members"]]
        w = np.array(r["weights"])
        out = {}
        for v in views:
            yy = np.asarray(lab[v], np.float64)
            key = "test_pred_" + v[len("oracle_") :]
            acc, ok = np.zeros(len(yy)), True
            for wi, i in zip(w, idx):
                z = np.load(cands[i]["npz"])
                if key not in z.files:
                    ok = False
                    break
                pp = z[key]
                pp = pp[:, cands[i]["col"]] if pp.ndim > 1 else pp
                if len(pp) != len(yy):
                    ok = False
                    break
                acc += wi * pp
            # the intercept is deliberately not added: Pearson r is shift-invariant, and an
            # intercept fitted on validation rows does not transfer to a different row set.
            if ok:
                out[v] = pear(acc, yy)
        res["extra_views"][tag] = out
        if out:
            print(f"   {tag:46s} " + " ".join(f"{k[7:]}={v:.4f}" for k, v in sorted(out.items())))

    for r in sets.values():
        r.pop("_pt", None)
    res["sets"] = sets
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(f"\n[done] wrote {a.out}")


if __name__ == "__main__":
    main()
