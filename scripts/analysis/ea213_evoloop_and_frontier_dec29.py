"""Does EvoLoop earn a seat beside LegNet and the loop's best, and what does the frontier cost (arm ea213)?

WHY a third human script rather than a re-run of ea210/ea212. Those two were built when
`outputs/evoloop_k562` held ONE arm, and they hard-code `arm1` in their source lists. Three arms
now exist (8 + 9 + 8 = 25 designs) on the same corpus, trainer, input standard and 29,449-row
chr19/21/X validation as ar195, so they are poolable as three more cells -- and the standing human
recommendation (2x tuned LegNet + one 2.95M ar195 member) was chosen before any of them were on
disk. The question this script answers is the one CAMEO already failed: does a new family of
candidates move the recommendation by more than the noise, or does it just add parameters?

WHY THE FLOOR IS MEASURED THREE WAYS HERE. A diversity claim is only as good as the baseline it is
compared against, and this repo has already published a false positive by comparing against the
wrong one: two models from the SAME ar195 cell share a proposer context and an elite lineage, and
their residuals correlate about +0.023 above two independent runs of the same configuration. So
three strata are reported, never one:

  * SAME_CONFIG_INDEPENDENT_SEEDS -- c1/cx181, same architecture and recipe at a different seed.
    THE floor. Every "this member is complementary" claim must clear it.
  * SAME_DESIGN_CROSS_ARM -- the EvoLoop seed design R1 is byte-identical across arm1/2/3, same
    seed and same train_config, so these pairs isolate pure run-to-run nondeterminism. It is a
    LOWER bound on the floor, not the floor, and is labelled as such.
  * within_cell / rep_sibling / unrelated_cell -- the ar195 strata, kept so the +0.023 inflation
    stays visible rather than being asserted from memory.

WHY A QUALITY FLOOR COMES FIRST. A low residual correlation is also what an unconverged model looks
like: large unstructured error decorrelates from everything. A decorrelation gate tested here
earlier selected AGAINST quality (kept-member residual r 0.808 against 0.798 over all candidates).
So every residual-correlation table is printed twice, once over all candidates and once over the
quality-floored subset, and the floor is a VALIDATION threshold, never a diversity threshold.

WHY PAIRED BOOTSTRAP AND NOT TWO POINT ESTIMATES. Seed sigma for a fixed configuration at D=300k
is 0.0006 val / 0.0014 test, and bootstrap sigma on test r is 0.0010-0.0014, so a 0.001 difference
between two ensembles is nothing. Every candidate ensemble is therefore compared with the INCUMBENT
on the SAME bootstrap resamples, which removes the shared row noise and is the only way to say
whether a delta is real.

WHY CAPACITY IS NEVER READ WITHOUT `stop_reason`. 56% of ar195 is `truncated_by_time` and
corr(params, truncated) = +0.44 while corr(params, val_r) is ~0. Big models here are
disproportionately UNFINISHED, not worse, so every capacity figure is recomputed inside the
converged subset and `unknown` is counted as a value rather than dropped.

WHY COST IS GPU-MINUTES AS WELL AS PARAMETERS. Students are retrained on every candidate corpus,
so wall-clock per member is what multiplies. Parameters mispredict it badly, and a truncated run's
recorded time is its CAP -- a lower bound -- so stop_reason is carried next to every cost.

Usage (one CPU job, ~40 min, no GPU):
    python scripts/analysis/ea213_evoloop_and_frontier_dec29.py --out ea213.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls

K = os.environ.get("K", "/grid/koo/home/christen/nov25_extra")
D_PRIMARY = 300000


def pear(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


class Stacker:
    """NNLS over column subsets, via the Gram matrix.

    WHY the Gram and not nnls(A, y) directly: the frontier fits tens of thousands of candidate
    subsets on 29,449 validation rows. Forming A^T A once turns each fit from O(n k^2) into
    O(k^3) and makes the whole sweep minutes instead of hours. `nnls` on the Cholesky factor R of
    the Gram, against solve(R^T, A^T y), is the SAME least-squares problem, not an approximation.
    """

    def __init__(self, P: np.ndarray, y: np.ndarray):
        A = np.concatenate([P, np.ones((len(y), 1))], 1)
        self.A = A
        self.y = np.asarray(y, np.float64)
        self.G = A.T @ A
        self.c = A.T @ self.y
        self.n_cols = P.shape[1]

    def fit(self, idx) -> np.ndarray:
        """Weights for columns `idx` plus the intercept (returned last)."""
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
    """r(a) - r(b) on the SAME resamples. Shared row noise cancels; the spread is the delta's."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    d = []
    for _ in range(n):
        s = rng.choice(idx, len(idx), True)
        d.append(pear(pa[s], y[s]) - pear(pb[s], y[s]))
    d = np.asarray(d)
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


# --------------------------------------------------------------------------- inventory


def load_pool(D: int):
    """Every candidate at one D that shares ONE validation row set, with predictions loaded.

    Two ar195 validation sets exist (the `sz_*` cells carved theirs differently). A stack fitted
    on one and read on the other is meaningless, so the pool keeps the largest group by exact
    array comparison and reports what it dropped instead of silently mixing them.
    """
    dirs = sorted(glob.glob(f"{K}/outputs/ar195/*_d{D}"))
    dirs += [f"{K}/outputs/cx181", f"{K}/outputs/c1_top8_tuned"]
    dirs += [f"{K}/outputs/evoloop_k562/{a}" for a in ("arm1", "arm2", "arm3")]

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
    main = max(groups, key=lambda k: len(groups[k]))
    kept_dirs = groups[main]
    dropped = {str(k): [Path(x).name for x in v] for k, v in groups.items() if k != main}

    lab = meta_by_dir[kept_dirs[0]]
    yv = np.asarray(
        lab["val_labels"][:, 0] if lab["val_labels"].ndim > 1 else lab["val_labels"], np.float64
    )
    yo = np.asarray(lab["test_oracle"], np.float64)
    yt = np.asarray(lab["test_true"], np.float64)

    cands = []
    for d in sorted(kept_dirs):
        cell = Path(d).name
        src = {
            "cx181": "cx181",
            "c1_top8_tuned": "c1",
            "arm1": "evoloop",
            "arm2": "evoloop",
            "arm3": "evoloop",
        }.get(cell, "ar195")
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
                    gpu_class=m.get("gpu_class", m.get("gpu", "")),
                    design=m.get("evoloop_design", None),
                    seed=m.get("seed", None),
                    idea=(m.get("idea") or m.get("cameo_name") or "")[:80],
                    vp=np.asarray(vp, np.float64),
                    tp=np.asarray(tp, np.float64),
                )
            )
    for c in cands:
        c["val_r"] = pear(c["vp"], yv)
        c["test_oracle_r"] = pear(c["tp"], yo)
        c["test_meas_r"] = pear(c["tp"], yt)
    return cands, yv, yo, yt, dropped, lab


def base_cell(cell: str) -> str:
    return re.sub(r"_rep\d+", "", cell)


def arch_key(c) -> str:
    """c1/cx181 model ids are <arch>_s<seed>; strip the seed so a replicate set shares a key."""
    return re.sub(r"_s\d+$", "", c["mid"])


# --------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ea213.json")
    ap.add_argument("--D", type=int, default=D_PRIMARY)
    ap.add_argument("--max_k", type=int, default=16)
    a = ap.parse_args()

    cands, yv, yo, yt, dropped, lab = load_pool(a.D)
    res = {
        "D": a.D,
        "n_candidates": len(cands),
        "val_n": len(yv),
        "test_n": len(yo),
        "dropped_other_val_rowset": dropped,
    }
    by_src = {}
    for c in cands:
        by_src.setdefault(c["src"], []).append(c)
    res["by_source"] = {k: len(v) for k, v in sorted(by_src.items())}
    print(f"[loaded] {len(cands)} candidates at D={a.D}; val n={len(yv)} test n={len(yo)}")
    print("[by source]", res["by_source"])
    if dropped:
        print("[dropped, different validation row set]", dropped)

    sr = {}
    for c in cands:
        sr[c["stop"]] = sr.get(c["stop"], 0) + 1
    res["stop_reason_counts"] = sr
    n_trunc = sum(1 for c in cands if c["trunc"])
    n_unknown = sum(1 for c in cands if c["trunc"] is None)
    res["n_truncated"] = n_trunc
    res["n_truncation_unknown"] = n_unknown
    print(f"[stop_reason] {sr}")
    print(
        f"[truncation] {n_trunc}/{len(cands)} = {100 * n_trunc / len(cands):.0f}% truncated_by_time; "
        f"{n_unknown} have no truncation stamp (counted, not dropped)"
    )

    P = np.array([c["params"] for c in cands], float)
    V = np.array([c["val_r"] for c in cands], float)
    T = np.array([1.0 if c["trunc"] else 0.0 for c in cands])
    conv = [i for i, c in enumerate(cands) if c["trunc"] is False]
    res["capacity"] = dict(
        corr_params_val_all=pear(P, V),
        corr_params_truncated_all=pear(P, T),
        n_never_truncated=len(conv),
        corr_params_val_converged=pear(P[conv], V[conv]) if len(conv) > 3 else None,
    )
    print(f"[capacity] {res['capacity']}")

    # ---- residual correlation, stratified, with and without a quality floor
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
    # The quality floor is a VALIDATION threshold, set from the distribution and never from
    # diversity. Anything that cannot stack is not interesting however decorrelated it is.
    floor = float(np.nanpercentile(V, 75))
    qsel = [i for i in allsel if cands[i]["val_r"] >= floor]
    res["quality_floor_val_r"] = floor
    res["n_above_quality_floor"] = len(qsel)
    res["residual_corr_all"] = strata_over(allsel)
    res["residual_corr_quality_floored"] = strata_over(qsel)
    qsrc = {}
    for i in qsel:
        qsrc[cands[i]["src"]] = qsrc.get(cands[i]["src"], 0) + 1
    res["above_quality_floor_by_source"] = qsrc
    print(f"[quality floor] val r >= {floor:.4f} keeps {len(qsel)}/{len(cands)}; by source {qsrc}")
    print(
        "   (a source with zero survivors has no diversity claim to make: a decorrelated "
        "residual from a model that cannot stack is the unconverged-model signature)"
    )
    print(f"{'stratum':38s} {'n(all)':>8s} {'mean(all)':>10s} {'n(Q)':>7s} {'mean(Q)':>9s}")
    for k in res["residual_corr_all"]:
        x, q = res["residual_corr_all"][k], res["residual_corr_quality_floored"][k]
        print(
            f"  {k:36s} {x['n']:8d} "
            f"{('%.4f' % x['mean']) if x['mean'] is not None else '  --  ':>10s} "
            f"{q['n']:7d} {('%.4f' % q['mean']) if q['mean'] is not None else '  --  ':>9s}"
        )

    # ---- single-member tables
    tbl = sorted(cands, key=lambda c: -c["val_r"])
    res["top_single_members"] = [
        dict(
            name=c["name"],
            params=c["params"],
            train_min=c["train_min"],
            val_r=c["val_r"],
            test_oracle_r=c["test_oracle_r"],
            test_meas_r=c["test_meas_r"],
            stop=c["stop"],
        )
        for c in tbl[:25]
    ]
    print("[top 12 single members by val r]")
    for c in tbl[:12]:
        print(
            f"   val={c['val_r']:.4f} oracle={c['test_oracle_r']:.4f} "
            f"{c['params'] / 1e6:7.2f}M {c['train_min']:6.0f}min {c['stop']:12s} {c['name'][:60]}"
        )
    res["best_per_source"] = {
        s: dict(
            name=max(v, key=lambda c: c["val_r"])["name"],
            val_r=max(v, key=lambda c: c["val_r"])["val_r"],
            test_oracle_r=max(v, key=lambda c: c["val_r"])["test_oracle_r"],
            params=max(v, key=lambda c: c["val_r"])["params"],
        )
        for s, v in by_src.items()
    }
    print("[best per source]")
    for s, v in sorted(res["best_per_source"].items()):
        print(
            f"   {s:9s} val={v['val_r']:.4f} oracle={v['test_oracle_r']:.4f} {v['params'] / 1e6:6.2f}M {v['name'][:56]}"
        )

    # ---- the evoloop arms, per arm
    res["evoloop_arms"] = {}
    for arm in ("arm1", "arm2", "arm3"):
        v = [c for c in cands if c["cell"] == arm]
        if not v:
            continue
        b = max(v, key=lambda c: c["val_r"])
        res["evoloop_arms"][arm] = dict(
            n=len(v),
            best_name=b["name"],
            best_val_r=b["val_r"],
            best_test_oracle_r=b["test_oracle_r"],
            best_params=b["params"],
            median_val_r=float(np.median([c["val_r"] for c in v])),
            total_train_min=round(sum(c["train_min"] for c in v), 1),
        )
        print(
            f"   {arm}: n={len(v)} best val={b['val_r']:.4f} ({b['params'] / 1e6:.2f}M) median={np.median([c['val_r'] for c in v]):.4f}"
        )

    # ---- replicate floor on val r itself (not residuals)
    reps = {}
    for i, c in enumerate(cands):
        if c["src"] in ("c1", "cx181"):
            reps.setdefault((c["src"], arch_key(c)), []).append(i)
    pairs = [
        (v[x], v[y])
        for v in reps.values()
        if len(v) >= 2
        for x in range(len(v))
        for y in range(x + 1, len(v))
    ]
    if pairs:
        d = np.array([cands[i]["val_r"] - cands[j]["val_r"] for i, j in pairs])
        dt = np.array([cands[i]["test_oracle_r"] - cands[j]["test_oracle_r"] for i, j in pairs])
        res["replicate_floor"] = dict(
            n_pairs=len(pairs),
            val_r_seed_sd=float(d.std() / np.sqrt(2)),
            test_oracle_seed_sd=float(dt.std() / np.sqrt(2)),
        )
        print(f"[replicate floor] {res['replicate_floor']}")

    # ---- named ensembles, with the incumbent as the reference for every delta
    fitter = Stacker(Pv, yv)
    Pt = np.stack([c["tp"] for c in cands], 1)
    idx_of = {c["name"]: i for i, c in enumerate(cands)}

    def pick(pred, n, exclude_cells=()):
        """Top n by VALIDATION r; one per (cell, architecture family) to avoid lineage twins."""
        pool = sorted([c for c in cands if pred(c)], key=lambda c: -c["val_r"])
        out, seen = [], set()
        for c in pool:
            if c["cell"] in exclude_cells:
                continue
            k = (c["cell"], c["mid"].rsplit("_", 1)[0])
            if k in seen:
                continue
            seen.add(k)
            out.append(c)
            if len(out) == n:
                break
        return out

    sets, ref_pred = {}, None

    def score(tag, members):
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
            member_params=[m["params"] for m in members],
            member_train_min=[m["train_min"] for m in members],
            member_stop=[m["stop"] for m in members],
        )
        r["_pt"] = pt
        sets[tag] = r
        print(
            f"[{tag:40s}] k={r['k']:2d} {r['total_params'] / 1e6:6.2f}M {r['total_train_min']:6.0f}min "
            f"val={r['val_r']:.4f} oracle={r['test_oracle_r']:.4f}+-{r['test_oracle_sd']:.4f} "
            f"meas={r['test_meas_r']:.4f} w0={r['n_zero_weight']}"
        )
        return r

    lg = sorted([c for c in cands if "legnet_tuned" in c["mid"]], key=lambda c: -c["val_r"])
    evo = [c for c in cands if c["src"] == "evoloop"]
    ar_best3 = pick(lambda c: c["src"] == "ar195" and c["params"] <= 3e6, 1)
    # The incumbent's third member is named EXACTLY. Matching it with endswith() silently
    # collects all seven `*_w1x8_n2_d300000` cells as well, which turns a 3-member 5.59M
    # recommendation into a 9-member 31.9M one and makes every delta against it meaningless.
    INCUMBENT_MID = ("w1x8_n2_d300000", "r01_arch_06")
    incumbent_member = [
        c for c in cands if (c["cell"], c["mid"]) == INCUMBENT_MID and c["src"] == "ar195"
    ]
    if len(incumbent_member) != 1:
        print(f"[warn] incumbent member matched {len(incumbent_member)} candidates, expected 1")
    if not incumbent_member:
        incumbent_member = ar_best3
        print("[warn] literal incumbent member not found; using best ar195 <=3M in its place")

    print("[named ensembles]")
    score("1x tuned LegNet", lg[:1])
    score("2x tuned LegNet seeds", lg[:2])
    score("1x best EvoLoop (any arm)", pick(lambda c: c["src"] == "evoloop", 1))
    score("1x best ar195 <=3M", ar_best3)
    inc = score("INCUMBENT 2xLegNet + ar195 2.95M", lg[:2] + incumbent_member)
    ref_pred = inc["_pt"] if inc else None
    score(
        "INCUMBENT + 1 EvoLoop",
        lg[:2] + incumbent_member + pick(lambda c: c["src"] == "evoloop", 1),
    )
    score(
        "INCUMBENT + 2 EvoLoop",
        lg[:2] + incumbent_member + pick(lambda c: c["src"] == "evoloop", 2),
    )
    score(
        "INCUMBENT + 3 EvoLoop (1/arm)",
        lg[:2]
        + incumbent_member
        + [
            max([c for c in evo if c["cell"] == arm], key=lambda c: c["val_r"])
            for arm in ("arm1", "arm2", "arm3")
            if any(c["cell"] == arm for c in evo)
        ],
    )
    score("2xLegNet + best 3 EvoLoop (no ar195)", lg[:2] + pick(lambda c: c["src"] == "evoloop", 3))
    score("all 25 EvoLoop", evo)
    score("best 3 ar195 <=3M", pick(lambda c: c["src"] == "ar195" and c["params"] <= 3e6, 3))
    score(
        "2xLegNet + best 2 ar195 <=3M",
        lg[:2] + pick(lambda c: c["src"] == "ar195" and c["params"] <= 3e6, 2),
    )
    score("best 3 any source <=8M total", pick(lambda c: c["params"] <= 4e6, 3))
    score(
        "INCUMBENT + best CAMEO",
        lg[:2]
        + incumbent_member
        + pick(lambda c: c["src"] == "cx181" and "legnet" not in c["mid"].lower(), 1),
    )
    score(
        "2xLegNet + ar195 + EvoLoop + CAMEO",
        lg[:2]
        + incumbent_member
        + pick(lambda c: c["src"] == "evoloop", 1)
        + pick(lambda c: c["src"] == "cx181" and "legnet" not in c["mid"].lower(), 1),
    )

    # ---- frontiers: total parameters, and total GPU-minutes
    def budget_frontier(budgets, cost_of, tag):
        out = []
        for B in budgets:
            chosen, tot = [], 0.0
            rem = [i for i in range(len(cands)) if cost_of(cands[i]) <= B]
            prev = -2.0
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
            r["budget"] = float(B)
            r["used"] = float(tot)
            out.append(r)
        return out

    print("[frontier: total parameter budget]")
    res["frontier_params"] = budget_frontier(
        [1e6, 2e6, 4e6, 6e6, 8e6, 16e6, 32e6, 64e6], lambda c: c["params"], "PARAM"
    )
    print("[frontier: total GPU-minute budget] (a truncated run's time is its CAP: a lower bound)")
    res["frontier_gpumin"] = budget_frontier(
        [60, 120, 240, 480, 960, 1920], lambda c: max(c["train_min"], 0.1), "GPUMIN"
    )

    # ---- every set, named and frontier alike, against the incumbent on the SAME resamples
    res["vs_incumbent"] = {}
    if ref_pred is not None:
        print("[paired bootstrap against the incumbent, test oracle r]")
        for tag, r in sets.items():
            if tag == inc["tag"]:
                continue
            pb = paired_boot(r["_pt"], ref_pred, yo)
            res["vs_incumbent"][tag] = pb
            verdict = "REAL" if abs(pb["delta"]) > 2 * pb["sd"] else "noise"
            print(
                f"   {tag:42s} d={pb['delta']:+.4f} +-{pb['sd']:.4f} "
                f"[{pb['ci'][0]:+.4f},{pb['ci'][1]:+.4f}] P(>0)={pb['frac_positive']:.2f}  {verdict}"
            )

    # ---- the descriptive diversity check, on the members that were actually chosen
    # This is where the EvoLoop question is settled on residual correlation rather than on the
    # family label: how decorrelated is each candidate addition from the incumbent's members,
    # against the SAME_CONFIG_INDEPENDENT_SEEDS floor? A member that sits AT the floor is, to
    # the stack, another seed of something it already has.
    floor_mean = res["residual_corr_all"]["SAME_CONFIG_INDEPENDENT_SEEDS"]["mean"]
    res["member_residual_vs_floor"] = {}
    if inc is not None and floor_mean is not None:
        inc_idx = [idx_of[n] for n in inc["members"]]
        print(
            f"[residual r against the incumbent's members] floor (same config, new seed) = {floor_mean:.4f}"
        )
        probes = (
            [
                (
                    "evoloop_best_" + arm,
                    max([c for c in evo if c["cell"] == arm], key=lambda c: c["val_r"]),
                )
                for arm in ("arm1", "arm2", "arm3")
                if any(c["cell"] == arm for c in evo)
            ]
            + [
                (
                    "ar195_best_any",
                    max([c for c in cands if c["src"] == "ar195"], key=lambda c: c["val_r"]),
                )
            ]
            + [
                (
                    "cameo_best",
                    max(
                        [
                            c
                            for c in cands
                            if c["src"] == "cx181" and "legnet" not in c["mid"].lower()
                        ],
                        key=lambda c: c["val_r"],
                    ),
                )
            ]
        )
        for tag, c in probes:
            i = idx_of[c["name"]]
            rs = [float(C[i, j]) for j in inc_idx if j != i]
            res["member_residual_vs_floor"][tag] = dict(
                name=c["name"],
                val_r=c["val_r"],
                params=c["params"],
                mean_resid_r=float(np.mean(rs)),
                min_resid_r=float(np.min(rs)),
                below_floor_by=float(floor_mean - np.mean(rs)),
            )
            print(
                f"   {tag:20s} val={c['val_r']:.4f} resid r vs incumbent members: "
                f"mean={np.mean(rs):.4f} min={np.min(rs):.4f} "
                f"({floor_mean - np.mean(rs):+.4f} relative to the floor)"
            )

    # ---- the recommended set on every other oracle view, read out and never selected on
    best_param = (
        max(res["frontier_params"], key=lambda r: r["val_r"]) if res["frontier_params"] else None
    )
    views = [k for k in lab if k.startswith("oracle_")]
    res["extra_views"] = {}
    for tag in ([inc["tag"]] if inc else []) + ([best_param["tag"]] if best_param else []):
        r = sets[tag]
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
            if ok:
                # The stack's intercept is deliberately not added: Pearson r is invariant to a
                # shift, so leaving it out changes nothing and avoids pretending the intercept
                # fitted on the validation rows transfers to a different row set.
                out[v] = pear(acc, yy)
        res["extra_views"][tag] = out
        print(f"[views] {tag}: " + " ".join(f"{k[7:]}={v:.4f}" for k, v in sorted(out.items())))

    for r in sets.values():
        r.pop("_pt", None)
    res["sets"] = sets
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(f"[done] wrote {a.out}")


if __name__ == "__main__":
    main()
