"""The yeast landscape: what is available, how distinct is it, and do the V100 cells pool (arm yb216)?

WHY a second yeast script and not a re-run of ya214. ya214 was written when `outputs/y230` was the
whole yeast search and it answered one question -- is a yeast ensemble worth building -- with one
recommendation. Three things changed:

  * y230 roughly doubled (541 models over 38 cells, five arms).
  * `outputs/y230v` exists: ~59 models over 6 cells trained on V100s at a COMPUTE-MATCHED cap
    (model_max_min 80 against the H100 lane's 20), deliberately kept as a separate group. Whether
    they pool with the H100 cells is an evidence question, and getting it wrong in either
    direction is expensive: pooling two populations manufactures diversity that is really a
    budget artefact, and refusing to pool throws away a sixth of the pool.
  * the deliverable is now a MENU at several cost points, not one set.

WHY THE V100 QUESTION NEEDS FOUR SEPARATE CHECKS AND NOT A T-TEST ON MEANS. A mean difference
between the lanes confounds three things: the GPU, the time cap, and the fact that y230v ran 6
cells while y230 ran 38 (so y230's maximum is drawn from a much larger sample and is higher for
that reason alone). So the decision is made from:

  1. ROW IDENTITY -- same validation rows, same `label_source`, same D. Fails here and nothing
     else matters; the groups are not comparable at all.
  2. tb253's MATCHED-SEED GPU DELTA -- same architecture, same seed index, UNCAPPED on both
     classes. This isolates GPU nondeterminism from the budget, and is the only clean read on
     whether the hardware itself moves a yeast number. It is compared against tb253's seed sigma.
  3. QUANTILE OVERLAP, not means -- the two lanes' val-r distributions, and specifically whether
     y230v's top quantiles land inside y230's. A lane that is uniformly worse is a different
     population whatever its mean says.
  4. THE ONLY TEST THAT DECIDES ANYTHING: does adding the V100 cells to the candidate pool
     improve the stack on validation rows the fit never saw? If a pooled greedy gives the V100
     members zero weight, or gives them weight and does not beat the H100-only stack on half B,
     they do not pool in the sense that matters -- they are redundant, not harmful.

WHY THE CONTRAST ENDPOINT IS VALIDATION-ONLY AND SPLIT-HALF, unchanged from ya214: labels.npz
carries two conditions only on `val_labels`; every test set is single-column glucose. Fitting a
stack on the rows it is then reported on is circular, so weights come from half A and every number
is read on half B.

WHY D IS A HARD PARTITION. y230/y230v are D=30k throughout; tb253 has 30k and 100k. A stack
mixing them reads as an ensembling gain when it is a training-set-size gain. The 100k models are
scored as their own separate menu -- including, for the first time, as an ENSEMBLE rather than
only as the single-model ceiling ya214 reported.

Usage (one CPU job, ~45 min, no GPU):
    python scripts/analysis/yb216_yeast_landscape_dec30.py --out yb216.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls
from scipy.spatial.distance import squareform

K = os.environ.get("K", "/grid/koo/home/christen/nov25_extra")
TEST_SETS = (
    "random",
    "native_genomic",
    "high_expression",
    "low_expression",
    "challenging",
    "snv",
    "motif_perturbation",
    "motif_tiling",
)


def pear(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def contrast_metrics(pred2, true2) -> dict:
    """r2_diff x var(diff) and its parts; mirrors albench/core/contrast.py.

    The endpoint is ABSOLUTE and never a ratio: a normalised score rewards the condition pair
    whose differences are smallest. var(diff) is a property of the data, identical for every
    model, so it is printed once and models are ranked on `recovered`.
    """
    dp = np.asarray(pred2, np.float64)[:, 0] - np.asarray(pred2, np.float64)[:, 1]
    dt = np.asarray(true2, np.float64)[:, 0] - np.asarray(true2, np.float64)[:, 1]
    m = np.isfinite(dp) & np.isfinite(dt)
    dp, dt = dp[m], dt[m]
    var = float(np.var(dt))
    r = pear(dp, dt)
    sse = float(np.sum((dt - dp) ** 2))
    sst = float(np.sum((dt - dt.mean()) ** 2))
    return dict(
        n=int(dp.size),
        r_diff=r,
        r2_from_corr=float(r * r) if np.isfinite(r) else float("nan"),
        var_diff=var,
        recovered=(float(r * r) * var) if np.isfinite(r) else float("nan"),
        r2_explained=1.0 - sse / sst if sst > 0 else float("nan"),
        slope=float(np.polyfit(dp, dt, 1)[0]) if dp.std() > 0 else float("nan"),
    )


class Stacker:
    """NNLS over column subsets via the Gram matrix; see ea213 for why the Gram and not nnls(A,y)."""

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

    def r(self, idx) -> float:
        w = self.fit(idx)
        j = list(idx) + [self.n_cols]
        return pear(self.A[:, j] @ w, self.y)


def paired_boot(pa, pb, y, n=600, seed=0):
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


def boot_sd_contrast(p2, t2, n=400, seed=0) -> float:
    rng = np.random.default_rng(seed)
    i = np.arange(len(t2))
    return float(
        np.std(
            [
                contrast_metrics(p2[s], t2[s])["recovered"]
                for s in (rng.choice(i, len(i), True) for _ in range(n))
            ]
        )
    )


def q(v, p):
    return float(np.nanpercentile(np.asarray(v, float), p)) if len(v) else None


# --------------------------------------------------------------------------- inventory


def load_yeast():
    """Every finished yeast model with two-condition val predictions, on ONE validation row set."""
    dirs = sorted(glob.glob(f"{K}/outputs/y230/*/"))
    dirs += sorted(glob.glob(f"{K}/outputs/y230v/*/"))
    dirs += sorted(glob.glob(f"{K}/outputs/tb253/v100/*/"))
    dirs += sorted(glob.glob(f"{K}/outputs/tb253/h100/*/"))
    cands, ref_val, lab_ref, skipped = [], None, None, []
    for d in dirs:
        d = d.rstrip("/")
        lp = f"{d}/labels.npz"
        if not os.path.exists(lp):
            continue
        L = {k: v for k, v in np.load(lp).items()}
        vl = np.asarray(L["val_labels"], np.float64)
        if vl.ndim != 2 or vl.shape[1] < 2:
            skipped.append((Path(d).name, "validation is not two-condition"))
            continue
        if ref_val is None:
            ref_val, lab_ref = vl, L
        elif vl.shape != ref_val.shape or not np.allclose(vl, ref_val, atol=0, rtol=0):
            skipped.append((Path(d).name, "different validation rows"))
            continue
        name = Path(d).name
        if "/tb253/" in d:
            src = "tb253"
            gpu = Path(d).parent.name.upper()
            cell = f"tb253/{Path(d).parent.name}/{name}"
        elif "/y230v/" in d:
            src, gpu, cell = "y230v", "V100", name
        else:
            src, gpu, cell = "y230", None, name
        # the lane's declared per-model wall cap, read from the cell's own config
        cap_min = None
        cfgp = f"{d}/config.json"
        if os.path.exists(cfgp):
            try:
                cfg = json.load(open(cfgp))
                cap_min = (cfg.get("args") or {}).get("model_max_min", None)
            except Exception:
                pass
        for mp in sorted(glob.glob(f"{d}/*_meta.json")):
            npzp = mp[: -len("_meta.json")] + ".npz"
            if not os.path.exists(npzp):
                continue
            try:
                m = json.load(open(mp))
                z = np.load(npzp)
            except Exception:
                continue
            if "val_pred" not in z.files:
                continue
            vp = np.asarray(z["val_pred"], np.float64)
            if vp.shape != ref_val.shape or not np.isfinite(vp).all():
                continue
            tp = {}
            for t in TEST_SETS:
                k = f"test_pred_{t}"
                if k in z.files and f"oracle_{t}" in L:
                    p = np.asarray(z[k], np.float64)
                    if len(p) == len(L[f"oracle_{t}"]) and np.isfinite(p).all():
                        tp[t] = p
            mid = m.get("model_id", Path(mp).stem.replace("_meta", ""))
            rep = m.get("report") or {}
            gclass = gpu or ("H100" if "H100" in str(m.get("gpu", "")) else "V100")
            cands.append(
                dict(
                    name=f"{cell}:{mid}",
                    src=src,
                    cell=cell,
                    mid=mid,
                    arm=(m.get("arm") or cell.split("_r")[0]),
                    arch=m.get("arch", None),
                    gpu_class=gclass.upper(),
                    gpu_raw=str(m.get("gpu", "")),
                    cap_min=cap_min,
                    seed=m.get("seed", None),
                    seed_index=m.get("seed_index", None),
                    label_source=str(m.get("label_source", "")),
                    D=int(m.get("D", 0) or (m.get("n_train", 0) or 0) or 30000),
                    params=int(m.get("n_params", 0) or 0),
                    train_min=round(float(m.get("train_time_sec", 0) or 0) / 60, 1),
                    stop=str(m.get("stop_reason", rep.get("stop_reason", "unknown"))),
                    trunc=m.get("truncated_by_time", None),
                    idea=(m.get("idea") or m.get("arch") or "")[:90],
                    vp=vp,
                    tp=tp,
                )
            )
    return cands, ref_val, lab_ref, skipped


# --------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="yb216.json")
    ap.add_argument("--max_k", type=int, default=14)
    a = ap.parse_args()

    cands, yv2, lab, skipped = load_yeast()
    res = {"n_candidates": len(cands), "val_n": len(yv2), "skipped": skipped}
    print(f"[loaded] {len(cands)} yeast models on one {len(yv2)}-row two-condition validation set")
    if skipped:
        print("[skipped]", skipped)

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(yv2))
    A_idx, B_idx = perm[: len(perm) // 2], perm[len(perm) // 2 :]
    res["fit_rows"], res["readout_rows"] = len(A_idx), len(B_idx)
    print(
        f"[split] fit on {len(A_idx)} validation rows, read every number on the other {len(B_idx)}"
    )

    for c in cands:
        c["val_r_B"] = pear(c["vp"][B_idx, 0], yv2[B_idx, 0])
        c["val_r_A"] = pear(c["vp"][A_idx, 0], yv2[A_idx, 0])
        c["contrast_B"] = contrast_metrics(c["vp"][B_idx], yv2[B_idx])
        c["recovered_B"] = c["contrast_B"]["recovered"]
        c["test_random_r"] = (
            pear(c["tp"]["random"][:, 0], lab["oracle_random"])
            if "random" in c["tp"]
            else float("nan")
        )

    # A model whose validation prediction has zero variance scores NaN. It is a real artefact and
    # is COUNTED, but it is removed from every ranking: NaN sort keys break Python's ordering
    # invariant, so one of them in the list makes an unrelated filter change which members a
    # "top 3" returns -- which is exactly how two menu entries from the same lane disagreed.
    n_before = len(cands)
    degenerate = [c["name"] for c in cands if not np.isfinite(c["val_r_B"])]
    cands = [c for c in cands if np.isfinite(c["val_r_B"])]
    res["n_degenerate_zero_variance_val_pred"] = len(degenerate)
    res["degenerate_models"] = degenerate[:40]
    res["n_candidates_ranked"] = len(cands)
    print(
        f"[degenerate] {len(degenerate)}/{n_before} models have a constant validation prediction "
        f"(val r undefined); counted here and excluded from every ranking"
    )
    if degenerate:
        print("   ", degenerate[:10])

    by = {}
    for c in cands:
        by.setdefault((c["src"], c["D"]), []).append(c)
    res["by_source_D"] = {f"{k[0]}@D{k[1]}": len(v) for k, v in sorted(by.items())}
    print("[by source and D]", res["by_source_D"])
    res["var_diff_val_B"] = contrast_metrics(yv2[B_idx], yv2[B_idx])["var_diff"]
    print(f"[contrast] var(true diff) on the readout half = {res['var_diff_val_B']:.4f}")
    res["label_sources"] = sorted({c["label_source"] for c in cands})
    res["caps_declared"] = {
        s: sorted({c["cap_min"] for c in cands if c["src"] == s}, key=lambda x: (x is None, x))
        for s in sorted({c["src"] for c in cands})
    }
    print("[label_source values]", res["label_sources"])
    print("[declared per-model wall cap, minutes, by source]", res["caps_declared"])

    # ---------------------------------------------------------------- the noise floor (tb253)
    tb = [c for c in cands if c["src"] == "tb253"]
    floors = {}
    for Dv in sorted({c["D"] for c in tb}):
        groups = {}
        for c in tb:
            if c["D"] == Dv:
                groups.setdefault((c["arch"], c["gpu_class"]), []).append(c)
        rows = []
        for (arch, gc), v in sorted(groups.items(), key=lambda kv: str(kv[0])):
            if len(v) < 2:
                continue
            rows.append(
                dict(
                    arch=arch,
                    gpu=gc,
                    n=len(v),
                    sd_val_r=float(np.std([x["val_r_B"] for x in v], ddof=1)),
                    sd_test_r=float(np.std([x["test_random_r"] for x in v], ddof=1)),
                    sd_recovered=float(np.std([x["recovered_B"] for x in v], ddof=1)),
                    mean_val_r=float(np.mean([x["val_r_B"] for x in v])),
                    mean_recovered=float(np.mean([x["recovered_B"] for x in v])),
                    params=v[0]["params"],
                )
            )
        floors[f"D{Dv}"] = dict(
            per_arch=rows,
            pooled_sd_val_r=float(np.sqrt(np.mean([r["sd_val_r"] ** 2 for r in rows])))
            if rows
            else None,
            pooled_sd_test_r=float(np.sqrt(np.mean([r["sd_test_r"] ** 2 for r in rows])))
            if rows
            else None,
            pooled_sd_recovered=float(np.sqrt(np.mean([r["sd_recovered"] ** 2 for r in rows])))
            if rows
            else None,
        )
        print(f"\n[noise floor D={Dv}] seed sigma at fixed configuration (tb253, uncapped)")
        for r in rows:
            print(
                f"   {str(r['arch']):14s} {r['gpu']:5s} n={r['n']} val_r {r['mean_val_r']:.4f} "
                f"sd {r['sd_val_r']:.4f} | test_r sd {r['sd_test_r']:.4f} | "
                f"recovered {r['mean_recovered']:.4f} sd {r['sd_recovered']:.4f}"
            )
        f = floors[f"D{Dv}"]
        print(
            f"   POOLED sigma: val_r {f['pooled_sd_val_r']:.4f} test_r {f['pooled_sd_test_r']:.4f} "
            f"recovered {f['pooled_sd_recovered']:.4f}"
        )
    res["noise_floor"] = floors
    sig30 = floors.get("D30000", {})
    SD_VAL = sig30.get("pooled_sd_val_r") or 0.0066
    SD_REC = sig30.get("pooled_sd_recovered") or 0.150

    # ---------------------------------------------------------------- the V100 pooling question
    print("\n" + "=" * 78)
    print("[V100 POOLING] four checks; the fourth is the only one that decides anything")
    pool30 = [c for c in cands if c["D"] == 30000]
    y230 = [c for c in pool30 if c["src"] == "y230"]
    y230v = [c for c in pool30 if c["src"] == "y230v"]
    pooling = {"n_y230": len(y230), "n_y230v": len(y230v)}

    # 1. row identity -- already enforced by the loader; report what it cost
    pooling["check1_row_identity"] = dict(
        skipped_for_different_val_rows=[s for s in skipped if "different validation rows" in s[1]],
        y230_label_sources=sorted({c["label_source"] for c in y230}),
        y230v_label_sources=sorted({c["label_source"] for c in y230v}),
        y230_gpu_classes=sorted({c["gpu_class"] for c in y230}),
        y230v_gpu_classes=sorted({c["gpu_class"] for c in y230v}),
        y230_caps=sorted({c["cap_min"] for c in y230}, key=lambda x: (x is None, x)),
        y230v_caps=sorted({c["cap_min"] for c in y230v}, key=lambda x: (x is None, x)),
    )
    print(
        "   1. row identity / provenance:", json.dumps(pooling["check1_row_identity"], default=str)
    )

    # 2. tb253 matched-seed GPU delta -- uncapped, so hardware only, not budget
    gpu_rows = []
    for Dv in sorted({c["D"] for c in tb}):
        for arch in sorted({str(c["arch"]) for c in tb if c["D"] == Dv}):
            v100 = {
                c["seed_index"]: c
                for c in tb
                if c["D"] == Dv and str(c["arch"]) == arch and c["gpu_class"] == "V100"
            }
            h100 = {
                c["seed_index"]: c
                for c in tb
                if c["D"] == Dv and str(c["arch"]) == arch and c["gpu_class"] == "H100"
            }
            shared = sorted(set(v100) & set(h100), key=lambda x: (x is None, x))
            if not shared:
                continue
            d = [h100[s]["val_r_B"] - v100[s]["val_r_B"] for s in shared]
            dr = [h100[s]["recovered_B"] - v100[s]["recovered_B"] for s in shared]
            gpu_rows.append(
                dict(
                    D=Dv,
                    arch=arch,
                    n=len(shared),
                    mean_d_val_r=float(np.mean(d)),
                    sd_d_val_r=float(np.std(d, ddof=1)) if len(d) > 1 else None,
                    mean_d_recovered=float(np.mean(dr)),
                )
            )
    pooling["check2_tb253_matched_seed_gpu_delta"] = gpu_rows
    print("   2. tb253 matched-seed GPU delta (H100 minus V100, UNCAPPED -> hardware only):")
    for r in gpu_rows:
        mult = abs(r["mean_d_val_r"]) / SD_VAL if SD_VAL else float("nan")
        print(
            f"      D={r['D']} {r['arch']:14s} n={r['n']} d(val_r)={r['mean_d_val_r']:+.4f} "
            f"= {mult:.2f} seed-sigma   d(recovered)={r['mean_d_recovered']:+.4f}"
        )
    if gpu_rows:
        allg = [r["mean_d_val_r"] for r in gpu_rows]
        pooling["check2_mean_abs_delta_in_sigma"] = float(np.mean(np.abs(allg)) / SD_VAL)
        print(
            f"      mean |d(val_r)| over architectures = {np.mean(np.abs(allg)):.4f} "
            f"= {np.mean(np.abs(allg)) / SD_VAL:.2f} seed-sigma"
        )

    # 3. quantile overlap, not means
    def dist(v):
        x = [c["val_r_B"] for c in v]
        return dict(
            n=len(v),
            p10=q(x, 10),
            p50=q(x, 50),
            p75=q(x, 75),
            p90=q(x, 90),
            p99=q(x, 99),
            mx=float(np.nanmax(x)) if x else None,
            mean_train_min=float(np.mean([c["train_min"] for c in v])),
            frac_trunc=float(np.mean([1.0 if c["trunc"] else 0.0 for c in v])),
        )

    pooling["check3_val_r_distribution"] = {"y230": dist(y230), "y230v": dist(y230v)}
    print("   3. val r (half B) quantiles, not means:")
    for nm, d in pooling["check3_val_r_distribution"].items():
        print(
            f"      {nm:6s} n={d['n']:4d} p10={d['p10']:.4f} p50={d['p50']:.4f} p75={d['p75']:.4f} "
            f"p90={d['p90']:.4f} max={d['mx']:.4f} meanMin={d['mean_train_min']:.1f} "
            f"trunc={100 * d['frac_trunc']:.0f}%"
        )
    if y230 and y230v:
        d = (
            pooling["check3_val_r_distribution"]["y230v"]["p90"]
            - pooling["check3_val_r_distribution"]["y230"]["p90"]
        )
        pooling["check3_p90_gap_in_sigma"] = float(d / SD_VAL)
        print(f"      p90 gap (y230v - y230) = {d:+.4f} = {d / SD_VAL:+.2f} seed-sigma")

    # 4. the decisive one: does the V100 lane change the stack on rows the fit never saw?
    pool_idx = {c["name"]: i for i, c in enumerate(pool30)}
    Pv = np.stack([c["vp"][:, 0] for c in pool30], 1)
    Pv1 = np.stack([c["vp"][:, 1] for c in pool30], 1)
    fit_lvl = Stacker(Pv[A_idx], yv2[A_idx, 0])
    fit_c1 = Stacker(Pv1[A_idx], yv2[A_idx, 1])

    def greedy(subset_idx, k):
        chosen, prev, rem = [], -2.0, list(subset_idx)
        while len(chosen) < k:
            bj, bv = None, -2.0
            for j in rem:
                v = fit_lvl.r(chosen + [j])
                if v > bv:
                    bj, bv = j, v
            if bj is None or (chosen and bv <= prev + 1e-6):
                break
            chosen.append(bj)
            rem.remove(bj)
            prev = bv
        return chosen

    idx_h = [i for i, c in enumerate(pool30) if c["src"] != "y230v"]
    idx_all = list(range(len(pool30)))
    g_h = greedy(idx_h, 8)
    g_all = greedy(idx_all, 8)

    def readB(idx):
        w0 = fit_lvl.fit(idx)
        w1 = fit_c1.fit(idx)
        return np.stack(
            [Pv[B_idx][:, idx] @ w0[:-1] + w0[-1], Pv1[B_idx][:, idx] @ w1[:-1] + w1[-1]], 1
        ), w0

    pB_h, w_h = readB(g_h)
    pB_a, w_a = readB(g_all)
    pb = paired_boot(pB_a[:, 0], pB_h[:, 0], yv2[B_idx, 0])
    n_v100_in = sum(1 for j, w in zip(g_all, w_a[:-1]) if pool30[j]["src"] == "y230v" and w > 1e-9)
    pooling["check4_stack_test"] = dict(
        k=8,
        h100_only_members=[pool30[j]["name"] for j in g_h],
        pooled_members=[pool30[j]["name"] for j in g_all],
        n_v100_selected_with_weight=n_v100_in,
        val_r_B_h100_only=pear(pB_h[:, 0], yv2[B_idx, 0]),
        val_r_B_pooled=pear(pB_a[:, 0], yv2[B_idx, 0]),
        paired_boot=pb,
        recovered_h100_only=contrast_metrics(pB_h, yv2[B_idx])["recovered"],
        recovered_pooled=contrast_metrics(pB_a, yv2[B_idx])["recovered"],
        seed_sigma_val_r=SD_VAL,
        verdict_real=bool(abs(pb["delta"]) > 2 * pb["sd"]),
    )
    c4 = pooling["check4_stack_test"]
    print("   4. greedy k=8 on validation half A, read on half B:")
    print(
        f"      H100-only  val_r_B={c4['val_r_B_h100_only']:.4f}  recovered={c4['recovered_h100_only']:.4f}"
    )
    print(
        f"      POOLED     val_r_B={c4['val_r_B_pooled']:.4f}  recovered={c4['recovered_pooled']:.4f} "
        f"({n_v100_in}/8 members are V100-lane with nonzero weight)"
    )
    print(
        f"      paired delta = {pb['delta']:+.4f} +- {pb['sd']:.4f} "
        f"({pb['delta'] / SD_VAL:+.2f} seed-sigma)  {'REAL' if c4['verdict_real'] else 'noise'}"
    )
    res["v100_pooling"] = pooling

    # ---------------------------------------------------------------- the distribution
    print("\n[yeast performance distribution at D=30k]")
    arms = {}
    for c in pool30:
        key = f"{c['src']}:{c['arm']}" if c["src"] in ("y230", "y230v") else c["src"]
        arms.setdefault(key, []).append(c)
    vr_all = np.array([c["val_r_B"] for c in pool30])
    qfloor = float(np.nanpercentile(vr_all, 75))
    bars = sorted(
        {round(float(np.nanpercentile(vr_all, p)), 4) for p in (50, 75, 90, 99)} | {0.82, 0.83}
    )
    res["distribution_ladder"] = []
    print(f"{'val_r bar':>10s} {'ALL':>5s}  (n at or above)")
    for b in bars:
        row = {"bar": b, "all": int((vr_all >= b).sum())}
        for k2, v in arms.items():
            row[k2] = int(sum(1 for c in v if c["val_r_B"] >= b))
        res["distribution_ladder"].append(row)
        print(f"{b:10.4f} {row['all']:5d}")
    res["per_arm_summary"] = {}
    print(
        f"\n{'group':26s} {'n':>5s} {'p50':>7s} {'p90':>7s} {'max':>7s} {'maxRecov':>9s} "
        f"{'medParM':>8s} {'medMin':>7s} {'%trunc':>7s}"
    )
    for k2, v in sorted(arms.items()):
        vr = [c["val_r_B"] for c in v]
        d = dict(
            n=len(v),
            val_p50=q(vr, 50),
            val_p90=q(vr, 90),
            val_max=float(np.nanmax(vr)),
            best_recovered=max(v, key=lambda c: c["val_r_B"])["recovered_B"],
            max_recovered=float(np.nanmax([c["recovered_B"] for c in v])),
            median_params=float(np.median([c["params"] for c in v])),
            median_train_min=float(np.median([c["train_min"] for c in v])),
            total_train_min=round(sum(c["train_min"] for c in v), 1),
            frac_truncated=float(np.mean([1.0 if c["trunc"] else 0.0 for c in v])),
            n_above_q75=int(sum(1 for c in v if c["val_r_B"] >= qfloor)),
        )
        res["per_arm_summary"][k2] = d
        print(
            f"{k2:26s} {d['n']:5d} {d['val_p50']:7.4f} {d['val_p90']:7.4f} {d['val_max']:7.4f} "
            f"{d['max_recovered']:9.4f} {d['median_params'] / 1e6:8.2f} {d['median_train_min']:7.1f} "
            f"{100 * d['frac_truncated']:7.0f}"
        )

    # ---------------------------------------------------------------- diversity structure
    R = Pv[A_idx] - yv2[A_idx, 0][:, None]
    R = (R - R.mean(0)) / (R.std(0) + 1e-12)
    C = (R.T @ R) / len(A_idx)

    def strata(sel):
        s = {
            k: []
            for k in (
                "SAME_CONFIG_DIFFERENT_SEED",
                "same_arch_cross_gpu",
                "within_y230_cell",
                "within_y230_arm",
                "across_y230_arms",
                "y230_vs_y230v",
                "within_y230v",
                "y230_vs_tb253",
                "tb253_across_arch",
            )
        }
        for ii in range(len(sel)):
            for jj in range(ii + 1, len(sel)):
                i, j = sel[ii], sel[jj]
                ci, cj = pool30[i], pool30[j]
                v = float(C[i, j])
                if ci["src"] == "tb253" and cj["src"] == "tb253":
                    if ci["arch"] == cj["arch"]:
                        if ci["gpu_class"] == cj["gpu_class"]:
                            s["SAME_CONFIG_DIFFERENT_SEED"].append(v)
                        else:
                            s["same_arch_cross_gpu"].append(v)
                    else:
                        s["tb253_across_arch"].append(v)
                elif {ci["src"], cj["src"]} == {"y230", "y230v"}:
                    s["y230_vs_y230v"].append(v)
                elif ci["src"] == "y230v" and cj["src"] == "y230v":
                    s["within_y230v"].append(v)
                elif ci["src"] == "y230" and cj["src"] == "y230":
                    if ci["cell"] == cj["cell"]:
                        s["within_y230_cell"].append(v)
                    elif ci["arm"] == cj["arm"]:
                        s["within_y230_arm"].append(v)
                    else:
                        s["across_y230_arms"].append(v)
                else:
                    s["y230_vs_tb253"].append(v)
        return {
            k: dict(
                n=len(v),
                mean=float(np.mean(v)) if v else None,
                p10=float(np.percentile(v, 10)) if v else None,
                p90=float(np.percentile(v, 90)) if v else None,
            )
            for k, v in s.items()
        }

    allsel = list(range(len(pool30)))
    qsel = [i for i in allsel if pool30[i]["val_r_B"] >= qfloor]
    res["quality_floor_val_r"] = qfloor
    res["n_above_quality_floor"] = len(qsel)
    res["residual_corr_all"] = strata(allsel)
    res["residual_corr_quality_floored"] = strata(qsel)
    print(f"\n[quality floor] val r >= {qfloor:.4f} keeps {len(qsel)}/{len(pool30)}")
    for k2 in res["residual_corr_all"]:
        x, qq = res["residual_corr_all"][k2], res["residual_corr_quality_floored"][k2]
        print(
            f"   {k2:28s} n={x['n']:6d} mean={('%.4f' % x['mean']) if x['mean'] is not None else '  --  '}"
            f"   | floored n={qq['n']:5d} mean={('%.4f' % qq['mean']) if qq['mean'] is not None else '  --  '}"
        )
    rep_floor = res["residual_corr_all"]["SAME_CONFIG_DIFFERENT_SEED"]["mean"]
    print(f"\n[replicate residual floor] same config, new seed = {rep_floor}")

    def cluster_report(sel, tag):
        if len(sel) < 3:
            return None
        sub = np.clip((C[np.ix_(sel, sel)] + C[np.ix_(sel, sel)].T) / 2, -1, 1)
        Dm = 1.0 - sub
        np.fill_diagonal(Dm, 0.0)
        Dm[Dm < 0] = 0.0
        Z = linkage(squareform(Dm, checks=False), method="average")
        out = []
        for cut_r in [x for x in (rep_floor, 0.93, 0.95, 0.97) if x is not None]:
            labels = fcluster(Z, t=1.0 - cut_r, criterion="distance")
            byc = {}
            for li, i in zip(labels, sel):
                byc.setdefault(int(li), []).append(i)
            best = {
                k3: dict(
                    n=len(v),
                    best_name=pool30[max(v, key=lambda i: pool30[i]["val_r_B"])]["name"],
                    best_val_r=pool30[max(v, key=lambda i: pool30[i]["val_r_B"])]["val_r_B"],
                    sources=sorted({pool30[i]["src"] for i in v}),
                    arms=sorted({str(pool30[i]["arm"]) for i in v})[:6],
                )
                for k3, v in byc.items()
            }
            out.append(
                dict(
                    cut_residual_r=float(cut_r),
                    n_clusters=int(labels.max()),
                    n_singletons=int(sum(1 for v in best.values() if v["n"] == 1)),
                    largest=[
                        dict(cluster=k3, **v)
                        for k3, v in sorted(best.items(), key=lambda kv: -kv[1]["n"])[:8]
                    ],
                )
            )
            print(
                f"   [{tag}] merge below residual r={cut_r:.4f} -> {labels.max()} clusters "
                f"({sum(1 for v in best.values() if v['n'] == 1)} singletons) over {len(sel)} models"
            )
        return out

    print("\n[diversity structure] average-linkage on 1 - residual r")
    res["clusters_all"] = cluster_report(allsel, "all")
    res["clusters_quality_floored"] = cluster_report(qsel, "Q")

    # ---------------------------------------------------------------- the D=30k menu
    sets = {}

    def score(tag, members, quiet=False):
        if not members:
            return None
        idx = [pool_idx[m["name"]] for m in members]
        w0, w1 = fit_lvl.fit(idx), fit_c1.fit(idx)
        pB = np.stack(
            [Pv[B_idx][:, idx] @ w0[:-1] + w0[-1], Pv1[B_idx][:, idx] @ w1[:-1] + w1[-1]], 1
        )
        cm = contrast_metrics(pB, yv2[B_idx])
        tests = {}
        for t in TEST_SETS:
            if all(t in m["tp"] for m in members):
                acc = sum(wi * m["tp"][t][:, 0] for wi, m in zip(w0[:-1], members))
                tests[t] = pear(acc, lab[f"oracle_{t}"])
        r = dict(
            tag=tag,
            k=len(members),
            total_params=int(sum(m["params"] for m in members)),
            total_train_min=round(sum(m["train_min"] for m in members), 1),
            gpu_classes=sorted({m["gpu_class"] for m in members}),
            n_truncated=sum(1 for m in members if m["trunc"]),
            val_r_B=pear(pB[:, 0], yv2[B_idx, 0]),
            val_r_B_sd=boot_sd(pB[:, 0], yv2[B_idx, 0]),
            val_r_glycerol_B=pear(pB[:, 1], yv2[B_idx, 1]),
            contrast=cm,
            recovered=cm["recovered"],
            recovered_sd=boot_sd_contrast(pB, yv2[B_idx]),
            tests=tests,
            n_zero_weight=int(sum(1 for x in w0[:-1] if x <= 1e-9)),
            weights_glucose=[float(x) for x in w0[:-1]],
            members=[m["name"] for m in members],
            member_sources=[m["src"] for m in members],
            member_params=[m["params"] for m in members],
            member_train_min=[m["train_min"] for m in members],
        )
        r["_pB"] = pB
        sets[tag] = r
        if not quiet:
            print(
                f"[{tag:42s}] k={r['k']:2d} {r['total_params'] / 1e6:6.2f}M {r['total_train_min']:7.0f}min "
                f"val_r={r['val_r_B']:.4f}+-{r['val_r_B_sd']:.4f} "
                f"recov={r['recovered']:.4f}+-{r['recovered_sd']:.4f} "
                f"(r_diff={cm['r_diff']:.3f} slope={cm['slope']:.2f}) "
                f"test_rand={tests.get('random', float('nan')):.4f} {r['gpu_classes']}"
            )
        return r

    def pick(pred, n, key="val_r_B"):
        # A non-finite key is not just "last": Python's sort breaks its own ordering invariant
        # when NaN keys are present, so removing an unrelated candidate can reorder the rest.
        # That is how two menu entries that differ only by a filter ended up with different
        # members from the SAME lane. Non-finite scores are pushed to the end explicitly.
        p = sorted(
            [c for c in pool30 if pred(c)],
            key=lambda c: (0, -c[key]) if np.isfinite(c[key]) else (1, 0.0),
        )
        out, seen = [], set()
        for c in p:
            k3 = (c["cell"], str(c["mid"]).rsplit("_", 1)[0])
            if k3 in seen:
                continue
            seen.add(k3)
            out.append(c)
            if len(out) == n:
                break
        return out

    print("\n[yeast D=30k menu] weights fitted on half A, every number read on half B")
    best1 = pick(lambda c: True, 1)
    ref = score("Y1 best single model", best1)
    ref_pB = ref["_pB"] if ref else None
    score("Y1b best single, H100 lane only", pick(lambda c: c["src"] != "y230v", 1))
    score("Y1c best single by contrast", pick(lambda c: True, 1, key="recovered_B"))
    score("Y1d best DREAM-RNN seed", pick(lambda c: c["arch"] == "dream_rnn", 1))
    score("Y2 best 2", pick(lambda c: True, 2))
    score("Y3 best 3", pick(lambda c: True, 3))
    score("Y3h best 3, H100 lane only", pick(lambda c: c["src"] != "y230v", 3))
    score("Y5 best 5", pick(lambda c: True, 5))
    score("Y8 best 8", pick(lambda c: True, 8))
    score(
        "Y-arm one per y230 arm",
        [
            max(
                [c for c in pool30 if c["src"] == "y230" and c["arm"] == arm],
                key=lambda c: c["val_r_B"],
            )
            for arm in sorted({c["arm"] for c in pool30 if c["src"] == "y230"})
        ],
    )
    score(
        "Y-tb 4x tb253 archs (best seed)",
        [
            max([c for c in pool30 if c["arch"] == ar], key=lambda c: c["val_r_B"])
            for ar in sorted({str(c["arch"]) for c in pool30 if c["src"] == "tb253"})
        ],
    )
    score("Y-cheap best 3 under 1.5M each", pick(lambda c: 0 < c["params"] <= 1.5e6, 3))
    score("Y-contrast best 3 by recovered", pick(lambda c: True, 3, key="recovered_B"))
    # one per residual cluster: the distinct options the landscape actually supports
    if res["clusters_quality_floored"]:
        sub = np.clip((C[np.ix_(qsel, qsel)] + C[np.ix_(qsel, qsel)].T) / 2, -1, 1)
        Dm = 1.0 - sub
        np.fill_diagonal(Dm, 0.0)
        Dm[Dm < 0] = 0.0
        Z = linkage(squareform(Dm, checks=False), method="average")
        for cut_r in [x for x in (rep_floor, 0.95) if x is not None]:
            labels = fcluster(Z, t=1.0 - cut_r, criterion="distance")
            byc = {}
            for li, i in zip(labels, qsel):
                byc.setdefault(int(li), []).append(i)
            reps = sorted(
                [max(v, key=lambda i: pool30[i]["val_r_B"]) for v in byc.values()],
                key=lambda i: -pool30[i]["val_r_B"],
            )[: a.max_k]
            score(f"Y-div one/cluster cut_r={cut_r:.3f}", [pool30[i] for i in reps])

    def frontier(budgets, cost_of, tag):
        out = []
        for B in budgets:
            chosen, tot, prev = [], 0.0, -2.0
            rem = [i for i in range(len(pool30)) if cost_of(pool30[i]) <= B]
            while True:
                bj, bv = None, -2.0
                for j in rem:
                    if tot + cost_of(pool30[j]) > B:
                        continue
                    v = fit_lvl.r(chosen + [j])
                    if v > bv:
                        bj, bv = j, v
                if bj is None or (chosen and bv <= prev + 1e-5):
                    break
                chosen.append(bj)
                tot += cost_of(pool30[bj])
                rem.remove(bj)
                prev = bv
                if len(chosen) >= a.max_k:
                    break
            if chosen:
                r = score(f"{tag} {B:g}", [pool30[j] for j in chosen])
                r["budget"], r["used"] = float(B), float(tot)
                out.append(r)
        return out

    print("\n[frontier: total parameter budget]")
    res["frontier_params"] = frontier(
        [1e6, 2e6, 4e6, 8e6, 16e6, 32e6], lambda c: c["params"], "PARAM"
    )
    print("[frontier: total GPU-minute budget] (mixed GPU classes: minutes are NOT one unit)")
    res["frontier_gpumin"] = frontier(
        [10, 20, 40, 80, 160, 320], lambda c: max(c["train_min"], 0.1), "GPUMIN"
    )

    res["vs_best_single"] = {}
    if ref_pB is not None:
        print("\n[paired bootstrap vs the best single model, validation half B, level r]")
        for tag, r in sets.items():
            if tag == ref["tag"]:
                continue
            pb2 = paired_boot(r["_pB"][:, 0], ref_pB[:, 0], yv2[B_idx, 0])
            d_rec = r["recovered"] - ref["recovered"]
            res["vs_best_single"][tag] = dict(
                level=pb2,
                level_in_seed_sigma=float(pb2["delta"] / SD_VAL),
                d_recovered=float(d_rec),
                recovered_in_seed_sigma=float(d_rec / SD_REC),
            )
            print(
                f"   {tag:44s} d_level={pb2['delta']:+.4f}+-{pb2['sd']:.4f} "
                f"({pb2['delta'] / SD_VAL:+.2f}sig)  d_recov={d_rec:+.4f} ({d_rec / SD_REC:+.2f}sig) "
                f"{'REAL' if abs(pb2['delta']) > 2 * pb2['sd'] else 'noise'}"
            )

    # ---------------------------------------------------------------- the D=100k menu
    print("\n[D=100k: the data axis, scored as its own menu and never stacked with D=30k]")
    pool100 = [c for c in cands if c["D"] == 100000]
    res["pool_100k_n"] = len(pool100)
    if len(pool100) >= 2:
        p100_idx = {c["name"]: i for i, c in enumerate(pool100)}
        Q0 = np.stack([c["vp"][:, 0] for c in pool100], 1)
        Q1 = np.stack([c["vp"][:, 1] for c in pool100], 1)
        f100_0 = Stacker(Q0[A_idx], yv2[A_idx, 0])
        f100_1 = Stacker(Q1[A_idx], yv2[A_idx, 1])
        sets100 = {}

        def score100(tag, members):
            idx = [p100_idx[m["name"]] for m in members]
            w0, w1 = f100_0.fit(idx), f100_1.fit(idx)
            pB = np.stack(
                [Q0[B_idx][:, idx] @ w0[:-1] + w0[-1], Q1[B_idx][:, idx] @ w1[:-1] + w1[-1]], 1
            )
            cm = contrast_metrics(pB, yv2[B_idx])
            tests = {}
            for t in TEST_SETS:
                if all(t in m["tp"] for m in members):
                    acc = sum(wi * m["tp"][t][:, 0] for wi, m in zip(w0[:-1], members))
                    tests[t] = pear(acc, lab[f"oracle_{t}"])
            r = dict(
                tag=tag,
                k=len(members),
                total_params=int(sum(m["params"] for m in members)),
                total_train_min=round(sum(m["train_min"] for m in members), 1),
                val_r_B=pear(pB[:, 0], yv2[B_idx, 0]),
                val_r_B_sd=boot_sd(pB[:, 0], yv2[B_idx, 0]),
                recovered=cm["recovered"],
                recovered_sd=boot_sd_contrast(pB, yv2[B_idx]),
                contrast=cm,
                tests=tests,
                members=[m["name"] for m in members],
                member_params=[m["params"] for m in members],
                member_train_min=[m["train_min"] for m in members],
                gpu_classes=sorted({m["gpu_class"] for m in members}),
            )
            sets100[tag] = r
            print(
                f"[{tag:42s}] k={r['k']:2d} {r['total_params'] / 1e6:6.2f}M {r['total_train_min']:7.0f}min "
                f"val_r={r['val_r_B']:.4f}+-{r['val_r_B_sd']:.4f} "
                f"recov={r['recovered']:.4f}+-{r['recovered_sd']:.4f} "
                f"test_rand={tests.get('random', float('nan')):.4f}"
            )
            return r

        srt = sorted(pool100, key=lambda c: -c["val_r_B"])
        score100("H1 best single D=100k", srt[:1])
        score100("H3 best 3 D=100k", srt[:3])
        archs100 = sorted({str(c["arch"]) for c in pool100})
        score100(
            "H-arch one per architecture",
            [
                max([c for c in pool100 if str(c["arch"]) == ar], key=lambda c: c["val_r_B"])
                for ar in archs100
            ],
        )
        score100("H-all every D=100k model", srt)
        res["sets_100k"] = sets100
        best30 = max(sets.values(), key=lambda r: r["val_r_B"])
        best100 = max(sets100.values(), key=lambda r: r["val_r_B"])
        print(
            f"   best D=30k set   : {best30['tag']} val_r_B={best30['val_r_B']:.4f} "
            f"({best30['total_params'] / 1e6:.2f}M, {best30['total_train_min']:.0f}min)"
        )
        print(
            f"   best D=100k set  : {best100['tag']} val_r_B={best100['val_r_B']:.4f} "
            f"({best100['total_params'] / 1e6:.2f}M, {best100['total_train_min']:.0f}min)"
        )
        res["data_vs_ensembling"] = dict(
            best_30k=best30["tag"],
            best_30k_val_r=best30["val_r_B"],
            best_100k=best100["tag"],
            best_100k_val_r=best100["val_r_B"],
            delta=best100["val_r_B"] - best30["val_r_B"],
            delta_in_seed_sigma_30k=(best100["val_r_B"] - best30["val_r_B"]) / SD_VAL,
        )
        print(
            f"   delta = {res['data_vs_ensembling']['delta']:+.4f} = "
            f"{res['data_vs_ensembling']['delta_in_seed_sigma_30k']:+.1f} D=30k seed-sigma"
        )

    for r in sets.values():
        r.pop("_pB", None)
    res["sets_30k"] = sets
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(f"\n[done] wrote {a.out}")


if __name__ == "__main__":
    main()
