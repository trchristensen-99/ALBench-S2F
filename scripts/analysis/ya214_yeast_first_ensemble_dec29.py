"""The first yeast ensemble, with the noise floor that makes a yeast ranking callable (arm ya214).

WHY a yeast ranking has been blocked until now. Every yeast comparison so far has been one run
against one run, and a single yeast run's spread was never measured, so no gap could be called
real. `outputs/tb253` is that measurement: 4 architectures x up to 6 seeds at D=30k and 4 seeds at
D=100k, uncapped (150 epochs, no time cap), trained on BOTH GPU classes. It gives three distinct
floors on the SAME validation rows the y230 search used:

  * seed sigma  -- same architecture and recipe, different seed, same GPU class. THE floor.
  * GPU-class delta -- same architecture, same seed index, V100 against H100. These runs are
    uncapped, so this is nondeterminism and kernel differences only, NOT a budget effect. If it
    comes out comparable to seed sigma, V100 and H100 yeast runs are poolable; if it does not,
    they are two populations and must not be mixed.
  * residual correlation between same-config replicates -- the floor every "this member adds
    diversity" claim has to clear, which within-cell y230 pairs cannot provide because they share
    a proposer context and an elite lineage.

WHY THE CONTRAST ENDPOINT IS VALIDATION-ONLY HERE, AND WHAT THAT FORCES. `labels.npz` carries two
conditions only on `val_labels` (20,000 x 2, glucose/glycerol); every test set is single-column
glucose. So `r2_diff x var(diff)` can only be computed on validation rows -- and fitting the stack
on the same rows it is then reported on would be circular. This script therefore splits the
validation set in half on a fixed permutation: weights are fitted on half A, and BOTH the stacked
val r and the contrast endpoint are reported on half B, which no fit ever saw. The single-column
test sets are reported too and are never selected on at all.

WHY THE ENDPOINT IS ABSOLUTE AND NEVER A RATIO. `recovered = r2_diff * var(diff)` is in the
label's own squared units (albench/core/contrast.py). A normalised score rewards the condition
pair whose differences are smallest, because an easy pair's difference is mostly noise and the
correlation on what is left is easy to make look respectable. var(diff) is a property of the data
and is identical for every model here, so it is printed once and the models are ranked on
`recovered`; `r2_explained` and `slope` are printed beside it because a head that ranks correctly
and scales wrongly passes the first and fails the second -- the measured yl151 failure.

WHY D IS A HARD PARTITION AND NOT A COVARIATE. y230 is D=30,000 throughout; tb253 has 30k and
100k. A stack mixing them would read as an ensembling gain when it is a training-set-size gain, so
the recommendation is built at D=30k and the 100k models are reported separately as the ceiling
that more data buys.

WHY A QUALITY FLOOR COMES BEFORE ANY DIVERSITY STATEMENT. A decorrelated residual is also what an
unconverged model looks like, and a decorrelation gate tested on the human side selected AGAINST
quality. The floor here is a validation threshold; diversity is described, never used to filter.

Usage (one CPU job, ~20 min, no GPU):
    python scripts/analysis/ya214_yeast_first_ensemble_dec29.py --out ya214.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls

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
    """r2_diff x var(diff) and its parts. Mirrors albench/core/contrast.py so this script runs
    against an archive without importing the loop's package."""
    dp = np.asarray(pred2, np.float64)[:, 0] - np.asarray(pred2, np.float64)[:, 1]
    dt = np.asarray(true2, np.float64)[:, 0] - np.asarray(true2, np.float64)[:, 1]
    m = np.isfinite(dp) & np.isfinite(dt)
    dp, dt = dp[m], dt[m]
    var = float(np.var(dt))
    r = pear(dp, dt)
    sse = float(np.sum((dt - dp) ** 2))
    sst = float(np.sum((dt - dt.mean()) ** 2))
    r2e = 1.0 - sse / sst if sst > 0 else float("nan")
    r2c = float(r * r) if np.isfinite(r) else float("nan")
    return dict(
        n=int(dp.size),
        r_diff=r,
        r2_from_corr=r2c,
        var_diff=var,
        recovered=r2c * var,
        r2_explained=r2e,
        recovered_explained=r2e * var,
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


# --------------------------------------------------------------------------- inventory


def load_yeast():
    """Every finished yeast model with two-condition val predictions, on ONE validation row set."""
    dirs = sorted(glob.glob(f"{K}/outputs/y230/*/"))
    dirs += sorted(glob.glob(f"{K}/outputs/tb253/v100/*/"))
    dirs += sorted(glob.glob(f"{K}/outputs/tb253/h100/*/"))
    cands, ref_val, lab_ref = [], None, None
    skipped = []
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
            src, gpu_class = "tb253", Path(d).parent.name
            cell = f"tb253/{gpu_class}/{name}"
        else:
            src, gpu_class, cell = "y230", None, name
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
            cands.append(
                dict(
                    name=f"{cell}:{mid}",
                    src=src,
                    cell=cell,
                    mid=mid,
                    arm=(m.get("arm") or cell.split("_r")[0]),
                    arch=m.get("arch", None),
                    gpu_class=gpu_class or ("H100" if "H100" in str(m.get("gpu", "")) else "V100"),
                    seed=m.get("seed", None),
                    seed_index=m.get("seed_index", None),
                    D=int(m.get("D", 0) or (m.get("n_train", 0) or 0) or 30000),
                    params=int(m.get("n_params", 0) or 0),
                    train_min=round(float(m.get("train_time_sec", 0) or 0) / 60, 1),
                    stop=str(m.get("stop_reason", rep.get("stop_reason", "unknown"))),
                    trunc=m.get("truncated_by_time", None),
                    idea=(m.get("idea") or m.get("arch") or "")[:80],
                    vp=vp,
                    tp=tp,
                )
            )
    return cands, ref_val, lab_ref, skipped


# --------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ya214.json")
    ap.add_argument("--max_k", type=int, default=14)
    a = ap.parse_args()

    cands, yv2, lab, skipped = load_yeast()
    res = {"n_candidates": len(cands), "val_n": len(yv2), "skipped": skipped}
    print(f"[loaded] {len(cands)} yeast models on one {len(yv2)}-row two-condition validation set")
    if skipped:
        print("[skipped]", skipped)

    # The split that makes the contrast endpoint honest: fit on A, report on B.
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(yv2))
    A_idx, B_idx = perm[: len(perm) // 2], perm[len(perm) // 2 :]
    res["fit_rows"], res["readout_rows"] = len(A_idx), len(B_idx)
    print(f"[split] fit on {len(A_idx)} validation rows, read out on the other {len(B_idx)}")

    for c in cands:
        c["val_r_full"] = pear(c["vp"][:, 0], yv2[:, 0])
        c["val_r_B"] = pear(c["vp"][B_idx, 0], yv2[B_idx, 0])
        c["contrast_B"] = contrast_metrics(c["vp"][B_idx], yv2[B_idx])
        c["recovered_B"] = c["contrast_B"]["recovered"]
        c["test_random_r"] = (
            pear(c["tp"]["random"][:, 0], lab["oracle_random"])
            if "random" in c["tp"]
            else float("nan")
        )

    by = {}
    for c in cands:
        by.setdefault((c["src"], c["D"]), []).append(c)
    res["by_source_D"] = {f"{k[0]}@D{k[1]}": len(v) for k, v in sorted(by.items())}
    print("[by source and D]", res["by_source_D"])
    res["var_diff_val_B"] = contrast_metrics(yv2[B_idx], yv2[B_idx])["var_diff"]
    print(
        f"[contrast] var(true diff) on the readout half = {res['var_diff_val_B']:.4f} "
        f"(identical for every model; the endpoint is r2_diff x this)"
    )

    # ---------------------------------------------------------------- the noise floor (tb253)
    tb = [c for c in cands if c["src"] == "tb253"]
    floors = {}
    for Dv in sorted({c["D"] for c in tb}):
        groups = {}
        for c in tb:
            if c["D"] == Dv:
                groups.setdefault((c["arch"], c["gpu_class"]), []).append(c)
        rows = []
        for (arch, gc), v in sorted(groups.items()):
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
        print(f"[noise floor D={Dv}] (seed sigma at fixed configuration, from tb253)")
        for r in rows:
            print(
                f"   {str(r['arch']):14s} {r['gpu']:5s} n={r['n']} "
                f"val_r {r['mean_val_r']:.4f} sd {r['sd_val_r']:.4f} | "
                f"test_r sd {r['sd_test_r']:.4f} | recovered {r['mean_recovered']:.4f} sd {r['sd_recovered']:.4f}"
            )
        print(
            f"   POOLED sigma: val_r {floors[f'D{Dv}']['pooled_sd_val_r']}, "
            f"test_r {floors[f'D{Dv}']['pooled_sd_test_r']}, recovered {floors[f'D{Dv}']['pooled_sd_recovered']}"
        )
    res["noise_floor"] = floors

    # GPU class: same arch, same seed_index, uncapped -> nondeterminism only, not budget
    gpu_rows = []
    for Dv in sorted({c["D"] for c in tb}):
        for arch in sorted({c["arch"] for c in tb if c["D"] == Dv}):
            v100 = {
                c["seed_index"]: c
                for c in tb
                if c["D"] == Dv and c["arch"] == arch and c["gpu_class"] == "v100"
            }
            h100 = {
                c["seed_index"]: c
                for c in tb
                if c["D"] == Dv and c["arch"] == arch and c["gpu_class"] == "h100"
            }
            shared = sorted(set(v100) & set(h100))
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
    res["gpu_class_effect"] = gpu_rows
    print("[GPU class, matched seed index, uncapped runs] H100 minus V100")
    for r in gpu_rows:
        print(
            f"   D={r['D']} {str(r['arch']):14s} n={r['n']} d(val_r)={r['mean_d_val_r']:+.4f} d(recovered)={r['mean_d_recovered']:+.4f}"
        )

    # ---------------------------------------------------------------- the D=30k working pool
    pool = [c for c in cands if c["D"] == 30000]
    pool_idx = {c["name"]: i for i, c in enumerate(pool)}
    Pv = np.stack([c["vp"][:, 0] for c in pool], 1)
    Pv1 = np.stack([c["vp"][:, 1] for c in pool], 1)
    res["pool_30k_n"] = len(pool)
    print(
        f"[pool] {len(pool)} models at D=30k (y230 {sum(1 for c in pool if c['src'] == 'y230')}, "
        f"tb253 {sum(1 for c in pool if c['src'] == 'tb253')})"
    )

    # residual correlation, stratified, with and without a quality floor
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
                "y230_vs_tb253",
                "tb253_across_arch",
            )
        }
        for ii in range(len(sel)):
            for jj in range(ii + 1, len(sel)):
                i, j = sel[ii], sel[jj]
                ci, cj = pool[i], pool[j]
                v = float(C[i, j])
                if ci["src"] == "tb253" and cj["src"] == "tb253":
                    if ci["arch"] == cj["arch"]:
                        if ci["gpu_class"] == cj["gpu_class"]:
                            s["SAME_CONFIG_DIFFERENT_SEED"].append(v)
                        else:
                            s["same_arch_cross_gpu"].append(v)
                    else:
                        s["tb253_across_arch"].append(v)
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

    allsel = list(range(len(pool)))
    vr = np.array([c["val_r_B"] for c in pool])
    qfloor = float(np.nanpercentile(vr, 75))
    qsel = [i for i in allsel if pool[i]["val_r_B"] >= qfloor]
    res["quality_floor_val_r"] = qfloor
    res["n_above_quality_floor"] = len(qsel)
    res["residual_corr_all"] = strata(allsel)
    res["residual_corr_quality_floored"] = strata(qsel)
    print(f"[quality floor] val r >= {qfloor:.4f} keeps {len(qsel)}/{len(pool)}")
    for k in res["residual_corr_all"]:
        x, q = res["residual_corr_all"][k], res["residual_corr_quality_floored"][k]
        print(
            f"   {k:30s} n={x['n']:6d} mean={('%.4f' % x['mean']) if x['mean'] is not None else ' -- '}"
            f"   | floored n={q['n']:5d} mean={('%.4f' % q['mean']) if q['mean'] is not None else ' -- '}"
        )

    # ---------------------------------------------------------------- stacks
    fit_lvl = Stacker(Pv[A_idx], yv2[A_idx, 0])
    fit_c1 = Stacker(Pv1[A_idx], yv2[A_idx, 1])
    sets = {}

    def score(tag, members):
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
            val_r_B=pear(pB[:, 0], yv2[B_idx, 0]),
            val_r_B_sd=boot_sd(pB[:, 0], yv2[B_idx, 0]),
            val_r_glycerol_B=pear(pB[:, 1], yv2[B_idx, 1]),
            contrast=cm,
            recovered=cm["recovered"],
            recovered_sd=boot_sd_contrast(pB, yv2[B_idx]),
            tests=tests,
            n_zero_weight=int(sum(1 for x in w0[:-1] if x <= 1e-9)),
            weights_glucose=[float(x) for x in w0[:-1]],
            weights_glycerol=[float(x) for x in w1[:-1]],
            members=[m["name"] for m in members],
            member_params=[m["params"] for m in members],
            member_train_min=[m["train_min"] for m in members],
        )
        r["_pB"] = pB
        sets[tag] = r
        print(
            f"[{tag:40s}] k={r['k']:2d} {r['total_params'] / 1e6:6.2f}M {r['total_train_min']:6.0f}min "
            f"val_r={r['val_r_B']:.4f}+-{r['val_r_B_sd']:.4f} "
            f"recovered={r['recovered']:.4f}+-{r['recovered_sd']:.4f} "
            f"(r_diff={cm['r_diff']:.3f} r2exp={cm['r2_explained']:.3f} slope={cm['slope']:.2f}) "
            f"test_random={tests.get('random', float('nan')):.4f}"
        )
        return r

    def pick(pred, n, key="val_r_B"):
        p = sorted([c for c in pool if pred(c)], key=lambda c: -c[key])
        out, seen = [], set()
        for c in p:
            k = (c["cell"], str(c["mid"]).rsplit("_", 1)[0])
            if k in seen:
                continue
            seen.add(k)
            out.append(c)
            if len(out) == n:
                break
        return out

    print("[named yeast ensembles] (fit on validation half A, every number read on half B)")
    best1 = pick(lambda c: True, 1)
    score("1x best single model", best1)
    score("1x best DREAM-RNN seed", pick(lambda c: c["arch"] == "dream_rnn", 1))
    score("1x best by contrast", pick(lambda c: True, 1, key="recovered_B"))
    score(
        "4x tb253 archs (best seed each)",
        [
            max([c for c in pool if c["arch"] == ar], key=lambda c: c["val_r_B"])
            for ar in sorted({c["arch"] for c in pool if c["src"] == "tb253"})
        ],
    )
    score(
        "6x DREAM-RNN seeds (one config)",
        [c for c in pool if c["arch"] == "dream_rnn" and c["gpu_class"] == "h100"],
    )
    score("best 2 y230", pick(lambda c: c["src"] == "y230", 2))
    score("best 3 y230", pick(lambda c: c["src"] == "y230", 3))
    score("best 5 y230", pick(lambda c: c["src"] == "y230", 5))
    score(
        "best 3 y230 (one per arm)",
        [
            max(
                [c for c in pool if c["src"] == "y230" and c["arm"] == arm],
                key=lambda c: c["val_r_B"],
            )
            for arm in sorted({c["arm"] for c in pool if c["src"] == "y230"})
        ][:3],
    )
    score(
        "one per y230 arm (all 5)",
        [
            max(
                [c for c in pool if c["src"] == "y230" and c["arm"] == arm],
                key=lambda c: c["val_r_B"],
            )
            for arm in sorted({c["arm"] for c in pool if c["src"] == "y230"})
        ],
    )
    score(
        "best 3 y230 + best DREAM-RNN",
        pick(lambda c: c["src"] == "y230", 3) + pick(lambda c: c["arch"] == "dream_rnn", 1),
    )
    score(
        "best 3 y230 + 4x tb253 archs",
        pick(lambda c: c["src"] == "y230", 3)
        + [
            max([c for c in pool if c["arch"] == ar], key=lambda c: c["val_r_B"])
            for ar in sorted({c["arch"] for c in pool if c["src"] == "tb253"})
        ],
    )
    score("contrast-picked best 3", pick(lambda c: True, 3, key="recovered_B"))
    score("cheap: best 3 under 1.5M each", pick(lambda c: 0 < c["params"] <= 1.5e6, 3))

    # ---------------------------------------------------------------- frontier
    def frontier(budgets, cost_of, tag):
        out = []
        for B in budgets:
            chosen, tot, prev = [], 0.0, -2.0
            rem = [i for i in range(len(pool)) if cost_of(pool[i]) <= B]
            while True:
                bj, bv = None, -2.0
                for j in rem:
                    if tot + cost_of(pool[j]) > B:
                        continue
                    v = fit_lvl.r(chosen + [j])
                    if v > bv:
                        bj, bv = j, v
                if bj is None or (chosen and bv <= prev + 1e-5):
                    break
                chosen.append(bj)
                tot += cost_of(pool[bj])
                rem.remove(bj)
                prev = bv
                if len(chosen) >= a.max_k:
                    break
            if chosen:
                r = score(f"{tag} {B:g}", [pool[j] for j in chosen])
                r["budget"], r["used"] = float(B), float(tot)
                out.append(r)
        return out

    print("[frontier: total parameter budget]")
    res["frontier_params"] = frontier(
        [1e6, 2e6, 4e6, 8e6, 16e6, 32e6], lambda c: c["params"], "PARAM"
    )
    print("[frontier: total GPU-minute budget]")
    res["frontier_gpumin"] = frontier(
        [10, 20, 40, 80, 160], lambda c: max(c["train_min"], 0.1), "GPUMIN"
    )

    # a contrast-objective frontier: greedy on the READOUT-half-free fit, ranked by val-A contrast
    print("[frontier: selection on the contrast objective instead of level]")
    chosen, prev, rows = [], -1e9, []
    rem = list(range(len(pool)))
    for _ in range(min(a.max_k, len(pool))):
        bj, bv = None, -1e9
        for j in rem:
            s = chosen + [j]
            w0, w1 = fit_lvl.fit(s), fit_c1.fit(s)
            pA = np.stack(
                [Pv[A_idx][:, s] @ w0[:-1] + w0[-1], Pv1[A_idx][:, s] @ w1[:-1] + w1[-1]], 1
            )
            v = contrast_metrics(pA, yv2[A_idx])["recovered"]
            if v > bv:
                bj, bv = j, v
        if bj is None or bv <= prev + 1e-6:
            break
        chosen.append(bj)
        rem.remove(bj)
        prev = bv
        rows.append(dict(k=len(chosen), added=pool[bj]["name"], val_A_recovered=float(bv)))
    res["contrast_greedy_path"] = rows
    if chosen:
        score("CONTRAST-greedy full path", [pool[j] for j in chosen])
        for kk in (2, 3, 5):
            if len(chosen) >= kk:
                score(f"CONTRAST-greedy k={kk}", [pool[j] for j in chosen[:kk]])

    # ---------------------------------------------------------------- deltas against the floor
    sig = res["noise_floor"].get("D30000", {})
    ref_tag = "1x best single model"
    ref = sets.get(ref_tag)
    res["vs_best_single"] = {}
    if ref is not None:
        print(f"[paired bootstrap against '{ref_tag}', on the readout half]")
        for tag, r in sets.items():
            if tag == ref_tag:
                continue
            pb = paired_boot(r["_pB"][:, 0], ref["_pB"][:, 0], yv2[B_idx, 0])
            d_rec = r["recovered"] - ref["recovered"]
            res["vs_best_single"][tag] = dict(
                val_r=pb,
                d_recovered=float(d_rec),
                d_recovered_vs_seed_sigma=(
                    float(d_rec / sig["pooled_sd_recovered"])
                    if sig.get("pooled_sd_recovered")
                    else None
                ),
            )
            flag = "REAL" if abs(pb["delta"]) > 2 * pb["sd"] else "noise"
            print(
                f"   {tag:40s} d(val_r)={pb['delta']:+.4f}+-{pb['sd']:.4f} {flag:5s} "
                f"d(recovered)={d_rec:+.4f}"
                + (
                    f" = {d_rec / sig['pooled_sd_recovered']:+.1f} seed-sigma"
                    if sig.get("pooled_sd_recovered")
                    else ""
                )
            )

    for r in sets.values():
        r.pop("_pB", None)
    res["sets"] = sets

    # D=100k, reported separately: a different training-set size is not an ensembling result
    hun = [c for c in cands if c["D"] == 100000]
    res["D100k_single_models"] = sorted(
        [
            dict(
                name=c["name"],
                arch=c["arch"],
                gpu=c["gpu_class"],
                params=c["params"],
                val_r_B=c["val_r_B"],
                recovered_B=c["recovered_B"],
                test_random_r=c["test_random_r"],
            )
            for c in hun
        ],
        key=lambda r: -r["val_r_B"],
    )
    print(f"[D=100k, reported separately: {len(hun)} models]")
    for r in res["D100k_single_models"][:8]:
        print(
            f"   val_r={r['val_r_B']:.4f} recovered={r['recovered_B']:.4f} {r['params'] / 1e6:5.2f}M {r['name'][:58]}"
        )

    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(f"[done] wrote {a.out}")


if __name__ == "__main__":
    main()
