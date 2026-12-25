"""Put the ar195 students on the MEASURED label scale, and measure how the oracle-real offset moves (arm ea211).

WHY this exists. Every ranking in this study risks mixing two scales: our architecture loop reports
K562 Pearson against ORACLE_V3 labels, while the PI's EvoLoop models and our own mc180 LegNet bank
report Pearson against the REAL Gosai measurement. The offset between them was measured once at
+0.0399, and the standing warning is that it SHRINKS as models improve -- so nobody may add it as
a constant.

That warning has never been checked on the architecture loop itself, even though the material to
check it is already on disk: every ar195 cell's `labels.npz` carries BOTH `test_oracle` and
`test_true` for the SAME 31,435 genomic test rows. So the offset can be measured per model, as a
function of that model's quality, instead of quoted. If the slope of (oracle r - real r) against
oracle r is clearly negative, the constant is formally wrong and the ranking must stay inside a
scale; if it is flat, a constant is defensible and should be stated with its spread.

This also gives the recommended ensembles a number on the measured scale, which is the only scale
the PI's models live on -- still not a like-for-like comparison, because the PI's models trained on
~669k REAL rows and ours on 300k ORACLE-labelled reservoir rows, but at least the metric matches.

Reads the ensembles chosen by ea210 (selection already happened, on validation); this script only
re-scores them. Nothing here is selected on test.

Usage (one CPU job, ~5 min, no GPU):
    python scripts/analysis/ea211_oracle_vs_measured_dec24.py --ea210 ea210_d300k.json --out ea211.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path

import numpy as np

K = os.environ.get("K", "/grid/koo/home/christen/nov25_extra")


def pear(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def boot_sd(pred, y, n=400, seed=0) -> float:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    return float(
        np.std([pear(pred[s], y[s]) for s in (rng.choice(idx, len(idx), True) for _ in range(n))])
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ea210", default="", help="ea210 JSON; without it only the scale work runs")
    ap.add_argument("--out", default="ea211.json")
    a = ap.parse_args()

    E = json.load(open(a.ea210)) if a.ea210 and os.path.exists(a.ea210) else {}
    res = {}

    # ---- resolve every chosen member back to its npz
    idx = {}
    cost = {}
    for d in sorted(glob.glob(f"{K}/outputs/ar195/*")) + [
        f"{K}/outputs/cx181",
        f"{K}/outputs/c1_top8_tuned",
        f"{K}/outputs/evoloop_k562/arm1",
    ]:
        if not os.path.isdir(d):
            continue
        for mp in glob.glob(f"{d}/*_meta.json"):
            npzp = mp[: -len("_meta.json")] + ".npz"
            if os.path.exists(npzp):
                m = json.load(open(mp))
                mid = m.get("model_id", Path(mp).stem.replace("_meta", ""))
                cell = Path(d).name
                src = {"cx181": "cx181", "c1_top8_tuned": "c1", "arm1": "evoloop"}.get(
                    cell, "ar195"
                )
                idx[f"{src}:{cell}:{mid}"] = (
                    npzp,
                    f"{d}/labels.npz",
                    int(m.get("test_scored_column", 0) or 0),
                    int(m.get("n_params", 0) or 0),
                )
                # Parameters are a proxy; the constraint the user actually pays is GPU time per
                # member per corpus. It is recorded, so report it instead of the proxy -- but a
                # truncated run's time is its CAP, so it is a lower bound on what the model costs
                # to train properly, and the stop_reason travels with the number.
                cost[f"{src}:{cell}:{mid}"] = dict(
                    train_min=round(float(m.get("train_time_sec", 0) or 0) / 60, 1),
                    stop_reason=m.get("stop_reason", "unknown"),
                    truncated=m.get("truncated_by_time", None),
                    epochs=m.get("epochs_trained"),
                    gpu=m.get("gpu", ""),
                )

    # ---- seed noise, measured on GENUINE replicates only
    # c1 (8 architectures x 3 seeds) and cx181 (5 x 2) retrain the SAME network and recipe at a
    # new seed, so their spread is seed noise. An ar195 model id repeated across `_rep` sibling
    # cells is a DIFFERENT architecture written by a different proposer run, and pairing on the id
    # measures architecture spread, not seed spread -- which is how a 0.02 "seed sigma" appears.
    repl = {}
    for f in sorted(glob.glob(f"{K}/outputs/c1_top8_tuned/*_meta.json")) + sorted(
        glob.glob(f"{K}/outputs/cx181/*_meta.json")
    ):
        m = json.load(open(f))
        mid = m.get("model_id", Path(f).stem.replace("_meta", ""))
        repl.setdefault(re.sub(r"_s\d+$", "", mid), []).append(
            (
                float(m.get("val_pearson", np.nan)),
                float(m.get("test_oracle_pearson", np.nan)),
                int(m.get("n_params", 0) or 0),
            )
        )
    res["seed_replicates"] = {}
    vsds, tsds = [], []
    for k, v in sorted(repl.items()):
        if len(v) < 2:
            continue
        vs = np.array([x[0] for x in v])
        ts = np.array([x[1] for x in v])
        sd_v = float(vs.std(ddof=1))
        sd_t = float(ts.std(ddof=1))
        res["seed_replicates"][k] = dict(
            n=len(v),
            params=v[0][2],
            val_mean=float(vs.mean()),
            val_sd=sd_v,
            test_mean=float(ts.mean()),
            test_sd=sd_t,
        )
        vsds.append(sd_v)
        tsds.append(sd_t)
        print(
            f"[replicate] {k:28s} n={len(v)} params={v[0][2] / 1e6:6.2f}M "
            f"val={vs.mean():.4f}+-{sd_v:.4f} test={ts.mean():.4f}+-{sd_t:.4f}"
        )
    if vsds:
        res["seed_sd_val_pooled"] = float(np.sqrt(np.mean(np.square(vsds))))
        res["seed_sd_test_pooled"] = float(np.sqrt(np.mean(np.square(tsds))))
        strong = [v for k, v in res["seed_replicates"].items() if v["val_mean"] >= 0.95]
        if strong:
            res["seed_sd_val_pooled_strong_only"] = float(
                np.sqrt(np.mean([v["val_sd"] ** 2 for v in strong]))
            )
            res["seed_sd_test_pooled_strong_only"] = float(
                np.sqrt(np.mean([v["test_sd"] ** 2 for v in strong]))
            )
        print(
            f"[seed noise] pooled sd: val={res['seed_sd_val_pooled']:.5f} "
            f"test={res['seed_sd_test_pooled']:.5f}; "
            f"val r>=0.95 only: {res.get('seed_sd_val_pooled_strong_only', float('nan')):.5f} / "
            f"{res.get('seed_sd_test_pooled_strong_only', float('nan')):.5f}"
        )

    # ---- residual correlation INSIDE one quality band
    # Residual correlation falls as a model gets worse: large unstructured error decorrelates from
    # everything. So a raw stratum comparison confounds "is this family different" with "is this
    # family weaker", and the weakest source will always look the most diverse. Here every stratum
    # is computed over members whose own test r clears one floor, so the comparison is about the
    # architecture and not about who converged.
    def resid_strata(floor: float) -> dict:
        sel = []
        for name, (npzp, labp, col, npar) in sorted(idx.items()):
            if labp not in lab_cache0:
                L = np.load(labp)
                lab_cache0[labp] = {k: L[k] for k in L.files}
            lb = lab_cache0[labp]
            if "test_oracle" not in lb or len(lb["test_oracle"]) != NTEST:
                continue
            d = np.load(npzp)
            if "test_pred" not in d.files:
                continue
            tp = d["test_pred"]
            tp = tp[:, col] if tp.ndim > 1 else tp
            if len(tp) != NTEST:
                continue
            r = pear(tp, lb["test_oracle"])
            if r >= floor:
                sel.append((name, npar, r, np.asarray(tp, np.float64)))
        if len(sel) < 3:
            return {}
        y = np.asarray(lab_cache0[REF_LAB]["test_oracle"], np.float64)
        R = np.stack([s[3] for s in sel], 1) - y[:, None]
        R = (R - R.mean(0)) / (R.std(0) + 1e-12)
        C = (R.T @ R) / len(y)
        out = {}
        for i in range(len(sel)):
            for j in range(i + 1, len(sel)):
                si = sel[i][0].split(":")[0]
                sj = sel[j][0].split(":")[0]
                mi, mj = sel[i][0].lower(), sel[j][0].lower()
                if si == sj == "cx181" and re.sub(r"_s\d+$", "", mi) == re.sub(r"_s\d+$", "", mj):
                    k = "same_config_diff_seed(FLOOR)"
                elif si == sj == "ar195":
                    ci, cj = sel[i][0].split(":")[1], sel[j][0].split(":")[1]
                    k = "ar195_same_cell" if ci == cj else "ar195_diff_cell"
                elif {si, sj} == {"ar195", "cx181"}:
                    k = (
                        "ar195_vs_LEGNET"
                        if ("legnet" in mi or "legnet" in mj)
                        else "ar195_vs_CAMEO"
                    )
                elif si == sj == "cx181":
                    k = "cx181_diff_arch"
                else:
                    k = f"{min(si, sj)}_vs_{max(si, sj)}"
                out.setdefault(k, []).append(float(C[i, j]))
        summ = {
            k: dict(
                n=len(v),
                mean=float(np.mean(v)),
                p10=float(np.percentile(v, 10)),
                p90=float(np.percentile(v, 90)),
            )
            for k, v in sorted(out.items())
        }
        summ["_n_members"] = len(sel)
        summ["_member_test_r_mean"] = float(np.mean([s[2] for s in sel]))
        return summ

    lab_cache0 = {}
    NTEST = len(np.load(f"{K}/outputs/cx181/labels.npz")["test_oracle"])
    REF_LAB = f"{K}/outputs/cx181/labels.npz"
    res["resid_quality_matched"] = {}
    for floor in (0.0, 0.94, 0.95):
        s = resid_strata(floor)
        if not s:
            continue
        res["resid_quality_matched"][f"test_r>={floor}"] = s
        print(
            f"[residual corr, members with test oracle r >= {floor} "
            f"(n={s['_n_members']}, mean r {s['_member_test_r_mean']:.4f})]"
        )
        for k, v in s.items():
            if k.startswith("_"):
                continue
            print(
                f"   {k:30s} n={v['n']:6d} mean={v['mean']:.4f} "
                f"p10={v['p10']:.4f} p90={v['p90']:.4f}"
            )

    # ---- the per-model offset, over every ar195/cx181 model at D=300k
    lab_cache = dict(lab_cache0)
    rows = []
    for name, (npzp, labp, col, npar) in idx.items():
        if labp not in lab_cache:
            L = np.load(labp)
            lab_cache[labp] = {k: L[k] for k in L.files}
        lab = lab_cache[labp]
        if "test_true" not in lab or "test_oracle" not in lab:
            continue
        yo = np.asarray(lab["test_oracle"], np.float64)
        yr = np.asarray(lab["test_true"], np.float64)
        d = np.load(npzp)
        if "test_pred" not in d.files:
            continue
        tp = d["test_pred"]
        tp = tp[:, col] if tp.ndim > 1 else tp
        if len(tp) != len(yo):
            continue
        ro, rr = pear(tp, yo), pear(tp, yr)
        rows.append(dict(name=name, params=npar, r_oracle=ro, r_measured=rr, offset=ro - rr))

    # A handful of archived runs diverged and store non-finite or degenerate predictions; they
    # carry no offset to measure and a single NaN makes the whole least-squares fit fail, so they
    # are dropped here and counted rather than silently imputed.
    n_raw = len(rows)
    rows = [r for r in rows if np.isfinite(r["r_oracle"]) and np.isfinite(r["r_measured"])]
    res["n_dropped_nonfinite_r"] = n_raw - len(rows)
    res["n_models_with_both_scales"] = len(rows)
    if rows:
        ro_all = np.array([r["r_oracle"] for r in rows])
        rm_all = np.array([r["r_measured"] for r in rows])
        dif = ro_all - rm_all
        res["offset_mean"] = float(np.mean(dif))
        res["offset_sd"] = float(np.std(dif))
        res["offset_range"] = [float(dif.min()), float(dif.max())]
        # does the offset shrink as the model improves?
        sl, ic = np.polyfit(ro_all, dif, 1)
        res["offset_vs_quality_slope"] = float(sl)
        res["offset_vs_quality_intercept"] = float(ic)
        res["offset_vs_quality_corr"] = pear(ro_all, dif)
        # what the offset is in the band the good models live in
        for lo, hi in ((0.88, 0.93), (0.93, 0.95), (0.95, 0.96), (0.96, 1.0)):
            k = (ro_all >= lo) & (ro_all < hi)
            if k.sum() >= 3:
                res.setdefault("offset_by_band", {})[f"{lo}-{hi}"] = dict(
                    n=int(k.sum()), mean_offset=float(dif[k].mean()), sd=float(dif[k].std())
                )
        res["ceiling_oracle_vs_measured"] = pear(
            lab_cache[labp]["test_oracle"], lab_cache[labp]["test_true"]
        )
        print(
            f"[offset] n={len(rows)} mean={res['offset_mean']:.4f} sd={res['offset_sd']:.4f} "
            f"range=[{dif.min():.4f},{dif.max():.4f}]"
        )
        print(f"[offset vs quality] slope={sl:.4f} corr={res['offset_vs_quality_corr']:.3f}")
        for b, v in res.get("offset_by_band", {}).items():
            print(
                f"   oracle r in {b}: n={v['n']:4d} offset={v['mean_offset']:.4f} +-{v['sd']:.4f}"
            )
        print(f"[ceiling] corr(test_oracle, test_true) = {res['ceiling_oracle_vs_measured']:.4f}")

    res["per_model"] = sorted(rows, key=lambda r: -r["r_oracle"])[:40]

    # ---- re-score the ensembles ea210 chose, on BOTH scales
    res["ensembles"] = {}
    todo = []
    for r in E.get("budget_frontier", []):
        todo.append((f"budget_{r['budget'] / 1e6:g}M", r))
    for r in E.get("greedy_frontier", []):
        if r["k"] in (1, 2, 3, 4, 6, 8, 12, 24):
            todo.append((f"greedy_k{r['k']}", r))
    for tag, r in todo:
        mem = [m for m in r["members"] if m in idx]
        if len(mem) != len(r["members"]):
            continue
        w = np.array(r["weights"])[: len(mem)]
        labp = idx[mem[0]][1]
        lab = lab_cache.get(labp) or {k: np.load(labp)[k] for k in np.load(labp).files}
        yo = np.asarray(lab["test_oracle"], np.float64)
        yr = np.asarray(lab["test_true"], np.float64)
        acc = np.zeros(len(yo))
        ok = True
        for wi, name in zip(w, mem):
            npzp, _, col, _ = idx[name]
            d = np.load(npzp)
            tp = d["test_pred"]
            tp = tp[:, col] if tp.ndim > 1 else tp
            if len(tp) != len(yo):
                ok = False
                break
            acc += wi * tp
        if not ok:
            continue
        ro, rr = pear(acc, yo), pear(acc, yr)
        tm = [cost.get(n, {}).get("train_min", 0.0) for n in mem]
        trunc = [cost.get(n, {}).get("stop_reason") for n in mem]
        res["ensembles"][tag] = dict(
            train_min_total=round(float(sum(tm)), 1),
            train_min_per_member=tm,
            member_stop_reason=trunc,
            k=r["k"],
            total_params=r["total_params"],
            val_r=r["val_r"],
            test_oracle_r=ro,
            test_measured_r=rr,
            offset=ro - rr,
            test_oracle_sd=boot_sd(acc, yo),
            test_measured_sd=boot_sd(acc, yr),
            members=mem,
        )
        print(
            f"[{tag:16s}] k={r['k']:2d} {r['total_params'] / 1e6:7.2f}M "
            f"val={r['val_r']:.4f} oracle={ro:.4f} measured={rr:.4f} offset={ro - rr:.4f}"
        )

    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(f"[done] wrote {a.out}")


if __name__ == "__main__":
    main()
