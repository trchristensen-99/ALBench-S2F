"""Score the ensembles somebody would actually deploy, with their cost and on both label scales (arm ea212).

WHY a second script instead of more of ea210. ea210 answers "what is the best stack under a
parameter budget" by forward selection over every candidate, which is the right way to draw the
frontier but the wrong thing to hand someone: its members are whichever 24 archived runs happened
to win, named by cell and round index. A recommendation has to be a SHORT, NAMED list that can be
retrained from source on a new corpus, so this script scores explicit recipes -- "two tuned LegNet
seeds", "the loop's best three under 3M", "five CAMEO architectures" -- against each other, with
the frontier points recomputed alongside them as the reference.

WHY the recipes are built from parameter class and provenance, never from the test column. Every
set here is defined by what you would ASK FOR before training (this architecture, this many seeds,
under this size cap) and the pick inside each class is by VALIDATION r. The test columns, oracle
and measured, are printed afterwards and never consulted in forming a set.

WHY both scales appear on every row. ar195/cx181 are scored against oracle_v3 and the PI's models
against the real Gosai measurement, and the gap between the two is not a constant anyone may add.
Each labels.npz carries `test_true` beside `test_oracle` for the SAME rows, so every ensemble here
is reported on both directly. What still does NOT line up with the PI's table after that is the
row set (31,435 genomic rows against their 30,659), the target (K562 alone against a 3-cell mean)
and the training set (300k oracle-labelled reservoir rows against ~669k real ones) -- three
mismatches that no re-scoring fixes, so those numbers stay side by side and are never subtracted.

WHY cost is in GPU-minutes and not only parameters. The members are retrained on every candidate
corpus, so the quantity that multiplies is wall-clock per member. Parameters mispredict it: at a
fixed 300-epoch budget on one H100, cx181's 10.75M HRNet takes 161 min and its 1.32M LegNet 46,
a 3.5x spread for 8x the parameters. A truncated run's recorded time is its CAP, so it is a lower
bound and the stop_reason is printed beside it.

Usage (one CPU job, ~5 min, no GPU):
    python scripts/analysis/ea212_named_ensembles_dec24.py --out ea212.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

K = os.environ.get("K", "/grid/koo/home/christen/nov25_extra")
D = 300000


def pear(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def boot_sd(pred, y, n=400, seed=0) -> float:
    rng = np.random.default_rng(seed)
    i = np.arange(len(y))
    return float(
        np.std([pear(pred[s], y[s]) for s in (rng.choice(i, len(i), True) for _ in range(n))])
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ea212.json")
    a = ap.parse_args()

    # ---- load every D=300k candidate that shares one val/test row set
    cands = []
    dirs = sorted(glob.glob(f"{K}/outputs/ar195/*_d{D}")) + [
        f"{K}/outputs/cx181",
        f"{K}/outputs/c1_top8_tuned",
        f"{K}/outputs/evoloop_k562/arm1",
    ]
    lab = None
    ref_n = None
    for d in dirs:
        lp = f"{d}/labels.npz"
        if not os.path.isdir(d) or not os.path.exists(lp):
            continue
        L = {k: v for k, v in np.load(lp).items()}
        vl = L["val_labels"]
        vl = vl[:, 0] if vl.ndim > 1 else vl
        if lab is None:
            lab, ref_n = L, (len(vl), len(L["test_oracle"]))
            yv = np.asarray(vl, np.float64)
            yo = np.asarray(L["test_oracle"], np.float64)
            yt = np.asarray(L["test_true"], np.float64)
        elif (len(vl), len(L["test_oracle"])) != ref_n or not np.array_equal(
            np.asarray(vl, np.float32), np.asarray(yv, np.float32)
        ):
            print(f"[skip] {Path(d).name}: different validation rows")
            continue
        cell = Path(d).name
        src = {"cx181": "cx181", "c1_top8_tuned": "c1", "arm1": "evoloop"}.get(cell, "ar195")
        for mp in sorted(glob.glob(f"{d}/*_meta.json")):
            np_ = mp[: -len("_meta.json")] + ".npz"
            if not os.path.exists(np_):
                continue
            m = json.load(open(mp))
            z = np.load(np_)
            if "val_pred" not in z.files or "test_pred" not in z.files:
                continue
            col = int(m.get("test_scored_column", 0) or 0)
            vp, tp = z["val_pred"], z["test_pred"]
            vp = vp[:, col] if vp.ndim > 1 else vp
            tp = tp[:, col] if tp.ndim > 1 else tp
            if len(vp) != len(yv) or len(tp) != len(yo) or not np.isfinite(vp).all():
                continue
            mid = m.get("model_id", Path(mp).stem.replace("_meta", ""))
            cands.append(
                dict(
                    name=f"{src}:{cell}:{mid}",
                    src=src,
                    cell=cell,
                    mid=mid,
                    params=int(m.get("n_params", 0) or 0),
                    train_min=round(float(m.get("train_time_sec", 0) or 0) / 60, 1),
                    stop=m.get("stop_reason", "unknown"),
                    trunc=m.get("truncated_by_time", None),
                    vp=np.asarray(vp, np.float64),
                    tp=np.asarray(tp, np.float64),
                )
            )
    for c in cands:
        c["val_r"] = pear(c["vp"], yv)
        c["test_r"] = pear(c["tp"], yo)
        c["meas_r"] = pear(c["tp"], yt)
    print(f"[loaded] {len(cands)} candidates at D={D}, val n={len(yv)}, test n={len(yo)}")

    by = {}
    for c in cands:
        by.setdefault(c["src"], []).append(c)
    print("[by source] " + ", ".join(f"{k}={len(v)}" for k, v in sorted(by.items())))

    def score(members, tag):
        if not members:
            return None
        Pv = np.stack([m["vp"] for m in members], 1)
        Pt = np.stack([m["tp"] for m in members], 1)
        A = np.concatenate([Pv, np.ones((len(yv), 1))], 1)
        w, _ = nnls(A, yv)  # the fit is the selection: a useless member gets weight 0
        pv = Pv @ w[:-1] + w[-1]
        pt = Pt @ w[:-1] + w[-1]
        mean_t = Pt.mean(1)
        r = dict(
            tag=tag,
            k=len(members),
            total_params=int(sum(m["params"] for m in members)),
            total_train_min=round(sum(m["train_min"] for m in members), 1),
            n_truncated=sum(1 for m in members if m["trunc"]),
            val_r=pear(pv, yv),
            test_oracle_r=pear(pt, yo),
            test_oracle_sd=boot_sd(pt, yo),
            test_measured_r=pear(pt, yt),
            test_measured_sd=boot_sd(pt, yt),
            test_oracle_r_plain_mean=pear(mean_t, yo),
            weights=[float(x) for x in w[:-1]],
            n_zero_weight=int(sum(1 for x in w[:-1] if x <= 1e-9)),
            members=[m["name"] for m in members],
            member_params=[m["params"] for m in members],
            member_train_min=[m["train_min"] for m in members],
            member_stop=[m["stop"] for m in members],
        )
        print(
            f"[{tag:34s}] k={r['k']:2d} {r['total_params'] / 1e6:7.2f}M "
            f"{r['total_train_min']:7.0f}gpu-min val={r['val_r']:.4f} "
            f"oracle={r['test_oracle_r']:.4f}+-{r['test_oracle_sd']:.4f} "
            f"measured={r['test_measured_r']:.4f} w0={r['n_zero_weight']}"
        )
        return r

    def best(pred, n, key="val_r"):
        """Top n by VALIDATION r among candidates matching pred; one per cell to avoid lineage."""
        pool = sorted([c for c in cands if pred(c)], key=lambda c: -c[key])
        out, seen = [], set()
        for c in pool:
            if (c["cell"], c["mid"].rsplit("_", 1)[0]) in seen:
                continue
            seen.add((c["cell"], c["mid"].rsplit("_", 1)[0]))
            out.append(c)
            if len(out) == n:
                break
        return out

    res = {"n_candidates": len(cands), "val_n": len(yv), "test_n": len(yo), "sets": {}}

    def put(tag, members):
        r = score(members, tag)
        if r:
            res["sets"][tag] = r

    lg = [c for c in cands if "legnet_tuned" in c["mid"]]
    cameo = [c for c in cands if c["src"] == "cx181" and "legnet" not in c["mid"]]

    # --- single-model references
    for c in sorted(lg, key=lambda c: -c["val_r"])[:1]:
        put("1x tuned LegNet (1.3M)", [c])
    put("1x best CAMEO dilresnet (0.9M)", best(lambda c: "dilresnet" in c["mid"], 1))
    put("1x best loop <=3M", best(lambda c: c["src"] == "ar195" and c["params"] <= 3e6, 1))
    put("1x best loop, any size", best(lambda c: c["src"] == "ar195", 1))

    # --- the cheap recipes
    put("2x tuned LegNet seeds", lg[:2])
    put(
        "LegNet x2 + best loop <=3M",
        lg[:2] + best(lambda c: c["src"] == "ar195" and c["params"] <= 3e6, 1),
    )
    put(
        "LegNet x2 + best 2 loop <=3M",
        lg[:2] + best(lambda c: c["src"] == "ar195" and c["params"] <= 3e6, 2),
    )
    put("best 3 loop <=3M", best(lambda c: c["src"] == "ar195" and c["params"] <= 3e6, 3))
    put("best 4 loop <=4M", best(lambda c: c["src"] == "ar195" and c["params"] <= 4e6, 4))
    put(
        "LegNet x2 + dilresnet + best loop <=3M",
        lg[:2]
        + best(lambda c: "dilresnet" in c["mid"], 1)
        + best(lambda c: c["src"] == "ar195" and c["params"] <= 3e6, 1),
    )

    # --- mid recipes
    put("best 4 loop, any size", best(lambda c: c["src"] == "ar195", 4))
    put("best 8 loop, any size", best(lambda c: c["src"] == "ar195", 8))
    put(
        "5x CAMEO (one seed each)",
        [
            sorted([c for c in cameo if k in c["mid"]], key=lambda c: -c["val_r"])[0]
            for k in ("densenet", "dilresnet", "hrnet", "pairpool")
        ],
    )
    put("all 10 cx181 (CAMEO + LegNet, 2 seeds)", [c for c in cands if c["src"] == "cx181"])
    put("LegNet x2 + best 4 loop any size", lg[:2] + best(lambda c: c["src"] == "ar195", 4))
    put(
        "LegNet x2 + CAMEO x4 + best 4 loop",
        lg[:2]
        + [
            sorted([c for c in cameo if k in c["mid"]], key=lambda c: -c["val_r"])[0]
            for k in ("densenet", "dilresnet", "hrnet", "pairpool")
        ]
        + best(lambda c: c["src"] == "ar195", 4),
    )
    put("3x evoloop arm1 (all of it)", [c for c in cands if c["src"] == "evoloop"])
    put("c1: loop archs under LegNet recipe, best 4", best(lambda c: c["src"] == "c1", 4))

    # --- the budget frontier, recomputed here so the member lists are printed
    print("[parameter-budget frontier, forward selection on validation only]")
    res["budget_frontier"] = []
    for B in (1e6, 2e6, 4e6, 8e6, 16e6, 32e6, 64e6):
        chosen, tot = [], 0
        rem = [c for c in cands if c["params"] <= B]
        while True:
            bestj, bestv = None, -2
            for c in rem:
                if tot + c["params"] > B:
                    continue
                s = chosen + [c]
                Pv = np.stack([m["vp"] for m in s], 1)
                A = np.concatenate([Pv, np.ones((len(yv), 1))], 1)
                w, _ = nnls(A, yv)
                v = pear(Pv @ w[:-1] + w[-1], yv)
                if v > bestv:
                    bestj, bestv = c, v
            if bestj is None:
                break
            if chosen:
                Pv = np.stack([m["vp"] for m in chosen], 1)
                A = np.concatenate([Pv, np.ones((len(yv), 1))], 1)
                w, _ = nnls(A, yv)
                if bestv <= pear(Pv @ w[:-1] + w[-1], yv) + 1e-5:
                    break
            chosen.append(bestj)
            tot += bestj["params"]
            rem.remove(bestj)
        r = score(chosen, f"BUDGET {B / 1e6:g}M")
        if r:
            res["budget_frontier"].append(r)

    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(f"[done] wrote {a.out}")


if __name__ == "__main__":
    main()
