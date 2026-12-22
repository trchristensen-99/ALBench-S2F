"""Assemble one arm's heterogeneous ensemble by MARGINAL contribution, then weight it.

Two rules this follows, both of them corrections to things that look reasonable and are not:

  SELECT ON WHAT A MEMBER ADDS, not on how good it is alone. Members are added greedily by
  the validation r of the ensemble WITH the candidate in it, and a candidate is rejected
  when its residuals are nearly the same as the current ensemble's -- correlation above the
  threshold -- because a member that is wrong in the same places adds nothing to blend over
  however high its solo score is.

  DO NOT SELECT ON PREDICTION UNCERTAINTY. Spread across members tracks how hard a sequence
  is, not how much a member contributes, so a bank chosen that way fills up with models that
  agree about easy rows and disagree about noisy ones.

Weighting is the project's canonical positive ElasticNetCV stack, fitted per cell on that
cell's own validation predictions and applied unchanged to every test set, so a member that
earns no weight is dropped by the fit rather than by hand.

The greedy path is recorded in full -- what was offered, what was taken, what was refused
and why -- because "the ensemble is these five models" is not reproducible and the path is.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

CELLS = ("K562", "HepG2", "SKNSH")


def pear(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/grid/wsbs/home_norepl/christen/ALBench-S2F")
    ap.add_argument("--dir", required=True, help="directory of member npz + _meta.json")
    ap.add_argument("--data", required=True, help="the arm's training npz, for val_y / test_y")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--max_resid_r",
        type=float,
        default=0.9,
        help="refuse a candidate whose residuals correlate with the ensemble's above this",
    )
    ap.add_argument("--max_members", type=int, default=12)
    ap.add_argument(
        "--cell",
        default="mean",
        help="which cell's validation r drives the greedy order: K562|HepG2|SKNSH|mean",
    )
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    from albench.ensemble.stack import fit_elasticnet_stack

    z = np.load(a.data, allow_pickle=True)
    va_y = np.asarray(z["val_y"], np.float64)
    te_y = np.asarray(z["test_y"], np.float64)

    members = []
    for meta in sorted(glob.glob(f"{a.dir}/**/*_meta.json", recursive=True)):
        npz = meta.replace("_meta.json", ".npz")
        if not os.path.exists(npz):
            continue
        j = json.load(open(meta))
        # A member whose schedule was cut short is not on the same scale as the rest and
        # must not be blended in silently.
        if j.get("epochs_requested") and j.get("epochs_reached") != j["epochs_requested"]:
            print(
                f"  SKIP {os.path.basename(npz)}: {j.get('epochs_reached')} of "
                f"{j['epochs_requested']} epochs",
                flush=True,
            )
            continue
        d = np.load(npz, allow_pickle=True)
        if d["val_pred"].shape != va_y.shape:
            print(f"  SKIP {os.path.basename(npz)}: val_pred {d['val_pred'].shape}", flush=True)
            continue
        members.append(
            {
                "name": os.path.basename(meta).replace("_meta.json", ""),
                "arch": j.get("arch") or j.get("arm") or "unknown",
                "train_min": round((j.get("train_time_sec") or 0) / 60, 1),
                "n_params": j.get("n_params"),
                "n_train": j.get("n_train"),
                "val": np.asarray(d["val_pred"], np.float64),
                "test": np.asarray(d["test_pred"], np.float64),
                "npz": npz,
                "extra": {k: np.asarray(d[k]) for k in d.files if k.startswith("test_pred_")},
                "oracle": {k: np.asarray(d[k]) for k in d.files if k.startswith("oracle_")},
            }
        )
    if not members:
        raise SystemExit(f"no usable members in {a.dir}")
    print(f"{len(members)} candidate members in {a.dir}")

    cols = list(CELLS)
    cidx = None if a.cell == "mean" else cols.index(a.cell)

    def score(p: np.ndarray) -> float:
        rs = [pear(p[:, j], va_y[:, j]) for j in range(3)]
        return float(np.mean(rs)) if cidx is None else rs[cidx]

    for m in members:
        m["solo"] = score(m["val"])
    members.sort(key=lambda m: -m["solo"])
    print(
        "  solo val r: "
        + ", ".join(f"{m['name'].split('_')[-2]}={m['solo']:.4f}" for m in members[:8])
    )

    chosen = [members[0]]
    path = [
        {"step": 1, "added": members[0]["name"], "val_r": members[0]["solo"], "reason": "best solo"}
    ]
    refused = []
    while len(chosen) < a.max_members:
        cur = np.mean([m["val"] for m in chosen], 0)
        cur_res = va_y - cur
        best, best_r, best_rr = None, score(cur), None
        for m in members:
            if m in chosen:
                continue
            # Residual correlation, averaged over the three cells: a member that errs where
            # the ensemble already errs cannot be blended into an improvement.
            rr = float(np.mean([pear(cur_res[:, j], (va_y - m["val"])[:, j]) for j in range(3)]))
            if rr > a.max_resid_r:
                refused.append({"name": m["name"], "resid_r": rr, "solo": m["solo"]})
                continue
            cand = score(np.mean([x["val"] for x in chosen] + [m["val"]], 0))
            if cand > best_r:
                best, best_r, best_rr = m, cand, rr
        if best is None:
            break
        chosen.append(best)
        path.append(
            {
                "step": len(chosen),
                "added": best["name"],
                "val_r": best_r,
                "resid_r_with_ensemble": best_rr,
                "solo": best["solo"],
            }
        )
        print(f"  + {best['name']}  val r {best_r:.4f}  resid_r {best_rr:.3f}", flush=True)

    # ---- weight the chosen set, per cell, on that cell's own validation predictions ----
    val_X = np.stack([m["val"] for m in chosen])  # (M, n_val, 3)
    test_X = np.stack([m["test"] for m in chosen])
    blend_val = np.zeros_like(va_y)
    blend_test = np.zeros_like(te_y)
    info = {}
    enets = {}
    for j, c in enumerate(CELLS):
        tp, vp, nfo, enet = fit_elasticnet_stack(
            val_X[:, :, j], va_y[:, j], test_X[:, :, j], return_info=True, return_estimator=True
        )
        blend_val[:, j], blend_test[:, j] = vp, tp
        info[c] = nfo
        enets[c] = enet

    # Pairwise residual correlation across EVERY candidate, not just the chosen ones. Two
    # members that err in the same places cannot be blended into an improvement however good
    # each looks alone, and this matrix is the direct test of whether the distilled CAMEO
    # students are near-duplicates of one another.
    names = [m["name"] for m in members]
    R = np.ones((len(members), len(members)))
    for i, mi in enumerate(members):
        for jx in range(i + 1, len(members)):
            v = float(
                np.mean(
                    [
                        pear((va_y - mi["val"])[:, c], (va_y - members[jx]["val"])[:, c])
                        for c in range(3)
                    ]
                )
            )
            R[i, jx] = R[jx, i] = v
    print("\npairwise residual correlation on validation (mean over the 3 cells)")
    short = [n.replace("rx191_base_", "")[:13] for n in names]
    print(f"{'':<16}" + "".join(f"{x[:7]:>8}" for x in short))
    for i, x in enumerate(short):
        print(f"{x:<16}" + "".join(f"{R[i, jx]:>8.3f}" for jx in range(len(names))))
    print(
        "\ncost per run (this corpus): "
        + ", ".join(
            f"{s_[0]} {s_[1]:.0f} min" for s_ in [(m["arch"], m["train_min"]) for m in members]
        )
    )

    report = {
        "dir": a.dir,
        "n_candidates": len(members),
        "candidates": [
            {
                "name": m["name"],
                "arch": m["arch"],
                "solo_val_r": m["solo"],
                "train_min": m["train_min"],
                "n_params": m["n_params"],
            }
            for m in members
        ],
        "pairwise_residual_r": {"names": names, "matrix": R.tolist()},
        "n_chosen": len(chosen),
        "chosen": [m["name"] for m in chosen],
        "archs": [m["arch"] for m in chosen],
        # If the ensemble that wins cannot be afforded on every later arm, that is a finding
        # about the study design and not a logistics note, so the cost travels with the set.
        "chosen_train_min": {m["arch"]: m["train_min"] for m in chosen},
        "chosen_total_gpu_hours_per_arm": round(sum(m["train_min"] for m in chosen) / 60, 2),
        "greedy_path": path,
        "refused_for_residual_correlation": refused,
        "max_resid_r": a.max_resid_r,
        "stack": {c: info[c] for c in CELLS},
        "val_r": {c: pear(blend_val[:, j], va_y[:, j]) for j, c in enumerate(CELLS)},
        "test_r": {c: pear(blend_test[:, j], te_y[:, j]) for j, c in enumerate(CELLS)},
        "mean_control_test_r": {
            c: pear(test_X[:, :, j].mean(0), te_y[:, j]) for j, c in enumerate(CELLS)
        },
    }
    report["test_r_mean"] = float(np.mean(list(report["test_r"].values())))
    report["val_r_mean"] = float(np.mean(list(report["val_r"].values())))

    # The same blend, applied unchanged to every panel set the members carry.
    panel = {}
    common = set.intersection(*[set(m["extra"]) for m in chosen]) if chosen else set()
    for key in sorted(common):
        sname = key[len("test_pred_") :]
        X = np.stack([m["extra"][key] for m in chosen])
        if X.shape[1:] != chosen[0]["extra"][key].shape:
            continue
        p = np.stack([enets[c].predict(X[:, :, j].T) for j, c in enumerate(CELLS)], 1)
        panel[key] = p.astype(np.float32)
        ok = chosen[0]["oracle"].get(f"oracle_{sname}")
        if ok is not None and len(ok) == len(p):
            report.setdefault("panel_r_K562", {})[sname] = pear(p[:, 0], ok)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        a.out,
        val_pred=blend_val.astype(np.float32),
        test_pred=blend_test.astype(np.float32),
        **panel,
        **{f"oracle_{k[len('oracle_') :]}": v for k, v in chosen[0]["oracle"].items()},
    )
    json.dump(report, open(a.out.replace(".npz", "") + "_meta.json", "w"), indent=1, default=str)
    print(
        f"\nensemble of {len(chosen)}: val r mean {report['val_r_mean']:.4f} | "
        f"test "
        + " ".join(f"{c} {report['test_r'][c]:.4f}" for c in CELLS)
        + f" | mean {report['test_r_mean']:.4f}"
    )
    print(
        f"  plain-mean control test r mean "
        f"{np.mean(list(report['mean_control_test_r'].values())):.4f}"
    )
    print("DONE_RX191_ENSEMBLE")


if __name__ == "__main__":
    main()
