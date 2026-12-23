"""Weight every candidate with a positive ElasticNetCV and let it decide who is in.

SELECTION IS THE FIT. ElasticNetCV with positive=True is fitted on the validation
predictions of ALL candidates at once; a member that does not reduce validation error gets
weight zero and is out. There is no greedy pass and no diversity filter on top.

WHY THE RESIDUAL-CORRELATION GATE WAS REMOVED. A low residual correlation has two causes
that look identical from the outside: a model can be interestingly different, or it can
simply be wrong in idiosyncratic ways. Large unstructured errors decorrelate from
everything, so a rule that rewards low correlation systematically promotes weak models.
This run produced the example: `var_i19` was the least-correlated model in the matrix
(0.766 against the strongest member) and also the weakest, and a gate framed around
decorrelation is an argument for including it. The least-squares fit has no such failure --
it only ever asks whether a column reduces error.

Diversity still matters, but it belongs in candidate GENERATION: distinct inductive biases,
different families, different input-processing mechanisms. The pairwise residual-correlation
matrix is therefore still computed and reported, as a DESCRIPTIVE check on whether the
candidates we generated are actually different from one another -- never as a filter.

The weights are fitted per cell on that cell's own validation predictions and applied
unchanged to every test set, with the plain mean kept as a control.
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
        "--max_members",
        type=int,
        default=0,
        help="kept only for provenance; ElasticNetCV decides membership and 0 means no cap",
    )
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

    # Every candidate is offered to the fit. Membership is whatever gets a non-zero weight
    # in at least one cell -- decided by validation error, not by a hand-set rule.
    val_all = np.stack([m["val"] for m in members])
    test_all = np.stack([m["test"] for m in members])
    blend_val = np.zeros_like(va_y)
    blend_test = np.zeros_like(te_y)
    info, enets, coefs = {}, {}, {}
    for j, c in enumerate(CELLS):
        tp, vp, nfo, enet = fit_elasticnet_stack(
            val_all[:, :, j], va_y[:, j], test_all[:, :, j], return_info=True, return_estimator=True
        )
        blend_val[:, j], blend_test[:, j] = vp, tp
        info[c], enets[c] = nfo, enet
        coefs[c] = np.asarray(enet.coef_, float)

    W = np.stack([coefs[c] for c in CELLS])  # (3, n_candidates)
    kept_idx = [i for i in range(len(members)) if np.abs(W[:, i]).max() > 0]
    chosen = [members[i] for i in kept_idx]
    print(f"\nElasticNetCV kept {len(chosen)} of {len(members)} candidates")
    print(f"{'member':<34}{'solo val r':>11}{'min':>9}" + "".join(f"{c:>10}" for c in CELLS))
    order = sorted(range(len(members)), key=lambda i: -np.abs(W[:, i]).max())
    for i in order:
        m = members[i]
        mark = "" if i in kept_idx else "   dropped (weight 0 in every cell)"
        print(
            f"{m['name'].replace('rx191_base_', '')[:33]:<34}{m['solo']:>11.4f}"
            f"{m['train_min']:>9.0f}" + "".join(f"{W[j, i]:>10.3f}" for j in range(3)) + mark
        )

    # DESCRIPTIVE ONLY. This says whether the candidates we generated are genuinely
    # different architectures; it does not decide membership. A low value can mean a model
    # is interestingly different or merely wrong in unstructured ways, and those are
    # indistinguishable here -- which is why the fit, not this matrix, does the selecting.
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
    print("\npairwise residual correlation on validation (descriptive, not a filter)")
    short = [n.replace("rx191_base_", "")[:13] for n in names]
    print(f"{'':<16}" + "".join(f"{x[:7]:>8}" for x in short))
    for i, x in enumerate(short):
        flag = "" if i in kept_idx else "  (dropped)"
        print(f"{x:<16}" + "".join(f"{R[i, jx]:>8.3f}" for jx in range(len(names))) + flag)
    kept_r = [R[i, jx] for i in kept_idx for jx in kept_idx if i < jx]
    if kept_r:
        print(
            f"\nmean residual r among KEPT members {np.mean(kept_r):.3f} "
            f"(all candidates {np.mean(R[np.triu_indices(len(members), 1)]):.3f})"
        )

    report = {
        "dir": a.dir,
        # Declared, deliberately not acted on, and now SAID so in the artefact. A knob that
        # is parsed and never appears anywhere is indistinguishable from one that was meant
        # to work; this project has shipped three of those.
        "max_members_requested": int(a.max_members) or None,
        "max_members_enforced": False,
        "cell_for_solo_ordering": a.cell,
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
        "selection": "positive ElasticNetCV over all candidates; no greedy pass, no gate",
        "weights": {
            c: {members[i]["name"]: float(W[j, i]) for i in range(len(members))}
            for j, c in enumerate(CELLS)
        },
        "dropped": [members[i]["name"] for i in range(len(members)) if i not in kept_idx],
        "stack": {c: info[c] for c in CELLS},
        "val_r": {c: pear(blend_val[:, j], va_y[:, j]) for j, c in enumerate(CELLS)},
        "test_r": {c: pear(blend_test[:, j], te_y[:, j]) for j, c in enumerate(CELLS)},
        "mean_control_test_r": {
            c: pear(test_all[kept_idx][:, :, j].mean(0), te_y[:, j]) for j, c in enumerate(CELLS)
        },
        "mean_control_all_candidates": {
            c: pear(test_all[:, :, j].mean(0), te_y[:, j]) for j, c in enumerate(CELLS)
        },
    }
    report["test_r_mean"] = float(np.mean(list(report["test_r"].values())))
    report["val_r_mean"] = float(np.mean(list(report["val_r"].values())))

    # The same blend, applied unchanged to every panel set the members carry.
    #
    # The matrix handed to enet.predict is over EVERY candidate, in the order the fit saw
    # them -- not over `chosen`. The estimator was fitted on all `len(members)` columns, so a
    # matrix of the kept ones is a different number of features and sklearn refuses it
    # outright: `X has 4 features, but ElasticNetCV is expecting 6`. Since membership here IS
    # a zero weight, the dropped columns contribute exactly nothing and keeping them is both
    # correct and the only shape the fit accepts. (Stacking `chosen` raised on every run in
    # which the fit dropped anything -- i.e. the normal case -- after the whole table had
    # printed and before a single artefact was written.)
    panel = {}
    common = set.intersection(*[set(m["extra"]) for m in members]) if members else set()
    for key in sorted(common):
        sname = key[len("test_pred_") :]
        shapes = {m["extra"][key].shape for m in members}
        if len(shapes) != 1:
            # Members that disagree on a panel set's row count cannot be blended on it. This
            # is the guard that used to compare np.stack's own trailing shape to member 0's,
            # which is equal by construction and could never fire.
            print(f"  panel {sname}: members disagree on shape {shapes}; skipped", flush=True)
            continue
        X = np.stack([m["extra"][key] for m in members])
        if X.shape[0] != W.shape[1]:
            raise SystemExit(
                f"panel {sname}: {X.shape[0]} member columns against {W.shape[1]} fitted "
                "weights; the blend would be applied to the wrong members"
            )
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
