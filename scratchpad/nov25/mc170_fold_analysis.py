"""Joint vs separate oracle ensembles, decided from the per-fold predictions already stored.

Why this exists: the labelling decision for the 3.2M library is one multi-cell oracle ensemble
or two independent single-cell ones. The stored eval sidecars keep the (10, N) per-fold matrix
for BOTH cells, so the ensemble-size and fold-pairing questions are a re-indexing, not a GPU run.

What the stored data is, and what it therefore can and cannot answer:

  oracle_v3 (K562) and oracle_v3_hepg2 are TWO SEPARATELY TRAINED single-output ensembles that
  share one chromosome-CV fold map, one recipe and one head architecture. So the store already
  IS the separate arm. There is no stored joint (dual-output) oracle, and this script does not
  invent one: what it measures instead is (i) how much a member is worth per cell, which sets
  the price of halving the members per cell, and (ii) whether pairing the two cells' predictions
  from the SAME fold index beats pairing them across fold indices. (ii) is the data-split part
  of the error cancellation a true joint model would get; a shared trunk would add a weight-
  sharing part on top, so (ii) is a LOWER BOUND on the joint advantage for the difference, never
  an upper one.

  ROUTE MATTERS. On synthetic sets every fold is clean, so leave-one-fold-out is honest. On the
  oof sets (genomic, ood) the eval rows are held-out-chromosome rows that sit in ONE oracle fold;
  the other nine trained on them. Those sets are reported with the contamination flagged rather
  than dropped, because this project's conclusions have repeatedly differed by endpoint.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

N_FOLDS = 10


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    a, b = a[m], b[m]
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    d = d[np.isfinite(d)]
    return float(np.sqrt((d**2).mean())) if d.size else float("nan")


def lofo_curve(F: np.ndarray, rng: np.random.Generator, sizes, draws: int) -> dict:
    """r(mean of M other folds, held-out fold), averaged over held-out fold and draw."""
    out = {}
    for M in sizes:
        rs, es = [], []
        for t in range(N_FOLDS):
            others = np.array([f for f in range(N_FOLDS) if f != t])
            for _ in range(draws):
                S = rng.choice(others, size=M, replace=False)
                p = F[S].mean(0)
                rs.append(pearson(p, F[t]))
                es.append(rmse(p, F[t]))
        out[M] = {"r": float(np.nanmean(rs)), "rmse": float(np.nanmean(es))}
    return out


def pairing_test(K: np.ndarray, H: np.ndarray, M: int, rng, draws: int) -> dict:
    """Equal members per cell: does taking both cells from the SAME folds help the difference?

    matched   -- M folds, both cells read from those same M fold indices (what one dual-output
                 model per fold would give, minus the weight sharing).
    unmatched -- M folds for K562 and M DISJOINT folds for HepG2 (two independent ensembles).
    Member count per cell is M in both arms, so any gap is error cancellation, not ensemble size.
    """
    res = {k: [] for k in ("matched_r", "unmatched_r", "matched_rmse", "unmatched_rmse")}
    for _ in range(draws):
        t = int(rng.integers(N_FOLDS))
        pool = np.array([f for f in range(N_FOLDS) if f != t])
        if len(pool) < 2 * M:
            continue
        perm = rng.permutation(pool)
        S1, S2 = perm[:M], perm[M : 2 * M]
        tgt = K[t] - H[t]
        dm = K[S1].mean(0) - H[S1].mean(0)
        du = K[S1].mean(0) - H[S2].mean(0)
        res["matched_r"].append(pearson(dm, tgt))
        res["unmatched_r"].append(pearson(du, tgt))
        res["matched_rmse"].append(rmse(dm, tgt))
        res["unmatched_rmse"].append(rmse(du, tgt))
    out = {k: float(np.nanmean(v)) if v else float("nan") for k, v in res.items()}
    d = np.array(res["matched_r"]) - np.array(res["unmatched_r"])
    d = d[np.isfinite(d)]
    out["delta_r"] = float(d.mean()) if d.size else float("nan")
    out["delta_se"] = float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else float("nan")
    out["frac_matched_wins"] = float((d > 0).mean()) if d.size else float("nan")
    return out


def budget_test(K: np.ndarray, H: np.ndarray, B: int, rng, draws: int) -> dict:
    """Fixed model budget B. Joint: B models, both cells each -> B members per cell.
    Separate: B models split into B/2 single-cell models per cell.
    Scored against a held-out fold pair not used by either arm."""
    assert B % 2 == 0
    acc = {}
    for _ in range(draws):
        t = int(rng.integers(N_FOLDS))
        pool = np.array([f for f in range(N_FOLDS) if f != t])
        if len(pool) < B:
            continue
        S = rng.permutation(pool)[:B]
        S1, S2 = S[: B // 2], S[B // 2 :]
        pairs = {
            "joint_k562": (K[S].mean(0), K[t]),
            "sep_k562": (K[S1].mean(0), K[t]),
            "joint_hepg2": (H[S].mean(0), H[t]),
            "sep_hepg2": (H[S2].mean(0), H[t]),
            "joint_diff": (K[S].mean(0) - H[S].mean(0), K[t] - H[t]),
            "sep_diff": (K[S1].mean(0) - H[S2].mean(0), K[t] - H[t]),
        }
        for k, (p, g) in pairs.items():
            acc.setdefault(k + "_r", []).append(pearson(p, g))
            acc.setdefault(k + "_rmse", []).append(rmse(p, g))
    out = {k: float(np.nanmean(v)) for k, v in acc.items()}
    # The two arms are evaluated on the SAME draw, so the per-draw difference is paired and its
    # standard error is the honest one. An unpaired SE would be dominated by which fold was held
    # out and would hide a gap that is consistent draw by draw.
    for what in ("k562", "hepg2", "diff"):
        d = np.array(acc[f"joint_{what}_r"]) - np.array(acc[f"sep_{what}_r"])
        d = d[np.isfinite(d)]
        out[f"delta_{what}_r"] = float(d.mean()) if d.size else float("nan")
        out[f"delta_{what}_se"] = (
            float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else float("nan")
        )
        out[f"delta_{what}_frac_joint_wins"] = float((d > 0).mean()) if d.size else float("nan")
    return out


def residual_corr(K: np.ndarray, H: np.ndarray) -> dict:
    """Is a fold's K562 error correlated with its HepG2 error? That correlation is the whole
    mechanism by which a joint ensemble could sharpen the difference."""
    rs = []
    for t in range(N_FOLDS):
        o = [f for f in range(N_FOLDS) if f != t]
        rs.append(pearson(K[t] - K[o].mean(0), H[t] - H[o].mean(0)))
    return {
        "mean_within_fold_residual_r": float(np.nanmean(rs)),
        "per_fold": [round(x, 4) for x in rs],
    }


def analyse(path: Path, draws: int, seed: int) -> dict:
    d = np.load(path, allow_pickle=True)
    if "k562_folds" not in d.files:
        return {"set": path.name, "skipped": "no k562_folds (paired schema)"}
    K = np.asarray(d["k562_folds"], np.float64)
    H = np.asarray(d["hepg2_folds"], np.float64)
    rng = np.random.default_rng(seed)
    src = (
        np.asarray(d["k562_source"]) if "k562_source" in d.files else np.zeros(K.shape[1], np.int8)
    )
    route = "oof" if (src != 0).any() else "ensemble"
    out = {
        "set": path.name.replace("_oracle.multicell.npz", ""),
        "n": int(K.shape[1]),
        "route": route,
        "contaminated": route == "oof",
        "k562_lofo": lofo_curve(K, rng, [1, 2, 4, 5, 9], draws),
        "hepg2_lofo": lofo_curve(H, rng, [1, 2, 4, 5, 9], draws),
        "residual_corr": residual_corr(K, H),
        "std_corr": pearson(d["k562_std"], d["hepg2_std"]) if "k562_std" in d.files else None,
        "label_corr_k_h": pearson(d["k562_label"], d["hepg2_label"]),
        "pairing_M2": pairing_test(K, H, 2, rng, draws * 10),
        "pairing_M4": pairing_test(K, H, 4, rng, draws * 10),
        "budget_B4": budget_test(K, H, 4, rng, draws * 10),
        "budget_B8": budget_test(K, H, 8, rng, draws * 10),
    }
    if "true_label" in d.files:
        tl = np.asarray(d["true_label"], np.float64)
        out["vs_true_label"] = {
            "r_k562_ens10": pearson(d["k562_ens"], tl),
            "r_k562_routed_label": pearson(d["k562_label"], tl),
            "r_hepg2_ens10": pearson(d["hepg2_ens"], tl),
            "note": "true_label is the measured K562 MPRA value; there is no HepG2 measurement "
            "on these rows, so the DIFFERENCE cannot be scored against truth anywhere.",
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=os.environ.get("ALBENCH_EVAL_MULTICELL", ""))
    ap.add_argument(
        "--sets", default="genomic,ood,random_32k,sub_high,dinuc_shuffle,gc_sweep,ins_low,inversion"
    )
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--seed", type=int, default=170)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    ed = Path(a.eval_dir)
    if not ed.is_dir():
        raise SystemExit(f"eval dir not found: {ed} (set ALBENCH_EVAL_MULTICELL or --eval-dir)")
    rows = []
    for name in a.sets.split(","):
        p = ed / f"{name}_oracle.multicell.npz"
        if not p.exists():
            p = ed / f"{name}.multicell.npz"
        if not p.exists():
            print(f"missing: {name}")
            continue
        r = analyse(p, a.draws, a.seed)
        rows.append(r)
        print(json.dumps(r), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
