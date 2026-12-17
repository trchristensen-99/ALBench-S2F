"""Hsu's Multiple Comparisons with the Best, on the acquisition arms we already have.

The open question from the meeting was how to say which strategy is best without either
inflating the error rate by testing all pairs, or picking the winner first and then testing
it, which is not valid because the hypothesis was formed from the data.

MCB answers exactly that. For each strategy i it gives a simultaneous interval for
mu_i - max_{j != i} mu_j, the gap to the best of the others. The intervals hold without
knowing in advance which strategy is best, and they adjust for about k-1 comparisons rather
than k(k-1)/2, so they are more powerful than all-pairwise. What comes out is a SET of
strategies that cannot be distinguished from the best, with coverage at least 1-alpha.

Two things this implementation takes seriously, both from the same discussion:

  THE REPLICATE IS A RUN, not a model trained on an acquired set. Models retrained on one
  acquired set are technical replicates: they measure how noisy the training is, not how
  much the acquired set would move under a different seed. Here a replicate is a pool
  replicate (rep1/rep2/rep3), which is an independently drawn pool AND selection, and the
  members within it are averaged to one number first.

  THE DESIGN IS PAIRED. Every strategy is evaluated on the same replicate index, so
  replicate is a block and the comparison is on within-block differences. Pool-to-pool
  variation is the largest noise term we have measured (sd 0.020 on OOD at 60k against 0.0105
  for seeds), so pairing removes most of it.

The critical value is the one-sided Dunnett value for k-1 comparisons. It is computed here by
simulation rather than from a table, because the table only covers round alphas and equal n.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def dunnett_one_sided(
    k: int, df: int, alpha: float = 0.05, n_sim: int = 200_000, seed: int = 0
) -> float:
    """One-sided Dunnett critical value for k-1 comparisons against a control.

    Simulated: the equicorrelated (rho = 1/2) multivariate t that Dunnett's value comes from
    is what a paired design produces, and simulating it avoids interpolating a printed table.
    """
    rng = np.random.default_rng(seed)
    m = k - 1
    if m < 1:
        return 0.0
    z = rng.standard_normal((n_sim, m))
    z0 = rng.standard_normal((n_sim, 1))
    # Equicorrelated with rho = 1/2, the structure of all-vs-one differences.
    num = (z + z0) / np.sqrt(2.0)
    chi = rng.chisquare(df, size=(n_sim, 1)) / df
    t = num / np.sqrt(chi)
    return float(np.quantile(t.max(axis=1), 1.0 - alpha))


def mcb(scores: dict[str, dict[int, float]], alpha: float = 0.05) -> dict:
    """scores[strategy][replicate] -> one number. Returns the MCB intervals."""
    strategies = sorted(scores)
    reps = sorted(set.intersection(*[set(v) for v in scores.values()]))
    if len(reps) < 2:
        raise SystemExit("mcb: need at least 2 shared replicates")
    X = np.array([[scores[s][r] for r in reps] for s in strategies])  # (k, R)
    k, R = X.shape

    # Paired: the error term is the spread of WITHIN-REPLICATE differences, not of raw
    # scores, which is what makes the block design pay.
    means = X.mean(1)
    resid = X - means[:, None] - X.mean(0)[None, :] + X.mean()
    df = (k - 1) * (R - 1)
    mse = float((resid**2).sum() / df) if df > 0 else float("nan")
    se_diff = float(np.sqrt(2.0 * mse / R))
    d = dunnett_one_sided(k, df, alpha)

    out = {
        "strategies": strategies,
        "replicates": reps,
        "df": df,
        "mse": mse,
        "se_diff": se_diff,
        "dunnett": d,
        "alpha": alpha,
        "intervals": {},
    }
    for i, s in enumerate(strategies):
        other = float(np.max(np.delete(means, i)))
        gap = float(means[i] - other)
        lo, hi = min(0.0, gap - d * se_diff), max(0.0, gap + d * se_diff)
        out["intervals"][s] = {
            "mean": float(means[i]),
            "gap_to_best_other": gap,
            "lo": lo,
            "hi": hi,
            "can_be_best": hi > 0,
        }
    out["best_set"] = [s for s in strategies if out["intervals"][s]["can_be_best"]]
    return out


GROUP = "rule"


def load_cells(root: str, pattern: str) -> dict[str, dict[int, float]]:
    """A cell is <composition>_<size>_<rule>_rep<R>; the strategy is the rule."""
    per = defaultdict(dict)
    for d in sorted(glob.glob(f"{root}/{pattern}")):
        b = os.path.basename(d)
        if "_rep" not in b:
            continue
        head, rep = b.rsplit("_rep", 1)
        # Cell names are <composition>_<size>_<rule>, and compositions contain underscores
        # (motif_shared_core), so splitting on "_" and taking a fixed slice merges distinct
        # compositions into one group. Split on the SIZE field instead, which is the only
        # all-digit token, and let --group pick which side names the strategy.
        parts = head.split("_")
        size_i = next((i for i, t in enumerate(parts) if t.isdigit()), None)
        if size_i is None:
            comp, rule = head, head
        else:
            comp = "_".join(parts[:size_i])
            rule = "_".join(parts[size_i + 1 :]) or "none"
        key = comp if GROUP == "composition" else rule
        vals = []
        for m in glob.glob(f"{d}/**/*_meta.json", recursive=True):
            try:
                j = json.load(open(m))
            except Exception:
                continue
            rep_d = j.get("report") or {}
            v = rep_d.get(ENDPOINT, rep_d.get(f"test_{ENDPOINT}"))
            if isinstance(v, dict):
                v = v.get("r_mean")
            if isinstance(v, (int, float)) and np.isfinite(v):
                vals.append(float(v))
        if vals:
            # Members within one replicate are averaged FIRST: they are technical
            # replicates and must not be counted as independent runs.
            per[key][int(rep)] = float(np.mean(vals))
    return dict(per)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/grid/koo/home/christen/nov25_extra/outputs/pm126")
    ap.add_argument("--pattern", default="*_300000_*_rep*")
    ap.add_argument("--endpoint", default="ood")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument(
        "--group",
        default="rule",
        choices=("rule", "composition"),
        help="which field names the strategy being compared",
    )
    a = ap.parse_args()
    ENDPOINT = a.endpoint
    GROUP = a.group

    sc = load_cells(a.root, a.pattern)
    sc = {s: v for s, v in sc.items() if len(v) >= 2}
    if len(sc) < 2:
        raise SystemExit(f"mcb: fewer than two strategies with replicates in {a.root}")
    res = mcb(sc, a.alpha)
    print(
        f"endpoint {ENDPOINT} | {len(res['strategies'])} strategies | "
        f"replicates {res['replicates']} | df {res['df']}"
    )
    print(
        f"paired se of a difference {res['se_diff']:.4f} | "
        f"one-sided Dunnett {res['dunnett']:.3f} at alpha {a.alpha}\n"
    )
    print(f"{'strategy':<28}{'mean':>9}{'gap to best other':>19}{'interval':>22}")
    for s in sorted(res["strategies"], key=lambda x: -res["intervals"][x]["mean"]):
        it = res["intervals"][s]
        mark = "  in the best set" if it["can_be_best"] else "  NOT the best"
        print(
            f"{s:<28}{it['mean']:>9.4f}{it['gap_to_best_other']:>19.4f}"
            f"   [{it['lo']:+.4f}, {it['hi']:+.4f}]{mark}"
        )
    print(f"\nset of strategies not distinguishable from the best: {res['best_set']}")
    print("Any strategy whose interval lies entirely below zero is confidently not the best.")
    json.dump(res, open(f"/tmp/mcb_{ENDPOINT}.json", "w"), indent=1)
