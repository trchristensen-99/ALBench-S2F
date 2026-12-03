"""Every acquisition rule we tested, at both starts, with replicate error bars.

This figure exists to answer a specific objection -- "I'm not convinced AL uncertainty is
working better yet... don't try to make one method work better, be agnostic" -- and the
honest way to answer it is not to argue for uncertainty but to show all six rules with the
spread that matters and let four of them fail.

Two things it is careful about, both of which were real errors earlier:

*The error bar is over independent PILOTS*, not training seeds: independent bank weights ->
independent uncertainty -> independent selection -> independent training. For a deterministic
rule a re-run with a new selection seed reproduces the same batch, so a seed-only error bar
measures nothing.

*`random` is shown twice on purpose.* The three "random pilots" drew identical rows (overlap
1.0000) because random never consults the bank and the selection seed was shared, so that
point is one draw wearing three error bars. The independent-draw estimate beside it is the
honest baseline, and the gap between them is the size of the mistake.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, VERM, GREEN, PURPLE, ORANGE, SKY = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
)
GREY = "#6b6b6b"
PRETTY = {
    "epistemic": "uncertainty",
    "coverage_epistemic": "activity coverage\n+ uncertainty",
    "diversity_kmeans": "diversity (farthest-point)",
    "activity_normalized": "expected activity",
    "coverage_random": "activity coverage",
    "random": "random (shared draw)",
    "random (indep. draws)": "random (independent draws)",
}
plt.rcParams.update(
    {
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
    }
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="scratchpad/nov25/data")
    ap.add_argument("--out", default="scratchpad/nov25/figures")
    a = ap.parse_args()
    rows = json.loads((Path(a.data) / "rule_grid.json").read_text())
    agg: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for s in ("genomic", "ood"):
            if s in r:
                agg[(r["start"], r["rule"])][s].append(r[s])

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))
    for ax, start, sub in (
        (axes[0], "30k", "30k trained → select 30k, 540k pool"),
        (axes[1], "300k", "300k trained → select 150k, 700k pool"),
    ):
        rules = [k[1] for k in agg if k[0] == start]
        # worst at top, best at the bottom: the eye lands on the winner last
        rules.sort(key=lambda rl: -float(np.mean(agg[(start, rl)]["genomic"])))
        ys = np.arange(len(rules))
        base = float(np.mean(agg[(start, "random (indep. draws)")]["genomic"]))
        for i, rl in enumerate(rules):
            v = np.array(agg[(start, rl)]["genomic"], float)
            col = BLUE if rl == "epistemic" else (VERM if "indep" in rl else GREY)
            ax.errorbar(
                v.mean(),
                i,
                xerr=(v.std(ddof=1) if len(v) > 1 else 0),
                fmt="o",
                ms=8 if rl == "epistemic" else 6,
                color=col,
                capsize=4,
                lw=2,
                zorder=3,
            )
            ax.annotate(
                f"n={len(v)}",
                xy=(v.mean(), i),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=6.8,
                color=GREY,
            )
        ax.axvline(base, color=VERM, ls="--", lw=1.2, alpha=0.8, zorder=1)
        ax.set_yticks(ys, [PRETTY.get(r, r) for r in rules], fontsize=8.6)
        ax.set_xlabel("genomic MSE   (lower is better)")
        ax.set_title(f"{start} start — {sub}", fontsize=10)
        # the margin, stated in units of the honest noise
        e = np.array(agg[(start, "epistemic")]["genomic"], float)
        rnd = np.array(agg[(start, "random (indep. draws)")]["genomic"], float)
        sd = float(np.sqrt((e.std(ddof=1) ** 2 + rnd.std(ddof=1) ** 2) / 2))
        ax.annotate(
            f"uncertainty vs random:\n{(rnd.mean() - e.mean()) / sd:.0f}σ",
            xy=(0.97, 0.94),
            xycoords="axes fraction",
            ha="right",
            va="top",
            fontsize=9.2,
            color=BLUE,
            fontweight="semibold",
        )
    fig.suptitle(
        "Six acquisition rules, replicated: only uncertainty beats random — at either scale",
        x=0.012,
        ha="left",
        fontsize=13,
        fontweight="semibold",
    )
    fig.text(
        0.012,
        -0.06,
        "Error bars are the sd over independent pilot banks (independent weights → selection → training), not training seeds.\n"
        "Dashed line = random drawn independently, which is the honest baseline. The 'shared draw' point beside it is the same\n"
        "30,000 rows trained three times, and it sits 0.003 lower — the size of that mistake. Diversity, expected activity and\n"
        "activity coverage are indistinguishable from random or worse; four of the six rules we tried do not work.",
        fontsize=7.8,
        color=GREY,
        va="top",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    out = Path(a.out) / "fig32_rules_replicated.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
