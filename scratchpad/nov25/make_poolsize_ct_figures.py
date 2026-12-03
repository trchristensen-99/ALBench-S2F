"""Two figures for the meeting: how big the candidate pool should be, and the new
cell-type endpoints.

Both are drawn from JSON that other scripts wrote, so the figure never recomputes a number
and cannot quietly disagree with the table it illustrates.

The one thing this file insists on: a rung whose acquisition did not score the whole pool
is NOT drawn as that rung. `diversity_kmeans` at 1.5M scored a 600,000 uniform subsample,
which makes it a valid 600k point wearing a 1.5M label -- it is drawn hollow, at the size
actually scored, and said so in the caption. Plotting it where its name says would invent a
saturation point.

    python scratchpad/nov25/make_poolsize_ct_figures.py --data scratchpad/nov25/data --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Okabe-Ito, light-surface safe (yellow omitted: it fails contrast on white). Assigned in a
# fixed order per rule, so a rule keeps its colour when a panel drops one.
BLUE, VERM, GREEN, PURPLE, ORANGE, SKY = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
)
GREY = "#6b6b6b"
RULE_COLOR = {
    "epistemic": BLUE,
    "random": GREY,
    "random_draw": "#8c6d1f",
    "diversity_kmeans": GREEN,
    "coverage_epistemic": PURPLE,
    "coverage_random": ORANGE,
    "activity_normalized": VERM,
}
RULE_LABEL = {
    "epistemic": "uncertainty",
    "random": "random (control)",
    "random_draw": "random, independent draws",
    "diversity_kmeans": "diversity (farthest-point)",
    "coverage_epistemic": "activity coverage + unc.",
    "coverage_random": "activity coverage",
    "activity_normalized": "expected activity",
}
# Measured pilot sd for the headline rule at each start, from the three-pilot replications.
PILOT_SD = {30000: 0.0017, 300000: 0.0005}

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
        "grid.linewidth": 0.6,
        "legend.frameon": False,
    }
)


def fig_poolsize(rows: list[dict], out: Path) -> None:
    """How many candidates should acquisition choose from, as the corpus grows?"""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))

    # Say what the arm actually does. "30k seed" alone left it ambiguous how many sequences
    # the rule is choosing, which is the number that makes the x-axis interpretable.
    for col, (start, seedlab) in enumerate(
        [(30000, "30k trained → select 30k → 60k"), (300000, "300k trained → select 150k → 450k")]
    ):
        for row, (metric, mlab) in enumerate(
            [("genomic", "genomic"), ("ood", "high-activity designed")]
        ):
            ax = axes[row][col]
            sub = [r for r in rows if r["start"] == start and metric in r]
            # Three rules dropped for legibility: they sit on top of random and the
            # panel reads as a tangle. coverage_epistemic / activity_normalized are in
            # fig32 with proper error bars, and random_draw is folded into `random`.
            DROP = {"coverage_epistemic", "activity_normalized", "random_draw"}
            rules = sorted({r["rule"] for r in sub} - DROP, key=lambda x: (x != "epistemic", x))
            for rule in rules:
                pts: dict[int, list[float]] = {}
                hollow: dict[int, float] = {}
                for r in (x for x in sub if x["rule"] == rule):
                    # Draw a capped rung at the size it actually scored, not its name.
                    cap = r.get("cap")
                    size = r["pool"]
                    if cap and cap < size * 0.999:
                        hollow[cap] = r[metric]
                        continue
                    pts.setdefault(size, []).append(r[metric])
                if pts:
                    xs = sorted(pts)
                    ys = [float(np.mean(pts[x])) for x in xs]
                    es = [float(np.std(pts[x], ddof=1)) if len(pts[x]) > 1 else np.nan for x in xs]
                    c = RULE_COLOR.get(rule, GREY)
                    has_err = any(e == e for e in es)
                    ax.errorbar(
                        xs,
                        ys,
                        yerr=es if has_err else None,
                        marker="o",
                        ms=5,
                        lw=2,
                        capsize=3,
                        color=c,
                        label=RULE_LABEL.get(rule, rule),
                        zorder=3 if rule == "epistemic" else 2,
                    )
                # A rung whose acquisition was capped is a different experiment; it is
                # dropped rather than drawn, so every point on every line scored its
                # whole pool.
                del hollow

            # The 6x line: the ratio, not an absolute size, is the recommendation.
            ax.axvline(6 * start, color=VERM, lw=1.2, ls="--", alpha=0.8, zorder=1)
            ax.autoscale_view()
            ax.set_xscale("log")
            ax.set_xlabel("candidates scored")
            ax.set_ylabel(f"{mlab} MSE")
            ax.set_title(f"{seedlab} — {mlab}")
            # Label the 6x line just left of it, pinned to the axes top. A per-panel legend
            # was landing on top of the series, so identity moves to one shared legend.
            ax.annotate(
                "6× corpus",
                xy=(6 * start, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(-4, -10),
                textcoords="offset points",
                ha="right",
                va="top",
                fontsize=8,
                color=VERM,
            )

    fig.suptitle(
        "Candidate-pool size: ~6× the corpus reaches a plateau — more does not help, and does not hurt",
        x=0.012,
        ha="left",
        fontsize=13,
        fontweight="semibold",
    )
    fig.text(
        0.012,
        -0.02,
        "Error bars are the sd over 3 independent pilot banks — independent weights, selections and training seeds.\n"
        "Three rules are omitted for legibility (activity coverage + uncertainty, expected activity, and the\n"
        "independent-draw random baseline); all three appear in fig32. NOTE: the `random` line here is the\n"
        "shared-draw arm, which runs about 0.003 LOW — the honest random baseline sits slightly higher.\n"
        "Rungs whose acquisition was capped below their pool size are omitted, so every point scored its whole pool.",
        fontsize=7.4,
        color=GREY,
    )
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncols=6,
        fontsize=8.6,
        columnspacing=1.4,
        handlelength=1.6,
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.885])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out}")


def fig_ct(ct: dict, out: Path) -> None:
    """The cell-type axis: a new endpoint, and what it says about the reservoirs."""
    rows = ct["rows"]
    by = {r["endpoint"]: r for r in rows}
    fig = plt.figure(figsize=(12, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.25, 0.9], wspace=0.42)

    # (a) discrimination -- does this endpoint separate corpora at all?
    ax = fig.add_subplot(gs[0, 0])
    want = [
        ("genomic:ct_absdelta_q5", "|Δ| quintile 5"),
        ("genomic:ct_shared_inactive", "shared inactive"),
        ("genomic:ct_differential", "differential (headline)"),
        ("genomic:ct_shared_active", "shared active (control)"),
        ("genomic:ct_k562_up", "K562-specific"),
        ("genomic:ct_hepg2_up", "HepG2-specific"),
        ("genomic:ct_absdelta_q1", "|Δ| quintile 1"),
    ]
    names, vals = [], []
    for key, lab in want:
        r = by.get(key + "|delta")
        if r:
            names.append(lab)
            vals.append(r["discrimination"])
    o = np.argsort(vals)
    ax.barh(
        [names[i] for i in o],
        [vals[i] for i in o],
        color=[BLUE if vals[i] >= 14 else SKY for i in o],
        height=0.62,
    )
    ax.axvline(14, color=VERM, lw=1.2, ls="--")
    ax.annotate(
        "existing genomic\nendpoint (14–16)",
        xy=(14, -0.45),
        xytext=(3, 0),
        textcoords="offset points",
        fontsize=7.6,
        color=VERM,
        va="bottom",
    )
    ax.set_xlabel("discrimination  (between-corpus sd ÷ replicate sd)")
    ax.set_title("a  The cell-type axis discriminates")

    # (b) per-corpus ranking on the headline, at 300k
    ax = fig.add_subplot(gs[0, 1])
    per = by["genomic:ct_differential|delta"]["per_corpus"]
    per300 = {k.replace("_d300000", ""): v for k, v in per.items() if k.endswith("_d300000")}
    ks = sorted(per300, key=per300.get)
    cols = [VERM if k == "motif_ct_enriched" else (GREY if k == "random" else BLUE) for k in ks]
    ax.barh(ks, [per300[k] for k in ks], color=cols, height=0.62)
    for k in ks:
        ax.annotate(
            f"{per300[k]:.3f}",
            xy=(per300[k], ks.index(k)),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )
    ax.set_xlim(0.82, 1.0)
    ax.set_xlabel("r on Δ (K562 − HepG2), 300k corpus")
    ax.set_title("b  The ct-enriched reservoir is not ahead")

    # (c) the argument for scoring the difference at all
    ax = fig.add_subplot(gs[0, 2])
    # On the WHOLE genomic set, not the differential subset. Comparing Δ against per-cell r
    # inside a subset chosen for large Δ inflates both and proves nothing: on those rows the
    # Δ gap (0.077) merely ties the K562 gap (0.079). On all 31,435 rows it is ~2x either.
    pairs = []
    for lab, key in [("K562", "k562"), ("HepG2", "hepg2"), ("Δ", "delta")]:
        r = by[f"genomic:ct_all|{key}"]["per_corpus"]
        pairs.append((lab, r.get("genomic_d300000"), r.get("random_d300000")))
    x = np.arange(len(pairs))
    g = [p[1] for p in pairs]
    rr = [p[2] for p in pairs]
    ax.bar(x - 0.19, g, 0.36, color=BLUE, label="genomic corpus")
    ax.bar(x + 0.19, rr, 0.36, color=GREY, label="random corpus")
    for i, (lab, a, b) in enumerate(pairs):
        ax.annotate(
            f"gap {a - b:.3f}",
            xy=(i, max(a, b)),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            fontweight="semibold" if lab == "Δ" else "normal",
        )
    ax.set_xticks(x, [p[0] for p in pairs])
    ax.set_ylim(0.78, 1.0)
    ax.set_ylabel("test r")
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("c  Corpora separate ~2× more on Δ")

    fig.suptitle(
        "Cell-type-specific endpoints, built from eval sets already labelled in both cells (no new compute)",
        x=0.012,
        ha="left",
        fontsize=13,
        fontweight="semibold",
    )
    fig.text(
        0.012,
        -0.03,
        "Strata are cut on TRUE Δ, never predicted Δ. Scored on r(Δ) because a student can post excellent r in both cells "
        "by learning only what they share. The designed/OOD set is excluded: all 22,191 of its rows read K562-up, so its "
        "Δ is a constant offset rather than a contrast.",
        fontsize=7.4,
        color=GREY,
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="scratchpad/nov25/data")
    ap.add_argument("--out", default="scratchpad/nov25/figures")
    a = ap.parse_args()
    d, o = Path(a.data), Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    fig_poolsize(json.loads((d / "poolsize_grid.json").read_text()), o / "fig25_pool_size.png")
    fig_ct(json.loads((d / "ct_endpoints.json").read_text()), o / "fig26_celltype_endpoints.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
