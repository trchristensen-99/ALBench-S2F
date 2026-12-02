"""Where in MPRA-LegNet diversity should be measured, and what uncertainty actually enriches for.

Two results that have only existed as tables. Both answer questions asked directly in the
meeting and on Slack, so both are drawn to be read off a slide rather than a terminal.

fig29 draws the architecture itself, marks the five places the embedding was taken, and puts
the resulting training-set quality beside it on all three headline endpoints. The point it
has to make is uncomfortable and so it is made explicitly: the layer with almost no geometry
left -- head.2 recovers the model's own prediction at R^2 = 1.000 in ~1 effective dimension
-- produces the BEST training set. Diversity in activity space beats diversity in sequence
space here, which is the opposite of what the geometry argues for.

fig30 is the composition analysis. Every panel is drawn against two references, the
unselected remainder and the whole pool, because "uncertainty picks high-GC sequences" means
nothing without knowing what was on offer. `random` is carried throughout as the control
that must sit on top of the pool line, and does.

    python scratchpad/nov25/make_layer_enrich_figures.py --data scratchpad/nov25/data --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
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

# The architecture the study actually trains, from albench/acquisition/legnet_bank.py.
# Channel widths are the EfficientNet-style block sizes; each block halves the length.
BLOCKS = [
    ("stem", "Conv1d k=11\nBN · SiLU", "4→64", 240, 64),
    ("main.0", "EffBlock\nSE · residual\n↓pool 2", "64→80", 120, 80),
    ("main.1", "EffBlock\nSE · residual\n↓pool 2", "80→96", 60, 96),
    ("main.2", "EffBlock\nSE · residual\n↓pool 2", "96→112", 30, 112),
    ("main.3", "EffBlock\nSE · residual\n↓pool 2", "112→128", 15, 128),
    ("head.2", "global pool\nLinear · SiLU\nLinear", "128→1", 1, 32),
]
PROBED = {"stem", "main.0", "main.1", "main.2", "head.2"}
# Measured on a trained 30k bank over 3,000 candidates (layer_probe.py).
GEOM = {
    "stem": (0.08, 31.0),
    "main.0": (0.36, 25.4),
    "main.1": (0.52, 18.7),
    "main.2": (0.74, 10.1),
    "head.2": (1.000, 1.1),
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


def fig_layers(rows: list[dict], out: Path) -> None:
    fig = plt.figure(figsize=(13.2, 7.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.55, 1.0], hspace=0.30, wspace=0.30)

    # --- top: the architecture, with the probe sites marked
    ax = fig.add_subplot(gs[0, :])
    ax.set_axis_off()
    ax.set_xlim(0, 10.3)
    ax.set_ylim(-0.9, 2.4)
    x = 0.25
    for key, label, chans, length, ch in BLOCKS:
        w = 1.48
        h = 0.30 + 0.95 * (ch / 128)
        probed = key in PROBED
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (x, 0.55 - h / 2),
                w,
                h,
                boxstyle="round,pad=0.03",
                linewidth=2.0 if probed else 1.0,
                edgecolor=BLUE if probed else "#b9b5ad",
                facecolor="#e8f1f8" if probed else "#f4f2ee",
            )
        )
        ax.text(x + w / 2, 0.55, label, ha="center", va="center", fontsize=7.0)
        ax.text(
            x + w / 2,
            0.55 - h / 2 - 0.17,
            f"{chans} ch · L={length}",
            ha="center",
            va="top",
            fontsize=7,
            color=GREY,
        )
        if probed:
            r2, ed = GEOM[key]
            ax.annotate(
                "",
                xy=(x + w / 2, 1.30),
                xytext=(x + w / 2, 0.55 + h / 2 + 0.03),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.4),
            )
            ax.text(
                x + w / 2,
                1.38,
                key,
                ha="center",
                va="bottom",
                fontsize=8.6,
                color=BLUE,
                fontweight="semibold",
            )
            ax.text(
                x + w / 2,
                1.90,
                f"R²={r2:.2f}\neff.dim {ed:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=GREY,
            )
        if x < 8.0:
            ax.annotate(
                "",
                xy=(x + w + 0.18, 0.55),
                xytext=(x + w + 0.02, 0.55),
                arrowprops=dict(arrowstyle="->", color="#999", lw=1.2),
            )
        x += w + 0.14
    ax.text(
        0.25,
        -0.50,
        "The embedding is the BLOCK OUTPUT at each marked site, mean-pooled over position to one vector per sequence; "
        "k-means++ / farthest-point then runs in that space.\n"
        "R² = how well a linear readout of that layer recovers the model's own prediction; eff. dim = participation ratio "
        "(both measured on a trained 30k bank over 3,000 candidates).",
        fontsize=7.6,
        color=GREY,
        va="top",
    )
    ax.set_title("a  Where the embedding was taken inside MPRA-LegNet", loc="left")

    # --- bottom: the consequence, per endpoint
    order = ["stem", "main 0", "main 1", "main 2", "head 2"]
    pretty = {"genomic": "genomic", "ood": "high-activity designed", "random_32k": "random"}
    for j, metric in enumerate(("genomic", "ood", "random_32k")):
        ax = fig.add_subplot(gs[1, j])
        for rule, col, mk in (("diversity", BLUE, "o"), ("kmeanspp", ORANGE, "s")):
            sub = {r["layer"]: r for r in rows if r["rule"] == rule and r["start"] == "30k seed"}
            ys = [sub[L][metric] if L in sub and metric in sub[L] else np.nan for L in order]
            ax.plot(range(len(order)), ys, marker=mk, ms=6, lw=2, color=col, label=rule)
        ax.set_xticks(range(len(order)), [o.replace(" ", ".") for o in order], rotation=20)
        ax.set_ylabel(f"{pretty[metric]} MSE")
        ax.set_title(f"{'bcd'[j]}  {pretty[metric]}")
        if j == 0:
            ax.legend(fontsize=8)
        # Mark the winner so the reversal is unmissable.
        sub = {r["layer"]: r for r in rows if r["rule"] == "diversity" and r["start"] == "30k seed"}
        ys = [sub[L][metric] for L in order if L in sub and metric in sub[L]]
        if ys:
            bi = int(np.argmin(ys))
            ax.annotate(
                "best",
                xy=(bi, ys[bi]),
                xytext=(0, -16),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=GREEN,
                fontweight="semibold",
            )

    fig.suptitle(
        "Diversity is best measured near the OUTPUT — 30k seed bank, 540k pool, selecting 30k to reach D = 60k",
        x=0.012,
        ha="left",
        fontsize=13,
        fontweight="semibold",
    )
    fig.text(
        0.012,
        -0.012,
        "Lower is better. All arms share one seed bank, one candidate pool and one recipe; only the layer the embedding\n"
        "is taken from differs. head.2 wins genomic and designed; the RANDOM endpoint prefers main.2, so the late layer is\n"
        "not uniformly best. The concern that the penultimate layer 'is just scaling for activity' is correct about the\n"
        "geometry (R²=1.00, ~1 effective dimension) — and it still selects the better training set on the headline endpoints.",
        fontsize=7.8,
        color=GREY,
        va="top",
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out}")


def fig_enrichment(e: dict, out: Path) -> None:
    sizes = [200000, 700000, 1500000]
    panels = [
        ("effective_motif_count", "effective motif count\n(Hill number)", False),
        ("cpg_obs_exp", "CpG observed / expected", False),
        ("gc", "GC fraction", False),
        ("motifs_per_seq", "motif hits per sequence", False),
        ("activity_mean", "predicted activity, mean", False),
        ("activity_p10", "predicted activity, 10th pct", False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.6))
    for ax, (key, lab, _) in zip(axes.ravel(), panels):
        for rule, col, ls in (("epistemic", BLUE, "-"), ("random", GREY, "--")):
            for which, mk, alpha in (("selected", "o", 1.0), ("not_selected", "x", 0.75)):
                ys = [e[f"{s}|{rule}"][which].get(key, np.nan) for s in sizes]
                ax.plot(
                    sizes,
                    ys,
                    marker=mk,
                    ms=6,
                    lw=2 if which == "selected" else 1.2,
                    ls=ls,
                    color=col,
                    alpha=alpha,
                    label=f"{rule} — {which.replace('_', ' ')}",
                )
        pool = [e[f"{s}|epistemic"]["pool"].get(key, np.nan) for s in sizes]
        ax.plot(sizes, pool, lw=1.6, color=VERM, ls=":", label="whole pool")
        ax.set_xscale("log")
        ax.set_xticks(sizes, ["200k", "700k", "1.5M"])
        ax.minorticks_off()
        ax.set_ylabel(lab)
        ax.set_xlabel("candidates available")
    axes[0][0].legend(fontsize=6.8, ncols=1, loc="upper left")
    fig.suptitle(
        "What uncertainty enriches for: a wider motif vocabulary, fewer sites per sequence, and CpG",
        x=0.012,
        ha="left",
        fontsize=13,
        fontweight="semibold",
    )
    fig.text(
        0.012,
        -0.055,
        "300k start. Each panel shows the SELECTED batch against the two references that make it interpretable:\n"
        "the unselected remainder and the whole pool. random tracks the pool on every metric — the control working.\n"
        "Uncertainty widens the vocabulary (129→167 effective motifs) while taking FEWER hits per sequence, and lifts\n"
        "CpG o/e from 0.48 to 0.67. Note the last panel: its 10th percentile of activity rises ABOVE the pool's, so it is\n"
        "not covering the low-activity end — this is breadth of sequence, not breadth of activity.",
        fontsize=7.8,
        color=GREY,
        va="top",
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.95])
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
    fig_layers(json.loads((d / "layer_grid.json").read_text()), o / "fig29_kmeanspp_layers.png")
    fig_enrichment(
        json.loads((d / "enrichment.json").read_text()), o / "fig30_selection_enrichment.png"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
