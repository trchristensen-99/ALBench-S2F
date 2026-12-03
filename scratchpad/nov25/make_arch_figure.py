"""The two-cell standard architecture: what changes from tuned MPRA-LegNet, and what it buys.

The single-cell standard is settled -- tuned MPRA-LegNet at the per-size recipe. The two-cell
standard is not, and the question is deliberately narrow: what is the SMALLEST change to that
architecture that serves two cell types well? Three candidates, all of which keep the LegNet
trunk untouched and differ only after it:

    shared     one trunk, final Linear -> 2          (the obvious thing)
    split      one trunk, a whole head per cell      (more capacity, less sharing)
    plus_diff  one trunk, final Linear -> 3          (K562, HepG2, and their difference)

The trunk is byte-identical to the single-cell model in all three, so adopting any of them is
a one-line change to the read-out and nothing else -- which is the point. No new input
standard, no new recipe, the same weights archive, the same acquisition bank loader.

The figure reports per-cell r AND r on the difference, because the two disagree: every head
structure scores about the same per cell, and they separate only on Δ. A figure that showed
only per-cell r would say these three are equivalent.

    python scratchpad/nov25/make_arch_figure.py --data scratchpad/nov25/data --out <dir>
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
MODE_COLOR = {"shared": SKY, "split": ORANGE, "plus_diff": BLUE, "separate": GREY}
PRETTY = {
    "genomic": "genomic",
    "ood": "designed",
    "random_32k": "random",
    "inversion": "D:inversion",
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


def _box(ax, x, y, w, h, label, face, edge, fs=7.4, lw=1.4):
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (x, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.02",
            linewidth=lw,
            edgecolor=edge,
            facecolor=face,
        )
    )
    ax.text(x + w / 2, y, label, ha="center", va="center", fontsize=fs)


def panel_arch(ax) -> None:
    """Draw the head internals, because "head" vs "Linear" is the whole distinction."""
    ax.set_axis_off()
    ax.set_xlim(0, 10.6)
    ax.set_ylim(-0.25, 4.8)
    TRUNK = "#eceae6"
    # (y, name, head blocks, outputs). A "head" in LegNet is pool → Linear → SiLU → Linear;
    # `split` deep-copies that whole module per cell, the others change only its last layer.
    rows = [
        (4.00, "single-cell\n(tuned LegNet)", "#f4f2ee", "#b9b5ad", ["K562"], 1, False),
        (2.85, "shared", "#e8f1f8", SKY, ["K562", "HepG2"], 2, False),
        (1.70, "split", "#fdf0e6", ORANGE, ["K562", "HepG2"], 1, True),
        (0.55, "plus_diff", "#e8f1f8", BLUE, ["K562", "HepG2", "Δ = K − H"], 3, False),
    ]
    for y, name, fc, ec, outs, n_out, two in rows:
        ax.text(0.05, y, name, ha="left", va="center", fontsize=8.6, fontweight="semibold")
        _box(
            ax,
            1.75,
            y,
            2.2,
            0.66,
            "LegNet trunk\nstem · main.0–3\n(identical in all four)",
            TRUNK,
            "#b9b5ad",
            fs=6.8,
        )
        if not two:
            _box(
                ax,
                4.35,
                y,
                3.1,
                0.58,
                f"head:  global pool → Linear(128→64) → SiLU → Linear(64→{n_out})",
                fc,
                ec,
                fs=6.8,
            )
            ax.annotate(
                "",
                xy=(4.35, y),
                xytext=(3.98, y),
                arrowprops=dict(arrowstyle="->", color="#999", lw=1.2),
            )
        else:
            for i, cell in enumerate(("K562", "HepG2")):
                yy = y + (0.21 if i == 0 else -0.21)
                _box(
                    ax,
                    4.35,
                    yy,
                    3.1,
                    0.34,
                    f"head #{i + 1} ({cell}):  pool → Linear → SiLU → Linear(64→1)",
                    fc,
                    ec,
                    fs=6.2,
                )
                ax.annotate(
                    "",
                    xy=(4.35, yy),
                    xytext=(3.98, y),
                    arrowprops=dict(arrowstyle="->", color="#999", lw=1.0),
                )
        for i, o in enumerate(outs):
            oy = y + (len(outs) - 1) * 0.18 - i * 0.36
            ax.text(
                7.62,
                oy,
                "→ " + o,
                ha="left",
                va="center",
                fontsize=7.4,
                color=VERM if o.startswith("Δ") else "#333",
                fontweight="semibold" if o.startswith("Δ") else "normal",
            )
    ax.text(
        0.05,
        4.66,
        "The only difference is the head. `shared` and `plus_diff` change the WIDTH of its last layer (2 or 3 outputs); "
        "`split` duplicates the whole head, one per cell.",
        fontsize=7.4,
        color=GREY,
        va="center",
    )
    ax.set_title("a  How the two-cell student differs from tuned MPRA-LegNet", loc="left")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="scratchpad/nov25/data")
    ap.add_argument("--out", default="scratchpad/nov25/figures")
    a = ap.parse_args()
    d, o = Path(a.data), Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    R = json.loads((d / "arch_r_mse.json").read_text())
    ct = {r["endpoint"]: r for r in json.loads((d / "ct_arch.json").read_text())["rows"]}

    fig = plt.figure(figsize=(13.4, 8.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[0.62, 1.0], hspace=0.30, wspace=0.46)
    panel_arch(fig.add_subplot(gs[0, :]))

    modes = ["shared", "split", "plus_diff"]
    weights = ["0.5", "1.0", "2.0"]
    sets = ["genomic", "random_32k", "sub_low", "ood"]
    LAB = {
        "genomic": "genomic",
        "random_32k": "random",
        "sub_low": "substitutions\n(SNV-like)",
        "ood": "designed\n(far OOD)",
    }

    def v(mode, s, metric):
        return float(
            np.nanmean(
                [
                    R.get(f"genomic_d30000_{mode}_w{w}", {}).get(s, {}).get(metric, np.nan)
                    for w in weights
                ]
            )
        )

    specs = [
        ("r_delta", "r on Δ   (higher better)", "b  Δ (r)"),
        ("mse_delta", "MSE on Δ   (lower better)", "c  Δ (MSE)"),
        ("mse_k562", "K562 MSE   (lower better)", "d  K562 calibration"),
    ]
    for j, (metric, ylab, title) in enumerate(specs):
        ax = fig.add_subplot(gs[1, j])
        xs = np.arange(len(sets))
        for mode in modes:
            ax.plot(
                xs,
                [v(mode, s, metric) for s in sets],
                marker="o",
                ms=6,
                lw=2,
                color=MODE_COLOR[mode],
                label=mode,
            )
        ax.set_xticks(xs, [LAB[s] for s in sets], rotation=22, fontsize=7.8)
        ax.set_ylabel(ylab, fontsize=9)
        if metric.startswith("mse"):
            ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        if j == 0:
            ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1, 3])
    strata = [
        ("genomic:ct_differential|delta", "high-contrast\n(headline)"),
        ("genomic:ct_absdelta_q5|delta", "|Δ| quintile 5"),
        ("genomic:ct_shared_active|delta", "shared active\n(control)"),
    ]
    ys = np.arange(len(strata))
    for i, mode in enumerate(modes):
        vals = [
            ct.get(k, {}).get("per_corpus", {}).get(f"genomic_d30000_{mode}_w1.0", np.nan)
            for k, _ in strata
        ]
        ax.barh(ys + (i - 1) * 0.26, vals, 0.24, color=MODE_COLOR[mode])
    ax.set_yticks(ys, [lab for _, lab in strata], fontsize=8)
    ax.set_xlim(0.4, 0.95)
    ax.set_xlabel("r on Δ")
    ax.invert_yaxis()
    ax.set_title("e  Cell-type strata", fontsize=10)

    fig.suptitle(
        "A two-cell standard: keep the LegNet trunk, emit three numbers instead of one",
        x=0.012,
        ha="left",
        fontsize=13.5,
        fontweight="semibold",
    )
    fig.text(
        0.012,
        -0.03,
        "genomic 30k, 3 seeds, averaged over HepG2 loss weights 0.5/1.0/2.0 (the ranking is the same at each).\n"
        "r is scale-free and scores ORDERING; MSE also punishes calibration, so the two can disagree — and they do on\n"
        "the far-OOD designed set, where plus_diff orders about as well (r 0.627 vs 0.628) but its K562 error is much\n"
        "larger (4.28 vs 3.20). The Δ-auxiliary target helps in distribution and costs extrapolation magnitude.",
        fontsize=7.8,
        color=GREY,
        va="top",
    )
    out = o / "fig31_two_cell_architecture.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
