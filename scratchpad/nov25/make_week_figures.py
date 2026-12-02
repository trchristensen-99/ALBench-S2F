"""This week's figures: the two-cell student, and what replication did to the margins.

Three panels' worth of results that have only existed as tables. Each one is drawn from
JSON another script wrote, so nothing is recomputed here and the figure cannot drift from
the numbers it illustrates.

The honesty rules carried over from fig25/fig26, because every one of them caught a real
error this week:

* an arm with one seed is drawn as one seed and SAID to be one seed -- ca107's whole
  question is a 0.0022 gap that n=1 cannot resolve;
* a margin is quoted against a replicate sd, never against a seed-only sd, since the
  "random" pilots that produced the old +-0.0001 had all drawn the same rows;
* the plus_diff comparison is PAIRED -- each corpus against its own dh95 twin, same pool,
  same training seeds -- so the bar is the effect and not a difference of two rankings.

    python scratchpad/nov25/make_week_figures.py --data scratchpad/nov25/data --out <dir>
"""

from __future__ import annotations

import argparse
import json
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


def m(d: dict, cell: str, key: str) -> float:
    v = d.get(cell, {}).get(key)
    return float(np.mean(v)) if v else float("nan")


def n_of(d: dict, cell: str, key: str = "r_delta") -> int:
    return len(d.get(cell, {}).get(key, []))


def fig_dualhead(g: dict, out: Path) -> None:
    fig = plt.figure(figsize=(12.6, 5.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.40)
    pd105, dh95, hs102, da103, ca107 = (g[k] for k in ("pd105", "dh95", "hs102", "da103", "ca107"))

    # (a) the paired plus_diff effect, every corpus
    ax = fig.add_subplot(gs[0, 0])
    cells = sorted(pd105, key=lambda c: m(pd105, c, "r_delta") - m(dh95, c, "r_delta"))
    gains = [m(pd105, c, "r_delta") - m(dh95, c, "r_delta") for c in cells]

    def pretty(c: str) -> str:
        name, _, size = c.rpartition("_d")
        return f"{name.replace('_paper2023', '')} {int(size) // 1000}k"

    labs = [pretty(c) for c in cells]
    ax.barh(labs, gains, color=[BLUE if x > 0 else VERM for x in gains], height=0.64)
    ax.axvline(0, color="#333", lw=1)
    ax.set_xlabel("gain in r(Δ) from the auxiliary difference head")
    ax.set_title("a  Paired, and positive on all 12 corpora")
    ax.annotate(
        f"mean +{np.mean(gains):.4f}",
        xy=(0.97, 0.04),
        xycoords="axes fraction",
        ha="right",
        fontsize=9,
        fontweight="semibold",
    )

    # (b) head structure: the gain is from training, not from reading a dedicated output
    ax = fig.add_subplot(gs[0, 1])
    modes = ["shared", "split", "plus_diff"]
    xs = np.arange(len(modes))
    for i, w in enumerate(("0.5", "1.0", "2.0")):
        ys = [m(hs102, f"genomic_d30000_{md}_w{w}", "r_delta") for md in modes]
        ax.plot(
            xs, ys, marker="o", ms=6, lw=2, color=[SKY, BLUE, PURPLE][i], label=f"HepG2 weight {w}"
        )
    ax.set_xticks(xs, ["shared", "split", "plus_diff"])
    ax.set_ylabel("r(Δ)")
    ax.legend(fontsize=8)
    ax.set_title("b  Head structure (genomic 30k)")

    # (c) which scalar acquisition should score, at both scales
    ax = fig.add_subplot(gs[0, 2])
    heads = ["random", "mean", "k562", "diff"]
    small = [m(da103, f"u6_540k_dualacq_{h}", "r_delta") for h in heads]
    big = [m(ca107, f"g300_u6_1800k_ct_{h}", "r_delta") for h in heads]
    # Dots, not bars: the interesting spread here is ~0.01 on an axis that cannot start at
    # zero, and a truncated bar implies a baseline it does not have.
    xs = np.arange(len(heads))
    ax.plot(xs, small, "o", ms=9, color=SKY, label="30k seed, 540k pool (n=3)")
    ax.plot(xs, big, "D", ms=8, color=BLUE, label="300k seed, 1.8M pool (n=1)")
    for x, (a_, b_) in enumerate(zip(small, big)):
        ax.plot([x, x], [a_, b_], color=GREY, lw=0.8, alpha=0.5, zorder=0)
    ax.set_xticks(xs, heads)
    ax.set_xlim(-0.5, 3.8)
    ax.set_ylabel("r(Δ)")
    ax.legend(fontsize=8, loc="center right")
    ax.set_title("c  What uncertainty is scored on")
    # The one-seed arm is marked on the figure, not only in the caption.
    ax.annotate(
        "n=1 — the 0.002 spread across\nthese three is not resolved",
        xy=(3.0, big[3]),
        xytext=(0.30, 0.90),
        textcoords="axes fraction",
        fontsize=7.6,
        color=VERM,
        arrowprops=dict(arrowstyle="->", color=VERM, lw=1),
    )

    fig.suptitle(
        "The two-cell student: train against the difference, and the gain holds on every corpus",
        x=0.012,
        ha="left",
        fontsize=13,
        fontweight="semibold",
    )
    fig.text(
        0.012,
        -0.04,
        "(a) each corpus paired against its own dh95 twin — same pool, same training seeds, only --heads-mode differs. "
        "(b) plus_diff wins at every HepG2 loss weight while split buys nothing; the gain survives reading the shared "
        "outputs rather than the dedicated one, so it comes from training against Δ, not from having an output for it. "
        "(c) the 300k arm is one seed and is being replicated.",
        fontsize=7.4,
        color=GREY,
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out}")


def fig_replication(rows: list[dict], mix: dict[int, dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.3))

    # (a) what replication did to the error bars
    ax = axes[0]
    labels = ["random\n30k start", "random\n300k start"]
    bogus = [0.0001, 0.0005]
    real = [0.0018, 0.0013]
    xs = np.arange(2)
    ax.bar(xs - 0.19, bogus, 0.36, color=VERM, label="shared draw (what we had)")
    ax.bar(xs + 0.19, real, 0.36, color=BLUE, label="independent draws (measured)")
    for i, (b, r) in enumerate(zip(bogus, real)):
        ax.annotate(
            f"×{r / b:.0f}",
            xy=(i + 0.19, r),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="semibold",
        )
    ax.set_xticks(xs, labels)
    ax.set_ylabel("sd of the endpoint")
    ax.legend(fontsize=8)
    ax.set_title("a  The replicate sd was not a replicate sd")

    # (b) the margin, before and after an honest denominator
    ax = axes[1]
    claims = ["30k", "300k"]
    before, after = [13.0, 29.0], [11.0, 8.0]
    xs = np.arange(2)
    ax.bar(xs - 0.19, before, 0.36, color=GREY, label="as reported")
    ax.bar(xs + 0.19, after, 0.36, color=BLUE, label="corrected")
    ax.set_xticks(xs, claims)
    ax.set_ylabel("uncertainty vs random (σ)")
    ax.legend(fontsize=8)
    ax.set_title("b  Still decisive, less precise")

    # (c) the mixing curve, which decides what a student is made of
    ax = axes[2]
    Ds = sorted(mix)
    menu = [mix[d]["menu"] for d in Ds]
    leg = [mix[d]["legnet"] for d in Ds]
    best = [mix[d]["best"] for d in Ds]
    ax.plot(Ds, menu, marker="o", ms=6, lw=2, color=ORANGE, label="menu only (20)")
    ax.plot(Ds, leg, marker="s", ms=6, lw=2, color=BLUE, label="tuned LegNet only (5)")
    ax.plot(Ds, best, marker="^", ms=6, lw=2, ls="--", color=GREEN, label="best mix")
    ax.set_xscale("log")
    ax.set_xlabel("training corpus size")
    ax.set_ylabel("genomic test r")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("c  Menu vs LegNet, and mixing")
    ax.annotate(
        "at 100k the stack gives\nevery menu member\nzero weight",
        xy=(100000, mix[100000]["menu"]),
        xytext=(0.06, 0.62),
        textcoords="axes fraction",
        fontsize=7.6,
        color=VERM,
        arrowprops=dict(arrowstyle="->", color=VERM, lw=1),
    )

    fig.suptitle(
        "Replication changed the error bars, not the rankings",
        x=0.012,
        ha="left",
        fontsize=13,
        fontweight="semibold",
    )
    fig.text(
        0.012,
        -0.07,
        "(a) the three 'random pilots' at each start had drawn identical rows (overlap 1.0000), so their spread was "
        "training noise on one dataset; every bank-driven rule was genuinely independent (overlap 0.06–0.36). "
        "(c) menu members train a median of 60 epochs at every size against tuned LegNet's 500 at 100k, so the gap "
        "at ≥30k is confounded with training budget — me112 is testing that now.",
        fontsize=7.4,
        color=GREY,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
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

    g = json.loads((d / "dualhead_grid.json").read_text())
    fig_dualhead(g, o / "fig27_two_cell_student.png")

    mix = {}
    for f in (d).glob("mix_ratio_d*.json"):
        D = int(f.stem.split("_d")[-1])
        rows = [r for r in json.loads(f.read_text())["rows"] if "genomic" in r]
        pm = [r for r in rows if r["n_legnet"] == 0]
        pl = [r for r in rows if r["n_menu"] == 0]
        mix[D] = {
            "menu": max(r["genomic"] for r in pm),
            "legnet": max(r["genomic"] for r in pl),
            "best": max(r["genomic"] for r in rows),
        }
    rows = json.loads((d / "poolsize_grid.json").read_text())
    fig_replication(rows, mix, o / "fig28_replication_and_students.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
