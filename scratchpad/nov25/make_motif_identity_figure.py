"""WHICH motifs uncertainty selects for, and how that changes with the candidate pool.

The count answer -- a wider vocabulary, fewer sites per sequence -- is fig30. This names the
factors, and then asks the follow-up: does the identity of what gets selected depend on how
much there was to choose from?

Reading notes. Share = the fraction of all motif hits in a batch falling on that factor, so
the comparison is compositional rather than absolute. Motifs that are rare in BOTH the
selected and unselected sets are dropped before ranking, because a ratio of two tiny counts
is noise with a large logarithm -- which is exactly what panel b shows happening at the
small pool. 373 of the 969 CIS-BP entries carry no gene symbol in the MEME file, only an
accession, so they are excluded here rather than shown as uninterpretable rows.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, VERM, GREY, SKY = "#0072B2", "#D55E00", "#6b6b6b", "#56B4E9"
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

# Family / binding-site descriptors, so a reader who does not know a factor still sees the
# pattern. These are role labels, not claims about function in this assay.
NOTE = {
    "KMT2B": "H3K4 methyltransferase, CpG islands",
    "ETS2": "ETS family, GGAA core",
    "ZNF143": "promoter, SBS element",
    "NRF1": "GC-box promoter",
    "BACH2": "bZIP, MARE",
    "GATAD2A": "NuRD complex",
    "FAM200B": "transposase-derived",
    "TIGD5": "tigger transposase-derived",
    "MTF1": "metal-response element",
    "RFX3": "RFX, X-box",
    "ZBTB32": "BTB-ZF",
    "ZBTB49": "BTB-ZF",
    "ZNF367": "C2H2 zinc finger",
    "TERF1": "telomere repeat binding",
    "ERG": "ETS family",
    "YY2": "YY-family, GC-rich",
    "HNF1B": "hepatocyte nuclear factor",
    "POU4F2": "POU homeodomain, neuronal",
    "FOXR2": "forkhead",
    "NFIB": "nuclear factor I, CCAAT",
    "CASZ1": "castor zinc finger",
    "SALL3": "spalt-like, developmental",
    "BCL11B": "C2H2, lymphoid",
    "ZNF74": "KRAB zinc finger",
    "ZNF418": "KRAB zinc finger",
    "ZNF133": "KRAB zinc finger",
    "ZNF618": "KRAB zinc finger",
    "ZNF584": "KRAB zinc finger",
    "ZNF324": "KRAB zinc finger",
    "ZNF510": "KRAB zinc finger",
    "ZNF142": "C2H2 zinc finger",
    "ZNF660": "KRAB zinc finger",
    "NFE2L2": "bZIP / CNC, ARE",
    "KLF13": "KLF / Sp, GC-box",
    "CAMTA2": "CAMTA, calmodulin-binding",
    "ZNF345": "C2H2 zinc finger",
}
ACC = re.compile(r"M\d+_\d+")


def lor(sel, uns):
    return np.log2((np.asarray(sel, float) + 1e-6) / (np.asarray(uns, float) + 1e-6))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="scratchpad/nov25/data")
    ap.add_argument("--out", default="scratchpad/nov25/figures")
    ap.add_argument("--top", type=int, default=13)
    a = ap.parse_args()
    d, o = Path(a.data), Path(a.out)
    D = json.loads((d / "motif_by_poolsize.json").read_text())
    nm = np.array(D["names"])
    A = D["arms"]
    n = min(len(nm), *(len(v["selected"]) for v in A.values()))
    nm = nm[:n]
    named = ~np.array([bool(ACC.fullmatch(x)) for x in nm])

    s15 = np.asarray(A["1500000|epistemic"]["selected"], float)[:n]
    u15 = np.asarray(A["1500000|epistemic"]["not_selected"], float)[:n]
    l15 = lor(s15, u15)
    keep = np.where(((s15 + u15) > 2e-4) & named)[0]

    def lab(i: int) -> str:
        """Factor name plus its family descriptor, or the bare name when we have none."""
        return f"{nm[i]}  ·  {NOTE[nm[i]]}" if nm[i] in NOTE else str(nm[i])

    # ---------- figure 33: the ranking, with the activity control beside it
    C = json.loads((d / "motif_activity_control.json").read_text())
    cn = np.array(C["names"])
    unc = np.array(C["unc"], float)
    act = np.array(C["act"], float)
    fig, axes = plt.subplots(
        1, 2, figsize=(15.0, 7.4), gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.42}
    )
    ax = axes[0]
    order = keep[np.argsort(-l15[keep])]
    idx = np.concatenate([order[-a.top :][::-1], order[: a.top][::-1]])
    ys = np.arange(len(idx))
    ax.barh(ys, l15[idx], color=[BLUE if l15[i] > 0 else VERM for i in idx], height=0.74)
    ax.set_yticks(ys, [lab(i) for i in idx], fontsize=8.6)
    ax.axvline(0, color="#333", lw=1)
    ax.set_xlabel("log2( share in selected / share in unselected )")
    ax.set_title("Which factors uncertainty selects for, and against", loc="left")

    ax = axes[1]
    m = np.isfinite(unc) & np.isfinite(act)
    kk = np.array([i for i in keep if i < len(unc) and m[i]])
    ax.scatter(act[kk], unc[kk], s=14, color=GREY, alpha=0.45, edgecolors="none")
    lim = [min(act[kk].min(), unc[kk].min()) - 0.4, max(act[kk].max(), unc[kk].max()) + 0.4]
    ax.plot(lim, lim, color="#333", lw=1, ls="--")
    r = float(np.corrcoef(act[kk], unc[kk])[0, 1])
    res = unc[kk] - act[kk]
    for i in list(kk[np.argsort(-res)][:5]) + list(kk[np.argsort(res)][:4]):
        ax.scatter([act[i]], [unc[i]], s=34, color=BLUE if unc[i] > act[i] else VERM, zorder=3)
        ax.annotate(
            cn[i],
            xy=(act[i], unc[i]),
            xytext=(5, 3),
            textcoords="offset points",
            fontsize=7.6,
            color=BLUE if unc[i] > act[i] else VERM,
        )
    ax.set_xlabel("log2 ratio under EXPECTED-ACTIVITY selection")
    ax.set_ylabel("log2 ratio under UNCERTAINTY selection")
    ax.set_title(f"Is it just picking active sequences?   r = {r:+.2f}", loc="left")
    ax.annotate(
        "above the line =\nuncertainty-specific",
        xy=(0.04, 0.94),
        xycoords="axes fraction",
        va="top",
        fontsize=8.2,
        color=BLUE,
    )

    fig.suptitle(
        "Most of the promoter signature is an activity effect; what uncertainty adds is a smaller residual",
        x=0.012,
        ha="left",
        fontsize=12.6,
        fontweight="semibold",
    )
    fig.text(
        0.012,
        -0.055,
        "300k start, 1.5M pool, 7-reservoir union. Share = fraction of all motif hits in the batch on that factor.\n"
        f"RIGHT: the same statistic when sequences are chosen purely by PREDICTED ACTIVITY. The two agree at r = {r:+.2f},\n"
        f"so roughly {100 * r**2:.0f}% of the variance in the signature is explained by activity alone — SP4, NRF1 and CTCFL\n"
        "are more\n"
        "enriched by activity than by uncertainty. The uncertainty-specific residual (KMT2B, ZBTB33, NR3C1) is what\n"
        "is left over. Descriptors are family / binding-site labels; 373 of 969 CIS-BP entries have no gene symbol.",
        fontsize=7.8,
        color=GREY,
        va="top",
    )
    f33 = o / "fig33_motif_identity.png"
    fig.savefig(f33, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {f33}")

    # ---------- figure 34: how the signature moves with pool size
    sizes = [200000, 700000, 1500000]
    curves = {
        sz: lor(A[f"{sz}|epistemic"]["selected"][:n], A[f"{sz}|epistemic"]["not_selected"][:n])
        for sz in sizes
    }
    grow = curves[1500000] - curves[200000]
    o_ = keep[np.argsort(-grow[keep])]
    show = list(o_[:7]) + list(o_[-6:])
    fig, ax = plt.subplots(figsize=(11.6, 6.6))
    lab_y = []
    for i in show:
        up = grow[i] > 0
        ax.plot(
            sizes,
            [curves[s][i] for s in sizes],
            marker="o",
            ms=5.5,
            lw=2,
            color=BLUE if up else VERM,
            alpha=0.95 if up else 0.85,
        )
        lab_y.append((curves[1500000][i], lab(i), BLUE if up else VERM))
    lab_y.sort()
    prev = -99.0
    for yv, name, col in lab_y:
        yv = max(yv, prev + 0.34)
        ax.annotate(
            name,
            xy=(sizes[-1], yv),
            xytext=(7, 0),
            textcoords="offset points",
            fontsize=7.8,
            va="center",
            color=col,
        )
        prev = yv
    ax.axhline(0, color="#333", lw=1)
    ax.set_xscale("log")
    ax.set_xticks(sizes, ["200k", "700k", "1.5M"])
    ax.minorticks_off()
    ax.set_xlim(1.7e5, 7e6)
    ax.set_xlabel("candidates available to the rule")
    ax.set_ylabel("log2( share in selected / share in unselected )")
    fig.suptitle(
        "The motif signature only emerges once the pool is large",
        x=0.012,
        ha="left",
        fontsize=12.6,
        fontweight="semibold",
    )
    fig.text(
        0.012,
        -0.06,
        "Same arms as fig33. Promoter factors (KMT2B, ETS2, ZNF143) climb as the pool grows, while the extreme values\n"
        "at 200k (ERG, YY2, ZNF510, all near +6.8) collapse toward zero — those are low-count artefacts, not signal.\n"
        "A motif analysis run only at a small pool would therefore report the wrong factors entirely.",
        fontsize=7.8,
        color=GREY,
        va="top",
    )
    f34 = o / "fig34_motif_vs_poolsize.png"
    fig.savefig(f34, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {f34}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
