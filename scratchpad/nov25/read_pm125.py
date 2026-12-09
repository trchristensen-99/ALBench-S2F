"""Read Stage B: margins, proportions, rules, replicates.

Stage A is the baseline every block here is read against, so it is loaded too. The numbers
that matter are differences, and most of them are small relative to the OOD seed spread, so
every table carries the yardstick it should be judged against.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

K = "/grid/koo/home/christen/nov25_extra"
SIX = [
    "random",
    "motif_shared_core",
    "motif_ct_enriched",
    "evoaug_paper2023",
    "mutagenesis",
    "zoonomia_orthologs",
]
HEAD = ("test_genomic", "test_ood", "test_random_32k", "test_sub_high")
SIZES = (100_000, 300_000, 1_000_000)


def load(root: str) -> dict[str, dict]:
    out = {}
    for d in sorted(glob.glob(f"{K}/outputs/{root}/*")):
        if not os.path.isdir(d) or os.path.basename(d).startswith("bank"):
            continue
        metas = sorted(glob.glob(f"{d}/*/r*_meta.json"))
        if not metas:
            continue
        reps = [json.load(open(m))["report"] for m in metas]
        row = {"n": len(reps)}
        for k in set.intersection(*(set(r) for r in reps)):
            row[k] = float(np.mean([r[k] for r in reps]))
            row["sd_" + k] = (
                float(np.std([r[k] for r in reps], ddof=1)) if len(reps) > 1 else np.nan
            )
        out[os.path.basename(d)] = row
    return out


def f(v, w=9):
    return f"{v:>{w}.4f}" if v is not None and np.isfinite(v) else f"{'-':>{w}}"


def main() -> int:
    A, B = load("pm124"), load("pm125")
    print(f"Stage A cells {len(A)}, Stage B cells {len(B)}")
    sd = {
        ep: np.nanmedian([r["sd_" + ep] for r in {**A, **B}.values() if "sd_" + ep in r])
        for ep in HEAD
    }
    print("median seed sd: " + "  ".join(f"{e.replace('test_', '')} {sd[e]:.4f}" for e in HEAD))
    print()

    print("=== B1  leave-one-out: what each reservoir is worth AT THE MARGIN (300k pool)")
    base = B.get("lo-none_300000_epistemic") or A.get("union6_300000_epistemic")
    print(
        f"{'dropped':<22}"
        + "".join(f"{e.replace('test_', ''):>11}" for e in HEAD)
        + "   (delta vs the full six-way mix)"
    )
    for drop in SIX:
        r = B.get(f"lo-{drop}_300000_epistemic")
        if not r or not base:
            continue
        print(f"{drop:<22}" + "".join(f(r[e] - base[e], 11) for e in HEAD))
    print(f"{'(full mix absolute)':<22}" + "".join(f(base[e], 11) for e in HEAD))
    print()

    print("=== B2  proportions: does the SHARE matter once membership is fixed? (300k)")
    print(f"{'mixture':<22}" + "".join(f"{e.replace('test_', ''):>11}" for e in HEAD))
    print(f"{'equal sixth (Stage A)':<22}" + "".join(f(base[e], 11) for e in HEAD))
    for nm in ("genomic3x", "motif3x", "random6x", "as10m"):
        r = B.get(f"prop-{nm}_300000_epistemic")
        if r:
            print(f"{nm:<22}" + "".join(f(r[e], 11) for e in HEAD))
    print()

    print("=== B3  rules, on the equal six-way mix")
    print(f"{'rule':<24}{'size':>10}" + "".join(f"{e.replace('test_', ''):>11}" for e in HEAD))
    for sz in SIZES:
        for rule in (
            "epistemic",
            "random",
            "activity_normalized",
            "diversity_kmeans",
            "unc_then_diverse",
            "badge",
            "badge_epistemic_only",
            "badge_kmeanspp_only",
        ):
            r = A.get(f"union6_{sz}_{rule}") or B.get(f"union6_{sz}_{rule}")
            if r:
                print(f"{rule:<24}{sz:>10,}" + "".join(f(r[e], 11) for e in HEAD))
        print()

    print("=== B4  replicates: does the Stage A ranking survive an independent pool? (300k, OOD)")
    print(
        f"{'composition':<22}{'rep1':>9}{'rep2':>9}{'rep3':>9}{'mean':>9}{'sd':>8}{'rank1':>7}{'rankM':>7}"
    )
    vals = {}
    for nm in SIX + ["union6"]:
        v = [A.get(f"{nm}_300000_epistemic", {}).get("test_ood")]
        v += [B.get(f"{nm}_300000_epistemic_rep{r}", {}).get("test_ood") for r in (2, 3)]
        got = [x for x in v if x is not None]
        vals[nm] = (
            v,
            np.mean(got) if got else None,
            np.std(got, ddof=1) if len(got) > 1 else np.nan,
        )
    order1 = sorted(vals, key=lambda n: -(vals[n][0][0] or -9))
    orderM = sorted(vals, key=lambda n: -(vals[n][1] or -9))
    for nm in orderM:
        v, m, s = vals[nm]
        print(
            f"{nm:<22}"
            + "".join(f(x) for x in v)
            + f(m)
            + f(s, 8)
            + f"{order1.index(nm) + 1:>7}{orderM.index(nm) + 1:>7}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
