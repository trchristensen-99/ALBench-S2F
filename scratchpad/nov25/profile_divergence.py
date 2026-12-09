"""Do the objective profiles rank corpora differently -- on their REAL endpoints?

The first pass used absolute prediction r as a stand-in for the variant-effect profile. That
is the wrong quantity: a model can predict both alleles well and their difference badly, and
the difference is the whole point of that profile. The stored artefacts turn out to carry
per-sequence predictions for every eval set, so the effect endpoints

    effect(X) = r( pred_X - pred_genomic , oracle_X - oracle_genomic )

are computable from runs already finished, with no retraining. `arm_members` in
eval_panel_selection.py already implements exactly this, so it is imported rather than
reimplemented -- two copies of a scoring rule is how two papers end up disagreeing.

If the profiles agree, one recommended corpus serves everyone. If they disagree, there is no
single best corpus, the deliverable is a menu indexed by application, and the library has to
be split -- which is a different allocation and a different paper.
"""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_panel_selection import arm_members  # noqa: E402

K = "/grid/koo/home/christen/nov25_extra"

PROFILES = {
    "A variant-effect": [
        # The deltas, which is what this profile is actually about.
        "D:snv",
        "D:sub_low",
        "D:sub_med",
        "D:sub_high",
        "D:ins_low",
        "D:ins_med",
        "D:ins_high",
        "D:del_low",
        "D:del_med",
        "D:del_high",
        "D:inversion",
        "D:translocation",
    ],
    "B design / high-activity": ["ood"],
    "C sequence-space expl.": ["random_32k", "dinuc_shuffle", "gc_sweep"],
    "D genomic reference": ["genomic"],
    "E perturbation LEVELS": [
        # Deliberately separate from A: predicting the level of a perturbed sequence and
        # predicting the change are different abilities, and the user asked for both.
        "snv_ref",
        "snv_alt",
        "sub_high",
        "ins_high",
        "del_high",
        "inversion",
        "translocation",
    ],
}


def load() -> dict[str, list[dict[str, float]]]:
    out: dict[str, list[dict[str, float]]] = {}
    for root in ("pm124", "pm125", "pm126"):
        for d in sorted(glob.glob(f"{K}/outputs/{root}/*")):
            if not os.path.isdir(d) or os.path.basename(d).startswith("bank"):
                continue
            for sub in sorted(glob.glob(f"{d}/*")):
                mem = arm_members(Path(sub)) if os.path.isdir(sub) else None
                if mem:
                    out.setdefault(os.path.basename(d), []).extend(mem)
    return out


def main() -> int:
    rows = load()
    comps = [
        "random",
        "motif_shared_core",
        "motif_ct_enriched",
        "evoaug_paper2023",
        "mutagenesis",
        "zoonomia_orthologs",
        "union6",
    ]
    tab: dict[str, dict[str, float]] = {}
    for c in comps:
        mem = [
            m
            for k, v in rows.items()
            if k == f"{c}_300000_epistemic" or k.startswith(f"{c}_300000_epistemic_rep")
            for m in v
        ]
        if mem:
            keys = set().union(*(set(m) for m in mem))
            tab[c] = {e: float(np.nanmean([m[e] for m in mem if e in m])) for e in keys}
    if not tab:
        print("no arms found -- labels.npz may not be written for these runs")
        return 1
    print(f"corpora: {len(tab)}  (300k pool, epistemic, pooled over replicates and seeds)")
    have = set.intersection(*(set(v) for v in tab.values()))
    print(
        f"endpoints available: {len(have)}  (effect endpoints present: "
        f"{sorted(e for e in have if e.startswith('D:'))})\n"
    )

    score: dict[str, dict[str, float]] = {}
    for pname, eps in PROFILES.items():
        eps = [e for e in eps if e in have and np.isfinite([tab[c][e] for c in tab]).all()]
        if not eps:
            print(f"{pname}: no usable endpoints\n")
            continue
        z: dict[str, list[float]] = {}
        for e in eps:
            v = np.array([tab[c][e] for c in tab])
            s = v.std()
            for c, x in zip(tab, (v - v.mean()) / s if s > 1e-9 else np.zeros_like(v)):
                z.setdefault(c, []).append(x)
        score[pname] = {c: float(np.mean(x)) for c, x in z.items()}
        print(
            f"{pname}  ({len(eps)} endpoints: {', '.join(eps[:4])}{'...' if len(eps) > 4 else ''})"
        )
        for c, s in sorted(score[pname].items(), key=lambda kv: -kv[1]):
            print(f"   {c:<22}{s:>7.2f}")
        print()

    names = list(score)
    print("rank agreement between profiles (Spearman)")
    print(f"{'':<26}" + "".join(f"{n.split()[0]:>8}" for n in names))
    for a in names:
        ra = {c: i for i, c in enumerate(sorted(score[a], key=lambda c: -score[a][c]))}
        line = f"{a:<26}"
        for b in names:
            rb = {c: i for i, c in enumerate(sorted(score[b], key=lambda c: -score[b][c]))}
            line += f"{np.corrcoef([ra[c] for c in tab], [rb[c] for c in tab])[0, 1]:>8.2f}"
        print(line)
    print()
    for pname in names:
        order = sorted(score[pname], key=lambda c: -score[pname][c])
        print(f"  {pname:<26} best {order[0]:<20} worst {order[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
