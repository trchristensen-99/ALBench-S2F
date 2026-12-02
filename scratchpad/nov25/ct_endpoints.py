"""Cell-type-specific eval endpoints, derived from eval sets we have already labelled.

The meeting put across-cell generalisation at the centre of the study, which changes what
an eval set is for: a corpus that teaches a student K562 and HepG2 separately can still be
useless for the difference between them, and every endpoint in the current panel scores one
cell at a time. This builds the missing axis.

Nothing here needs a GPU or an oracle call. All 18 eval sets are already relabelled in both
cells, and the dual-head students already stored an (N, 2) prediction per set, so a
cell-type endpoint is a SUBSET of rows plus a contrast of columns -- the same trick that
turned the mutation sets into free effect endpoints.

THE ONE DESIGN DECISION, stated so it can be argued with: a cell-type endpoint must be
scored on the DIFFERENCE, not on the two cells separately. A student can post an excellent
r in both cells by learning only what they share -- promoter strength, GC, dinucleotide
composition -- and the two-cell r is almost blind to that failure. r on Δ is not.

The strata are cut on TRUE Δ, never on predicted Δ: cutting on the model's own output would
make the hard stratum "wherever this model is confused" and the comparison between corpora
meaningless.

A stratum is only worth reporting if it separates corpora by more than seed noise, so every
endpoint carries its discrimination -- between-corpus sd over replicate sd -- and the ones
below ~2 are named as not worth a slide.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

# Active in at least one cell, on the oracle's scale. Below this a "difference" is two
# measurements of nothing, and its sign is noise.
ACTIVE = 1.0
# |Δ| that counts as cell-type-specific rather than shared.
SPECIFIC = 1.0


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 20 or a[ok].std() == 0 or b[ok].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def strata(k: np.ndarray, h: np.ndarray) -> dict[str, np.ndarray]:
    """Row masks cut on the TRUE labels of both cells."""
    d = k - h
    act = np.maximum(k, h) >= ACTIVE
    out = {
        # The whole set, so the per-cell and Δ comparisons can be made on the SAME rows the
        # study's existing endpoints use. Restricting to the differential subset first and
        # then comparing Δ against per-cell r is a rigged comparison: that subset was chosen
        # for having large Δ, which inflates the per-cell spread along with it.
        "ct_all": np.ones_like(k, dtype=bool),
        # The headline: every row where the two cells genuinely differ. One number.
        "ct_differential": act & (np.abs(d) >= SPECIFIC),
        # The two directions, kept apart -- a student can be good at one and blind to the
        # other, and an average over both would hide it.
        "ct_k562_up": act & (d >= SPECIFIC),
        "ct_hepg2_up": act & (d <= -SPECIFIC),
        # The control that makes the headline mean something: active in both, differing in
        # neither. A corpus that wins here and loses above has taught "active", not "where".
        "ct_shared_active": (np.minimum(k, h) >= ACTIVE) & (np.abs(d) < SPECIFIC),
        "ct_shared_inactive": (np.maximum(k, h) < ACTIVE) & (np.abs(d) < SPECIFIC),
    }
    # The axis itself, in quintiles of |Δ|, which is what "stratify that axis" asks for.
    q = np.quantile(np.abs(d), [0.2, 0.4, 0.6, 0.8])
    idx = np.digitize(np.abs(d), q)
    for i in range(5):
        out[f"ct_absdelta_q{i + 1}"] = idx == i
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", default=os.environ.get("ALBENCH_EVAL_MULTICELL", ""))
    ap.add_argument("--roots", required=True, help="comma-separated dirs of dual-head cells")
    ap.add_argument("--sets", default="genomic,ood,random_32k")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ev = Path(a.evals)
    if not ev.is_dir():
        raise SystemExit(f"--evals {ev} is not a directory")

    # corpus -> seed -> endpoint -> r
    res: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    sizes: dict[str, int] = {}

    for setname in a.sets.split(","):
        z = np.load(ev / f"{setname}_oracle.multicell.npz", allow_pickle=True)
        k = np.asarray(z["k562_label"], float).ravel()
        h = np.asarray(z["hepg2_label"], float).ravel()
        masks = strata(k, h)
        for name, m in masks.items():
            sizes[f"{setname}:{name}"] = int(m.sum())

        for root in a.roots.split(","):
            for cell in sorted(glob.glob(os.path.join(root, "*"))):
                corpus = Path(cell).name
                for f in sorted(glob.glob(os.path.join(cell, "r*_dual_*.npz"))):
                    seed = Path(f).name.split("_")[0]
                    zz = np.load(f, allow_pickle=True)
                    key = f"pred_{setname}"
                    if key not in zz.files:
                        continue
                    p = np.asarray(zz[key], float)
                    if p.ndim != 2 or p.shape[1] < 2 or len(p) != len(k):
                        # A single-head student, or a set whose labels and predictions are
                        # not the same rows -- either way not comparable; skip loudly.
                        continue
                    pk, ph = p[:, 0], p[:, 1]
                    for name, m in masks.items():
                        if m.sum() < 50:
                            continue
                        tag = f"{setname}:{name}"
                        res[corpus][seed][f"{tag}|delta"] = pearson(pk[m] - ph[m], k[m] - h[m])
                        res[corpus][seed][f"{tag}|k562"] = pearson(pk[m], k[m])
                        res[corpus][seed][f"{tag}|hepg2"] = pearson(ph[m], h[m])

    # Discrimination: how far apart the corpora sit, measured in units of how far apart two
    # seeds of the SAME corpus sit. An endpoint under ~2 cannot rank corpora.
    endpoints = sorted({e for c in res.values() for s in c.values() for e in s})
    rows = []
    for e in endpoints:
        per = {
            c: [s[e] for s in seeds.values() if e in s and s[e] == s[e]] for c, seeds in res.items()
        }
        per = {c: v for c, v in per.items() if len(v) >= 2}
        if len(per) < 2:
            continue
        means = np.array([np.mean(v) for v in per.values()])
        within = np.array([np.std(v, ddof=1) for v in per.values()])
        rep = float(np.sqrt(np.mean(within**2)))
        between = float(np.std(means, ddof=1))
        rows.append(
            {
                "endpoint": e,
                "n_rows": sizes.get(e.split("|")[0], -1),
                "n_corpora": len(per),
                "between_sd": between,
                "replicate_sd": rep,
                "discrimination": (between / rep) if rep > 0 else float("nan"),
                "per_corpus": {c: float(np.mean(v)) for c, v in per.items()},
            }
        )
    rows.sort(
        key=lambda r: -(r["discrimination"] if r["discrimination"] == r["discrimination"] else -1)
    )
    Path(a.out).write_text(json.dumps({"rows": rows, "sizes": sizes}, indent=1))

    print(f"{'endpoint':<40}{'rows':>8}{'disc':>7}{'btwn':>8}{'rep':>8}   best corpus")
    for r in rows:
        if not r["endpoint"].endswith("|delta"):
            continue
        best = max(r["per_corpus"].items(), key=lambda kv: kv[1])
        print(
            f"{r['endpoint'].replace('|delta', ''):<40}{r['n_rows']:>8,}"
            f"{r['discrimination']:>7.1f}{r['between_sd']:>8.4f}{r['replicate_sd']:>8.4f}"
            f"   {best[0][:34]} {best[1]:.3f}"
        )
    print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
