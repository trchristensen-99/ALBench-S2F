"""First look at the Vaishnav 2022 complex-vs-defined yeast data.

The meeting's expectation is that complex (YPD-like, the Glu file) against defined (SC_Ura)
is a BIGGER contrast than the carbon-source pairs we have, where galactose-vs-glycerol
correlates 0.880 and the widest pair, glucose-vs-glycerol, correlates 0.776. This checks
that before any model is trained on it, because the whole reason to adopt the dataset is the
size of that contrast.

One thing to be careful about and the reason the paired file matters: the two training sets
are separate random libraries, so a correlation between them is not defined -- there is no
sequence measured in both. The native-promoter file IS paired (the same S288C promoters
measured in both media), so it is the only honest estimate of the cross-medium contrast, and
it is on real promoters rather than random sequence.

A second caution worth recording: their complex-media file is labelled Glu, and our de Boer
carbon-source file is also called Glu. They are different experiments on a different axis,
so the two must not be pooled on the strength of a shared label.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read_pairs(path: Path, limit: int | None = None):
    seqs, vals = [], []
    with open(path) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 2:
                continue
            try:
                v = float(p[1])
            except ValueError:
                continue
            seqs.append(p[0])
            vals.append(v)
            if limit and len(seqs) >= limit:
                break
    return seqs, np.asarray(vals, np.float32)


def gc(seqs):
    return np.array([(s.count("G") + s.count("C")) / max(1, len(s)) for s in seqs], np.float32)


def describe(name, seqs, vals):
    g = gc(seqs)
    lens = np.array([len(s) for s in seqs])
    print(
        f"{name}: n={len(seqs):,}  len {lens.min()}-{lens.max()} (mode {np.bincount(lens).argmax()})"
    )
    print(
        f"   expression mean {vals.mean():.3f} sd {vals.std():.3f} "
        f"range [{vals.min():.2f}, {vals.max():.2f}]"
    )
    print(f"   GC mean {g.mean():.3f} sd {g.std():.3f}")
    return {
        "n": len(seqs),
        "mean": float(vals.mean()),
        "sd": float(vals.std()),
        "gc": float(g.mean()),
        "len_mode": int(np.bincount(lens).argmax()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/grid/koo/home/christen/vaishnav2022")
    ap.add_argument("--limit", type=int, default=2_000_000, help="rows to read per training file")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = Path(a.dir)
    out = {}

    for label, fn in (
        ("complex (Glu)", "complex_media_training_data_Glu.txt"),
        ("defined (SC_Ura)", "defined_media_training_data_SC_Ura.txt"),
    ):
        f = D / fn
        if not f.exists():
            print(f"{label}: NOT DOWNLOADED YET ({fn})")
            continue
        s, v = read_pairs(f, a.limit)
        if s:
            out[label] = describe(label, s, v)

    # The paired comparison, the number the dataset was adopted for.
    nat = D / "S288C_reference_promoter_expression_in_both_media.tsv"
    if nat.exists():
        rows = [ln.rstrip("\n").split("\t") for ln in open(nat)]
        head = rows[0]
        print(f"\nnative promoters in both media: {len(rows) - 1:,} rows, columns {head[:6]}")
        num = []
        for r in rows[1:]:
            vals = []
            for x in r[1:]:
                try:
                    vals.append(float(x))
                except ValueError:
                    vals.append(np.nan)
            num.append(vals)
        M = np.array(num, float)
        # Take the first two fully finite numeric columns as the two media.
        good = [i for i in range(M.shape[1]) if np.isfinite(M[:, i]).mean() > 0.9]
        if len(good) >= 2:
            x, y = M[:, good[0]], M[:, good[1]]
            m = np.isfinite(x) & np.isfinite(y)
            r = float(np.corrcoef(x[m], y[m])[0, 1])
            d = x[m] - y[m]
            out["paired_native"] = {
                "n": int(m.sum()),
                "r": r,
                "sd_diff": float(d.std()),
                "sd_a": float(x[m].std()),
                "sd_b": float(y[m].std()),
                "cols": [head[good[0] + 1], head[good[1] + 1]],
            }
            print(
                f"   r(complex, defined) on native promoters = {r:.4f}  "
                f"(n={m.sum():,}, sd of the difference {d.std():.3f})"
            )
            print("\n   for comparison, de Boer carbon sources (400k paired random seqs):")
            print("     galactose vs glycerol  r=0.8796   <- the pair we use")
            print("     glucose vs galactose   r=0.8210")
            print("     glucose vs glycerol    r=0.7763   <- widest carbon-source pair")
            verdict = (
                "WIDER than every carbon-source pair"
                if r < 0.7763
                else "NOT wider than the widest carbon-source pair"
            )
            out["verdict"] = verdict
            print(f"   -> complex vs defined is {verdict}")
            print("   NOTE: native promoters, not random sequence, so this is not a like-for-like")
            print("   comparison with the carbon-source numbers above; it is the only paired")
            print("   estimate available, since the two training libraries share no sequences.")
    else:
        print("\nnative-promoter file not downloaded yet")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
