"""Does the yeast split leak? Measure it; do not reason about it.

There are no chromosomes here. The human holdout logic -- chr7/13 test, chr19/21/X validation
-- has nothing to attach to, because these are random 80-mers with no genomic coordinate. The
split is therefore a RANDOM split under a fixed seed, which is the natural choice and also the
one that has burnt this project twice: `gc_matched` shared 285-317 sequences with `gc_sweep`,
and `zoonomia_orthologs` pools were 15.4% exact duplicates at every size. Both looked like
generalisation.

Exact overlap is the easy half and `build_yeast_corpus.py` already excludes it by construction.
The half that construction does not cover is NEAR-duplication, and in this dataset it has a
specific and plausible source: the DREAM test set contains 46,641 SNV sequences, which are
ref/alt pairs differing in ONE base. If a corpus row is the reference of a test alternate, the
student has seen a sequence one substitution away from a test sequence, and the thing the SNV
class measures -- the effect of that substitution -- is half memorised.

So this enumerates every single-substitution neighbour of every panel sequence (80 positions x
3 alternatives = 240 per sequence) and looks each up in the corpus. That is exact, not
approximate, and it is the only distance that matters for a pair set built by substitution.

    python scripts/yeast/audit_split.py --corpus outputs/yeast_corpus/random_d600000.npz \\
        --val outputs/yeast_corpus/val_dream20k.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from albench.paths import resolve  # noqa: E402
from albench.yeast.data import PANEL_CLASSES, PANEL_ROLE_OF  # noqa: E402
from albench.yeast.encoding import dream_window, variable_region  # noqa: E402


def neighbours(v: str):
    """Every one-substitution neighbour of an 80-mer."""
    for i, c in enumerate(v):
        for b in "ACGT":
            if b != c:
                yield v[:i] + b + v[i + 1 :]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--val", default=None)
    ap.add_argument("--panel", default=None)
    ap.add_argument("--seed", type=int, default=42, help="the seed the corpus was built with")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    z = np.load(a.corpus, allow_pickle=True)
    corpus_w = set(dream_window([str(s) for s in z["sequences"]]))
    corpus_v = set(variable_region([str(s) for s in z["sequences"]]))

    pz = np.load(a.panel or resolve("yeast_eval_classes"), allow_pickle=True)
    pseq = np.array([str(s) for s in pz["sequences"]], dtype=object)

    rep: dict = {
        "corpus": {"path": a.corpus, "n": len(z["sequences"]), "n_unique_window": len(corpus_w)},
        "split": {
            "kind": "random, no chromosomes exist for these sequences",
            "seed": a.seed,
            "builder": "scripts/yeast/build_yeast_corpus.py",
        },
        "per_class": {},
    }
    if len(corpus_w) != len(z["sequences"]):
        rep["corpus"]["duplicate_rows"] = int(len(z["sequences"]) - len(corpus_w))

    if a.val:
        vz = np.load(a.val, allow_pickle=True)
        vw = set(dream_window([str(s) for s in vz["sequences"]]))
        rep["validation"] = {
            "path": a.val,
            "n": len(vz["sequences"]),
            "exact_overlap_with_corpus": len(vw & corpus_w),
        }

    total_exact = total_near = total_n = 0
    for c in PANEL_CLASSES:
        key = f"cls_{c}"
        if key not in pz.files:
            continue
        idx = np.asarray(pz[key], np.int64)
        seqs = [str(s) for s in pseq[idx]]
        w = dream_window(seqs)
        v = variable_region(seqs)
        exact = sum(x in corpus_w for x in w)
        # Near-duplicates only matter where exact ones do not already exist.
        near = 0
        for vi, wi in zip(v, w):
            if wi in corpus_w:
                continue
            if any(nb in corpus_v for nb in neighbours(vi)):
                near += 1
        rep["per_class"][c] = {
            "role": PANEL_ROLE_OF.get(c, "?"),
            "n": len(seqs),
            "exact_in_corpus": exact,
            "one_substitution_from_corpus": near,
            "frac_compromised": (exact + near) / max(1, len(seqs)),
        }
        total_exact += exact
        total_near += near
        total_n += len(seqs)
    rep["total"] = {
        "n": total_n,
        "exact": total_exact,
        "one_substitution": total_near,
        "frac_compromised": (total_exact + total_near) / max(1, total_n),
    }
    # Length distribution, because a corpus whose rows are not all 150 bp is a different bug.
    rep["corpus"]["window_lengths"] = dict(Counter(len(s) for s in list(corpus_w)[:100000]))

    text = json.dumps(rep, indent=2)
    if a.out:
        Path(a.out).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
