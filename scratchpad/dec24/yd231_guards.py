"""yd231: do the new label-source guards fire, and what are the real column variances?

A guard that has never fired is a guard nobody has tested, so every refusal added on
2026-12-24 is exercised here and the job fails if any of them SUCCEEDS. The last section is
not a guard: it reads the actual built corpora and reports var(glucose), var(glycerol),
var(diff) and the loss weights those imply, which is the quantity §3.2(g) is about and which
until now was quoted from a characterisation script rather than from the corpus the students
train on.

CPU only. Nothing here needs a GPU, which is the point: every one of these fails before a
single sequence is encoded.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from albench.core.label_scaling import condition_weights  # noqa: E402
from albench.yeast.data import (  # noqa: E402
    YeastLabelSourceError,
    default_corpus,
    load_corpus,
    load_validation,
    run_label_source,
)
from albench.yeast.standard import ARCH_SEARCH_LABEL_SOURCE, label_source  # noqa: E402

PAIR = REPO / "outputs/yeast_corpus/pair_GluGly_d30000.npz"
SINGLE = REPO / "outputs/yeast_corpus/random_d30000.npz"
PAIRVAL = REPO / "outputs/yeast_corpus/val_glugly20k.npz"
SINGLEVAL = REPO / "outputs/yeast_corpus/val_dream20k.npz"
ORACLE_POOL = REPO / "outputs/grid_pools/yeast_raw/random__g42__27f70532c1.npz"

fail = 0


def must_raise(what, fn, *a, **kw):
    global fail
    try:
        fn(*a, **kw)
    except YeastLabelSourceError as e:
        print(f"  ok   refused: {what}\n       {str(e)[:200]}")
        return
    except Exception as e:  # a different error is not the guard firing
        print(f"  FAIL wrong error for {what}: {type(e).__name__}: {e}")
        fail = 1
        return
    print(f"  FAIL accepted: {what}")
    fail = 1


def must_pass(what, fn, *a, **kw):
    global fail
    try:
        out = fn(*a, **kw)
        print(f"  ok   accepted: {what}")
        return out
    except Exception as e:
        print(f"  FAIL refused {what}: {type(e).__name__}: {e}")
        fail = 1
        return None


print("### 1. the stamps, classified")
for s in ("deboer_measured", "dream_measured", "yeast_dream_rnn_ye43_10fold", "dream_rnn_ye43"):
    print(f"  {s:32s} -> {label_source(s)}")
print(f"  architecture-search default label source: {ARCH_SEARCH_LABEL_SOURCE}")
if ARCH_SEARCH_LABEL_SOURCE != "measured":
    print("  FAIL the search default is not the real experimental labels")
    fail = 1

print("\n### 2. a corpus of the wrong source is refused, in both directions")
must_raise(
    "measured two-condition corpus asked for as ORACLE",
    load_corpus,
    PAIR,
    30000,
    require_label_source="oracle",
)
must_raise(
    "oracle-labelled generated pool asked for as MEASURED",
    load_corpus,
    ORACLE_POOL,
    None,
    require_label_source="measured",
)
must_pass(
    "measured two-condition corpus asked for as MEASURED (the search default)",
    load_corpus,
    PAIR,
    30000,
    require_label_source="measured",
)
must_pass(
    "oracle-labelled generated pool asked for as ORACLE",
    load_corpus,
    ORACLE_POOL,
    None,
    require_label_source="oracle",
)

print("\n### 3. a validation set from the other label source is refused unless asked for")
_, _, ocm = load_corpus(ORACLE_POOL, None)
print(f"  the oracle pool: {ocm['label_id']} ({ocm['label_source']}), {ocm['n']:,} rows")
must_raise(
    "oracle-labelled training pool, MEASURED validation set, no flag",
    load_validation,
    SINGLEVAL,
    None,
    1,
    "oracle",
)
mixed = must_pass(
    "the same pair with the mix allowed (require_label_source=None)",
    load_validation,
    SINGLEVAL,
    None,
    1,
    None,
)
if mixed is not None:
    stamp = run_label_source(ocm["label_source"], mixed[2]["label_source"])
    print(f"       stamped: label_source={stamp!r}")
    if stamp in ("measured", "oracle"):
        print("  FAIL a mixed run is stamped as a pure one")
        fail = 1

print("\n### 4. the defaults resolve to the measured two-condition corpus")
for D in (30000, 600000):
    p = default_corpus(D)
    _, _, m = load_corpus(p, D, require_label_source="measured")
    print(
        f"  D={D:,} -> {Path(p).name}  {m['label_id']} ({m['label_source']}) "
        f"cols={m['n_label_cols']} ({', '.join(m['conditions'])})"
    )
    if m["n_label_cols"] != 2 or m["label_source"] != "measured":
        print("  FAIL the default corpus is not the measured two-condition one")
        fail = 1

print("\n### 5. the real column variances, read off the corpora the students train on")
for name, p, D in (
    ("pair_GluGly 30k", PAIR, 30000),
    ("pair_GluGly 100k", REPO / "outputs/yeast_corpus/pair_GluGly_d100000.npz", 100000),
    ("pair_GluGly 600k", REPO / "outputs/yeast_corpus/pair_GluGly_d600000.npz", 600000),
    ("val_glugly20k", PAIRVAL, None),
    ("random (single) 30k", SINGLE, 30000),
):
    if not Path(p).exists():
        print(f"  {name}: absent")
        continue
    if name.startswith("val"):
        _, y, m = load_validation(p, None, 2, "measured")
    else:
        _, y, m = load_corpus(p, D)
    y = np.asarray(y, np.float64)
    cw = condition_weights(y, mode="auto")
    if y.ndim == 2 and y.shape[1] == 2:
        d = y[:, 0] - y[:, 1]
        print(
            f"  {name:22s} n={len(y):>7,} var={np.var(y[:, 0]):.4f}/{np.var(y[:, 1]):.4f} "
            f"var(diff)={np.var(d):.4f} r(cols)={np.corrcoef(y[:, 0], y[:, 1])[0, 1]:.4f} "
            f"weights={cw.weights[0]:.4f}/{cw.weights[1]:.4f}"
        )
    else:
        print(
            f"  {name:22s} n={len(y):>7,} var={np.var(y):.4f} "
            f"applied={cw.applied} weights={cw.weights.tolist()}"
        )
        if cw.applied:
            print("  FAIL a single-condition corpus got a non-trivial loss weighting")
            fail = 1

print(f"\nyd231 guards fail={fail}")
sys.exit(fail)
