"""Is the newly built full-scale pair corpus an EXTENSION of the rungs already on disk, or a
different corpus that happens to share their names?

WHY THIS IS NOT PARANOIA. The size rungs 30k/100k/300k/600k are already being trained on by
live jobs, and every claim this study makes about D rests on the smaller rungs being prefixes
of the larger one -- "the only thing that changed is how much data". The build is
deterministic given seed 42, but the permutation it draws depends on the LENGTH of the
deduplicated pool, and that length depends on `held_out_sequences()`, which reads two
validation assets off disk. If either of those changed, the permutation changes, every rung
is a different sample, and nothing in the output says so: the files would have the same names,
the same stamp, the same row counts and plausible labels. Only a row-for-row comparison
against the old files catches it.

So this compares, for every size that exists on BOTH sides, the sequences and the labels
element by element -- and it reports the denominator of every check it runs, because a
comparison that silently iterated over an empty intersection prints a confident OK.

It also re-states the three properties the brief asked for as measurements rather than as
construction arguments: label_source is the de Boer GEO stamp and not the DREAM Zenodo one
(that mis-stamp has been fixed in this repo once already and is worth re-checking every
build), there are zero duplicate rows, and the reused validation set is disjoint from the new
full-scale pool both exactly and one substitution out.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

NEW = Path(sys.argv[1])
OLD_DIRS = [Path(p) for p in sys.argv[2:]]

DEBOER = "deboer_measured"
fail = 0


def load(p: Path):
    z = np.load(p, allow_pickle=True)
    return [str(s) for s in z["sequences"]], np.asarray(z["oracle_labels"], float), z


def say(ok: bool, msg: str) -> None:
    global fail
    print(f"  [{'OK ' if ok else 'FAIL'}] {msg}")
    if not ok:
        fail = 1


print("############ 1. what the build produced ############")
new_files = sorted(NEW.glob("pair_GluGly_d*.npz"), key=lambda p: int(p.stem.split("_d")[1]))
if not new_files:
    print(f"  no pair_GluGly_d*.npz under {NEW} -- the build produced nothing")
    raise SystemExit(1)
for p in new_files:
    s, y, z = load(p)
    stamp = str(z["label_id"])
    prov = json.loads(str(z["provenance"]))
    n_uniq = len(set(s))
    print(
        f"  {p.name:<28} n={len(s):>9,}  unique={n_uniq:>9,}  dup={len(s) - n_uniq:>6}  "
        f"cols={y.shape[1] if y.ndim > 1 else 1}  stamp={stamp}"
    )
    say(len(s) == n_uniq, f"{p.name}: 0 duplicate rows (measured over {len(s):,})")
    say(stamp == DEBOER, f"{p.name}: label_source stamp is {DEBOER!r}, not the DREAM Zenodo id")
    say(
        "GSE104878" in str(prov.get("accession", "")),
        f"{p.name}: accession names GEO GSE104878 -- got {prov.get('accession', '')[:60]!r}",
    )
    say(
        y.ndim == 2 and y.shape[1] == 2 and np.isfinite(y).all(),
        f"{p.name}: two label columns, all finite",
    )

print()
print("############ 2. are the EXISTING rungs prefixes of the new build? ############")
biggest_s, biggest_y, _ = load(new_files[-1])
checked = 0
for od in OLD_DIRS:
    if not od.is_dir():
        print(f"  (absent, not checked: {od})")
        continue
    olds = sorted(od.glob("pair_GluGly_d*.npz"), key=lambda p: int(p.stem.split("_d")[1]))
    print(f"  --- {od}  ({len(olds)} existing rungs)")
    if not olds:
        say(False, f"{od}: 0 existing rungs found -- nothing was compared")
        continue
    for p in olds:
        os_, oy, _ = load(p)
        n = len(os_)
        same_seq = os_ == biggest_s[:n]
        same_lab = np.array_equal(oy, biggest_y[:n])
        say(
            same_seq and same_lab,
            f"{p.name}: all {n:,} rows identical in order to the head of "
            f"{new_files[-1].name} (sequences {same_seq}, labels {same_lab})",
        )
        checked += 1
say(checked > 0, f"prefix comparison ran over {checked} existing rung files (denominator)")

print()
print("############ 3. nestedness inside the new build ############")
for small, big in zip(new_files, new_files[1:]):
    ss, sy, _ = load(small)
    bs, by, _ = load(big)
    n = len(ss)
    say(
        ss == bs[:n] and np.array_equal(sy, by[:n]),
        f"{small.name} is a prefix of {big.name} ({n:,} rows)",
    )

print()
print("############ 4. the REUSED validation set against the new full-scale pool ############")
# The brief asks that val_glugly20k be reused rather than re-carved, so the number every
# earlier yeast run was selected on stays the same number. The build writes its own copy from
# the same seed; if that copy is not row-for-row the old one, reuse is not reuse.
new_val = NEW / "val_glugly20k.npz"
old_val = None
for od in OLD_DIRS:
    if (od / "val_glugly20k.npz").exists():
        old_val = od / "val_glugly20k.npz"
        break
if new_val.exists() and old_val is not None:
    ns, ny, _ = load(new_val)
    os_, oy, _ = load(old_val)
    say(
        ns == os_ and np.array_equal(ny, oy),
        f"rebuilt val_glugly20k is row-for-row the existing one at {old_val} "
        f"({len(os_):,} rows) -- reuse is safe",
    )
else:
    say(False, f"validation comparison skipped: new={new_val.exists()} old={old_val}")

print()
print("  (exact + one-substitution disjointness is measured by scripts/yeast/audit_split.py,")
print("   run against the largest new corpus in the same job -- see section 5 of the log.)")

print()
print(f"w340_verify_corpus fail={fail}")
raise SystemExit(fail)
