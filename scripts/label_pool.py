"""Label one generated cell with the oracle ensemble, atomically.

Extracted from a heredoc that lived inside a site-specific sbatch file, where it was
invisible to readers, untestable, and would have been lost when that file was retired.

Two properties matter more than they look:

  ATOMIC WRITE. The output is written to a temporary file and renamed. A rename is
  atomic on POSIX, so a job killed mid-write cannot leave a truncated file that later
  passes the `is it already labelled?` check and silently poisons a training set.

  PROVENANCE. `oracle_id` is stamped into the output. Pools labelled by a different
  oracle are indistinguishable from good ones once written, and this project has
  already had to audit its way back out of exactly that.

  PROVENANCE IS CARRIED, NOT RE-LISTED. This used to write a fixed whitelist of seven
  keys, so labelling a run_al selection SILENTLY DROPPED `acq_method`, `acq_from`,
  `acq_seed`, `acq_selected` and the per-row `source` column. The damage was not
  theoretical: 24 of the 30 rx190 arm artefacts record `acq_method_stamp: null`, so
  which rule produced them rests on a command-line argument with nothing to check it
  against; `rx190_build_arm_data_dec22.py`'s guard `acq_selected != n_add` could never
  fire because the key was gone; and the realised reservoir mixture -- the whole point
  of handing a rule several reservoirs -- was recoverable only by matching sequences
  back to a pool that may not outlive the selection. Anything the input carries and
  this script does not own is copied through.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="src", required=True, help="generated cell .npz")
    ap.add_argument("--out", dest="dst", required=True, help="destination .npz")
    ap.add_argument("--task", default="k562")
    ap.add_argument("--oracle", default="ag_s2")
    ap.add_argument(
        "--oracle-id",
        default="oracle_v3",
        help="provenance stamp written into the output; must name the ensemble actually used",
    )
    args = ap.parse_args()

    if Path(args.dst).exists() and Path(args.dst).stat().st_size > 0:
        print(f"SKIP already labelled: {args.dst}")
        return 0

    from experiments.exp1_1_scaling import _load_oracle
    from scripts.generate_labeled_pools import _label_sequences

    z = np.load(args.src, allow_pickle=True)
    seqs = [str(s) for s in z["sequences"]]
    # The stamp must not be able to lie: --oracle-id is only RECORDED, while the
    # checkpoint comes from _load_oracle / AG_S2_ORACLE_DIR. Record what was actually
    # loaded alongside it so a mismatch is detectable after the fact.
    _resolved = os.environ.get("AG_S2_ORACLE_DIR", "").strip() or "<default>"
    print(f"oracle_id stamp = {args.oracle_id!r}; checkpoint dir = {_resolved}")
    oracle = _load_oracle(args.task, oracle_type=args.oracle)
    lab = np.asarray(_label_sequences(oracle, seqs), dtype=np.float32).ravel()

    if lab.shape[0] != len(seqs):
        raise SystemExit(f"oracle returned {lab.shape[0]} labels for {len(seqs)} sequences")
    if not np.isfinite(lab).all():
        n = int((~np.isfinite(lab)).sum())
        raise SystemExit(
            f"{n} non-finite labels; refusing to write. A NaN here becomes a training "
            f"set that looks fine and a student that learns nothing from those rows."
        )

    # Keys this script OWNS: it computed them, so the input's versions are stale.
    # Everything else the input carries is provenance and travels with the labels.
    owned = {"sequences", "oracle_labels", "labels", "oracle_id", "oracle_dir"}
    carried = {k: z[k] for k in z.files if k not in owned}
    dropped_before = ("acq_method", "acq_from", "acq_seed", "acq_selected", "source")
    kept = [k for k in dropped_before if k in carried]
    if kept:
        print(f"carrying selection provenance through the labelling pass: {kept}")
    for key, default in (("strategy", "unknown"), ("params", "{}"), ("seed", -1)):
        # Optional provenance: reservoir pools carry these, but eval-set inputs and
        # any ad-hoc {sequences}-only npz do not. Requiring them raised
        # KeyError('strategy is not a file in the archive') and killed the whole job
        # AFTER the oracle had already scored every sequence.
        carried.setdefault(key, default)

    tmp = args.dst + ".tmp.npz"
    np.savez_compressed(
        tmp,
        sequences=np.array(seqs, dtype=object),
        oracle_labels=lab,
        oracle_id=args.oracle_id,
        oracle_dir=_resolved,
        **carried,
    )
    os.replace(tmp, args.dst)
    print(f"wrote {len(lab):,} labels -> {args.dst}  mean={lab.mean():.3f} sd={lab.std():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
