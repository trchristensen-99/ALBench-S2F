"""What do the existing yeast pools actually claim about themselves?

`scripts/build_pool.py` takes `--oracle-id` with a default of `oracle_v3`, which is the
HUMAN K562 oracle. Nothing in the yeast path overrides it, so a yeast pool built with the
documented command carries a human oracle's stamp. That is not a cosmetic problem: the stamp
is the only machine-readable record of which model produced the labels, and the guard in
`experiments/scaling_hp_search.load_chr_train_pool` accepts exactly that string -- so a
mis-stamped yeast pool passes the contamination guard that exists to catch this.

Prints what each pool says, so the claim is on the record rather than inferred.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    out = []
    for pat in sys.argv[1:]:
        for p in sorted(Path().glob(pat)) or [Path(pat)]:
            if not p.exists():
                continue
            z = np.load(p, allow_pickle=True)
            seqs = [str(s) for s in z["sequences"][:5000]]
            y = np.asarray(z["oracle_labels"], np.float32)
            out.append(
                {
                    "file": str(p),
                    "n": int(len(z["sequences"])),
                    "task": str(z["task"]) if "task" in z.files else None,
                    "oracle_id": str(z["oracle_id"]) if "oracle_id" in z.files else None,
                    "label_id": str(z["label_id"]) if "label_id" in z.files else None,
                    "strategy": str(z["strategy"]) if "strategy" in z.files else None,
                    "label_mean_sd": [float(y.mean()), float(y.std())],
                    "median_seq_len": int(np.median([len(s) for s in seqs])),
                    "frac_dream_row_context": float(
                        np.mean(
                            [
                                s.startswith("TGCATTTTTTTCACATC") and s.endswith("GGTTACGGCTGTT")
                                for s in seqs
                            ]
                        )
                    ),
                }
            )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
