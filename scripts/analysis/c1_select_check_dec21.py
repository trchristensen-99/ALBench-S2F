"""CPU-only dry run of the c1 selection: can every chosen architecture be rebuilt?

WHY separate from the GPU arm: the one thing that can silently ruin this control is an
architecture that will not rebuild from its stored `source`, because the tempting fix --
substituting the next model down -- quietly changes which designs are being tested. This
runs the same pick_top and the same build_and_check on CPU, so a rebuild failure is named
before 82 GPU-hours are spent, and the arm is launched knowing exactly which 8 it holds.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, "/grid/wsbs/home_norepl/christen/ALBench-S2F")
sys.path.insert(0, "/grid/koo/home/christen/nov25_extra/bin")

from albench.arch_search.flank_context import wrap as wrap_ctx  # noqa: E402
from albench.arch_search.harness_standard import FLANK_CTX, SHIFT_MAX  # noqa: E402
from albench.arch_search.validate import build_and_check  # noqa: E402

os.environ.setdefault("AL_ONECYCLE_FULL", "1")
os.environ.setdefault("AL_RC_MODE", "aug")
from retrain_top8 import pick_top  # noqa: E402

GLOB = "/grid/koo/home/christen/nov25_extra/outputs/ar129/*"
top = pick_top(GLOB, 8)
print(f"selected {len(top)} architectures (by VAL pearson, deduplicated by source sha)\n")
import torch  # noqa: E402

ok = 0
for i, m in enumerate(top):
    print(f"A{i}  {m['_cell']}/{m['model_id']}")
    print(
        f"    val={m['val_pearson']:.4f}  test(oracle)={m.get('test_oracle_pearson', float('nan')):.4f}  "
        f"stored n_params={m['n_params']:,}  seed={m.get('seed')}"
    )
    print(f"    stored recipe: {m.get('train_config')}")
    print(f"    idea: {str(m.get('idea'))[:100]}")
    model, v = build_and_check(m["source"], seq_len=200 + 2 * FLANK_CTX, max_params=40_000_000)
    if model is None:
        print(f"    REBUILD FAILED: {v.reason}\n")
        continue
    w = wrap_ctx(model, FLANK_CTX, SHIFT_MAX)
    x = torch.zeros(2, 4, 200 + 2 * (FLANK_CTX + SHIFT_MAX))
    try:
        y = w(x)
        print(
            f"    rebuilt OK: {v.n_params:,} params (stored {m['n_params']:,}, "
            f"{'MATCH' if v.n_params == m['n_params'] else 'DIFFERS'}); wrapped forward -> {tuple(y.shape)}\n"
        )
        ok += 1
    except Exception as e:  # noqa: BLE001
        print(f"    WRAPPED FORWARD FAILED: {type(e).__name__}: {e}\n")
print(f"rebuildable: {ok} of {len(top)}")
