"""How many menu configurations and how many tuned-LegNet seeds should an ensemble hold?

What is known is only the endpoints: the published MPRA-LegNet beats the menu at 30k and
100k, the menu beats it at 10k, and a combined set is best at 10k. Nobody has measured the
curve in between, and "combine them" is not a recipe until it says in what proportion.

This measures it directly. Both families already produce per-member predictions on the
same validation set and the same eval battery, so the whole question is a sweep over
subsets of a prediction matrix -- no training, and no new models.

    for each (n_menu, n_legnet): take that many members of each, fit the study's standard
    non-negative ElasticNet stack on the VALIDATION predictions only, apply it to the eval
    sets, report test r.

TWO THINGS THAT WOULD MAKE IT LIE, both handled:

*Members are taken in a fixed order, and the order is not by test score.* Menu members go
in the menu's own documented order and LegNet seeds in seed order. Picking the best k by
test performance would make every point on the curve a maximum over k choices and the
curve would rise for that reason alone.

*The stack is fitted on validation, never on test.* enet_all_pos does this by construction;
it is restated here because a mixing curve fitted on the set it is scored on would be a
plot of how many parameters were fitted.

    python scratchpad/nov25/mix_ratio.py --menu <dir> --legnet <cell> --out mix.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path(os.environ.get("ALBENCH_REPO", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "orchestration"))

HEADLINE = ("genomic", "ood", "random_32k")


def load_headline(tests_dir: str | None) -> dict[str, tuple[list[str], np.ndarray]]:
    """The three headline sets, read where every other number in the study reads them.

    ``menu.load_test_sets`` resolves ``k562_test_sets``, and that directory does not hold
    ``random_32k`` on this checkout -- it holds ``random_10k`` -- so the default loader
    raises on the set the ledger is written against. The relabelled multicell directory is
    the one bench33 and endpoint_mse score on, so read from there and take the K562 column:
    these students are K562-trained, and scoring them against a different set than the rest
    of the study would make the mixing curve incomparable with the numbers it informs.
    """
    from albench.ensemble.menu import load_test_sets

    root = Path(tests_dir or os.environ.get("ALBENCH_EVAL_MULTICELL", ""))
    if not root.is_dir():
        return {k: v for k, v in load_test_sets().items() if k in HEADLINE}
    out: dict[str, tuple[list[str], np.ndarray]] = {}
    for name in HEADLINE:
        f = root / f"{name}_oracle.multicell.npz"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing; the mixing curve needs all of {HEADLINE}")
        z = np.load(f, allow_pickle=True)
        key = "k562_label" if "k562_label" in z.files else "oracle_mean"
        out[name] = ([str(s) for s in z["sequences"]], np.asarray(z[key], np.float32).ravel())
    return out


def pearson(a, b) -> float:
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or a[ok].std() == 0 or b[ok].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--menu", required=True, help="directory written by `albench menu train`")
    ap.add_argument("--legnet", required=True, help="a tuned-LegNet cell directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-menu", type=int, default=33)
    ap.add_argument("--max-legnet", type=int, default=5)
    ap.add_argument(
        "--tests", default=None, help="relabelled eval dir (default ALBENCH_EVAL_MULTICELL)"
    )
    a = ap.parse_args()

    from ens_util import enet_all_pos

    from albench.ensemble.menu import MenuEnsemble
    from albench.paths import resolve

    vz = np.load(resolve("val_v0c"), allow_pickle=True)
    va_s = [str(s) for s in vz["sequences"]]
    va_y = np.asarray(vz["oracle_labels"], float)
    tests = load_headline(a.tests)
    print(f"validation {len(va_s):,} | eval sets {sorted(tests)}")

    # MenuEnsemble.load refits its own stack on the validation set it is handed. That stack
    # is discarded here -- every point on the curve refits enet_all_pos over its own subset
    # -- but the ensemble will not load without one.
    me = MenuEnsemble.load(a.menu, va_s, va_y)
    mv = me.member_predictions(va_s)
    mt = {k: me.member_predictions([str(s) for s in v[0]]) for k, v in tests.items()}
    print(f"menu: {mv.shape[0]} members")

    from albench.acquisition.legnet_bank import LegNetBank

    bank = LegNetBank(a.legnet)
    lv = bank._member_predictions(va_s)
    lt = {k: bank._member_predictions([str(s) for s in v[0]]) for k, v in tests.items()}
    print(f"legnet: {lv.shape[0]} seeds")

    sub = np.arange(len(va_y))
    rows = []
    n_menu = sorted({0, 1, 2, 4, 8, 12, 16, 20, min(a.max_menu, mv.shape[0])})
    n_leg = sorted({0, 1, 2, 3, min(a.max_legnet, lv.shape[0])})
    for nm in n_menu:
        for nl in n_leg:
            if nm + nl == 0:
                continue
            # A FIXED order, never a choice by test score: the menu's own documented
            # order and seed order for LegNet. Selecting the best k on test would make
            # every point a maximum over k draws and the curve would climb for that reason.
            V = np.concatenate([mv[:nm], lv[:nl]], axis=0).T
            T = {k: np.concatenate([mt[k][:nm], lt[k][:nl]], axis=0).T for k in tests}
            try:
                pred, kept, dropped = enet_all_pos(V, va_y, T, sub)
            except Exception as e:
                rows.append({"n_menu": nm, "n_legnet": nl, "error": f"{type(e).__name__}: {e}"})
                continue
            r = {k: pearson(pred[k], np.asarray(tests[k][1], float)) for k in tests}
            rows.append({"n_menu": nm, "n_legnet": nl, "n_kept": kept, "n_dropped": dropped, **r})
            print(
                f"  menu {nm:>2} + legnet {nl:>1}  kept {kept:>2}  "
                + "  ".join(f"{k} {r[k]:.4f}" for k in sorted(r)),
                flush=True,
            )

    Path(a.out).write_text(json.dumps({"menu": a.menu, "legnet": a.legnet, "rows": rows}, indent=1))
    ok = [r for r in rows if "genomic" in r]
    print(f"-> {a.out}  ({len(ok)} scored, {len(rows) - len(ok)} errored)")
    if not ok:
        # Every combination failing is a broken run, not a curve. Exiting 0 here is what
        # let an all-ValueError file sit on disk looking like a finished result.
        raise SystemExit(
            f"mix_ratio: all {len(rows)} combinations failed, e.g. {rows[0].get('error')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
