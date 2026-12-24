"""Train yeast students on one corpus and score them on the yeast eval panel.

The yeast sibling of ``scripts/program_oct22/bench33_legnet.py``. One job trains several
seeds of one (architecture, recipe) on one corpus and writes the artefacts the shared
analysis tools read -- see ``albench/yeast/harness.py`` for the layout and what differs from
the human harness.

    python scripts/yeast/bench33_yeast.py --D 30000 --arch dream_rnn --cfg e60 \
        --seeds 0=123456,1=654321 --corpus outputs/yeast_corpus/random_d600000.npz

With no ``--corpus`` it resolves the ``yeast_corpus`` asset and takes ``random_d{D}.npz``
from it; with no ``--val`` it resolves ``yeast_val_cache``. Both report how to obtain
themselves if they are missing, which is the whole reason they are declared assets.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from albench.paths import resolve  # noqa: E402
from albench.yeast.data import (  # noqa: E402
    PANEL_CLASSES,
    load_corpus,
    load_eval_panel,
    load_validation,
)
from albench.yeast.harness import RECIPES, save_labels, train_student  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("bench33_yeast")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--D", type=int, required=True)
    ap.add_argument("--arch", default="dream_rnn", help="reference name or path to a Net file")
    ap.add_argument("--cfg", default="e60", choices=sorted(RECIPES))
    ap.add_argument("--seeds", default="0=123456", help="comma list of index=seed")
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--val", default=None)
    ap.add_argument("--panel", default=None)
    ap.add_argument("--classes", default=",".join(PANEL_CLASSES))
    ap.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="subsample each eval class (0 = all). A smoke run wants this small; a real run "
        "must not use it, because a subsampled panel is a different endpoint.",
    )
    ap.add_argument("--out-root", default=str(REPO / "outputs/yeast_bench"))
    ap.add_argument("--channels", type=int, default=4, choices=[4, 6])
    ap.add_argument("--save-weights", action="store_true")
    a = ap.parse_args()

    corpus_path = (
        Path(a.corpus) if a.corpus else Path(resolve("yeast_corpus")) / f"random_d{a.D}.npz"
    )
    tr_s, tr_y, c_meta = load_corpus(corpus_path, a.D)
    va_s, va_y, v_meta = load_validation(a.val, train_seqs=tr_s)
    panel = load_eval_panel(
        a.panel, classes=tuple(a.classes.split(",")), max_per_class=a.max_per_class or None
    )
    # The panel must not overlap what the student trained on, and nothing upstream of here
    # guarantees it: the corpus builder excludes the panel, but a corpus from elsewhere
    # (scripts/build_pool.py, a collaborator's file) has made no such promise.
    train_set = set(tr_s)
    leaks = {k: len(train_set.intersection(v[0])) for k, v in panel.items()}
    if any(leaks.values()):
        raise SystemExit(
            f"the training corpus contains eval-panel sequences: {leaks}. Rebuild it with "
            f"scripts/yeast/build_yeast_corpus.py, which excludes the panel by construction."
        )

    tag = Path(corpus_path).stem.split("_d")[0]
    out = Path(a.out_root) / f"yeast_{a.arch}_{a.cfg}_{a.D // 1000}k_{tag}"
    save_labels(out, va_y, panel)
    log.info(
        "corpus=%s (%s) D=%d val=%s n=%d panel=%s",
        corpus_path.name,
        c_meta["label_id"],
        len(tr_s),
        Path(v_meta["path"]).name,
        v_meta["n"],
        {k: len(v[0]) for k, v in panel.items()},
    )

    recipe = dict(RECIPES[a.cfg], name=a.cfg)
    for kv in a.seeds.split(","):
        i, s = kv.split("=")
        name = f"r{int(i):02d}_menu_000"
        if (out / f"{name}_meta.json").exists():
            log.info("already done: %s", name)
            continue
        train_student(
            out_dir=out,
            name=name,
            arch=a.arch,
            recipe=recipe,
            train_seqs=tr_s,
            train_y=tr_y,
            val_seqs=va_s,
            val_y=va_y,
            panel=panel,
            seed=int(s),
            seed_index=int(i),
            corpus_meta=c_meta,
            val_meta=v_meta,
            save_weights=a.save_weights,
            channels=a.channels,
            log=log.info,
        )
    log.info("DONE %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
