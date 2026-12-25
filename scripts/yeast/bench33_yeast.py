"""Train yeast students on one corpus and score them on the yeast eval panel.

The yeast sibling of ``scripts/program_oct22/bench33_legnet.py``. One job trains several
seeds of one (architecture, recipe) on one corpus and writes the artefacts the shared
analysis tools read -- see ``albench/yeast/harness.py`` for the layout and what differs from
the human harness.

    python scripts/yeast/bench33_yeast.py --D 30000 --arch dream_rnn --cfg e60 \
        --seeds 0=123456,1=654321

THE DEFAULT IS THE TWO-CONDITION CORPUS, because that is the setting the real experiments
run in: with no ``--corpus`` this resolves the ``yeast_corpus`` asset and takes
``pair_GluGly_d{D}.npz`` from it -- glucose and glycerol, measured, two label columns. Pass
``--family random`` for the single-condition DREAM corpus, which is still supported and is
the right thing for pretraining and for comparison with the published challenge.

With no ``--val`` the validation set is chosen by the corpus's COLUMN COUNT, not by its
name: a one-column corpus gets ``yeast_val_cache`` and a two-column corpus gets
``yeast_pair_val_cache``. Pass one explicitly and it is checked against the corpus and
refused if they disagree, rather than being reshaped to fit. All of these are declared
assets, so a missing one reports how to obtain itself.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from albench.yeast.data import (  # noqa: E402
    DEFAULT_CORPUS_FAMILY,
    PANEL_CLASSES,
    PANEL_CONDITION,
    PANEL_CONDITION_COLUMN,
    default_corpus,
    load_corpus,
    load_eval_panel,
    load_validation,
    run_label_source,
)
from albench.yeast.harness import RECIPES, save_labels, train_student  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("bench33_yeast")

#: The default corpus family. Two-condition glucose/glycerol, because that is the setting the
#: real experiments run in -- a single-condition default optimises students that cannot be
#: selected on the contrast objective at all. Defined in albench/yeast/data.py so the student
#: harness and the architecture search cannot drift apart about what "the default" is.
DEFAULT_FAMILY = DEFAULT_CORPUS_FAMILY


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--D", type=int, required=True)
    ap.add_argument("--arch", default="dream_rnn", help="reference name or path to a Net file")
    ap.add_argument("--cfg", default="e60", choices=sorted(RECIPES))
    ap.add_argument("--seeds", default="0=123456", help="comma list of index=seed")
    ap.add_argument(
        "--family",
        default=DEFAULT_FAMILY,
        help="corpus family inside the yeast_corpus asset, used when --corpus is not given. "
        f"The default {DEFAULT_FAMILY!r} is the two-condition glucose/glycerol corpus, which "
        "is the setting the experiments run in. 'random' is the single-condition DREAM "
        "corpus.",
    )
    ap.add_argument("--corpus", default=None)
    ap.add_argument(
        "--val",
        default=None,
        help="validation set. Default: the yeast validation asset whose column count matches "
        "the corpus (yeast_pair_val_cache for two conditions, yeast_val_cache for one).",
    )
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
    ap.add_argument(
        "--label-source",
        default=None,
        choices=["measured", "oracle"],
        help="which kind of labels this student may train on. Default: whatever the corpus "
        "carries, with the validation set required to match it. Pass one to assert it, and "
        "a corpus of the other kind is refused by name.",
    )
    ap.add_argument(
        "--allow-mixed-label-sources",
        action="store_true",
        help="allow a validation set from the other label source than the corpus (an "
        "oracle-labelled generated pool has no oracle-labelled validation set). Every "
        "artefact is then stamped label_source='mixed(train=...,val=...)'.",
    )
    ap.add_argument(
        "--standardize-loss",
        default="auto",
        choices=["auto", "on", "off"],
        help="balance the loss across conditions, weighting each by 1/var of its training "
        "column (weights rescaled to mean 1, so the loss magnitude is unchanged). auto: on "
        "for a two-condition corpus, off for a single-condition one.",
    )
    a = ap.parse_args()

    corpus_path = Path(a.corpus) if a.corpus else default_corpus(a.D, a.family)
    tr_s, tr_y, c_meta = load_corpus(corpus_path, a.D, require_label_source=a.label_source)
    # The corpus decides how many conditions there are; the validation set agrees with it or
    # is refused by name. Nothing here reshapes one into the other. It must also come from
    # the same label SOURCE: selecting on oracle predictions a student trained on
    # measurements (or the reverse) is a comparison nobody made, and both halves look fine.
    va_s, va_y, v_meta = load_validation(
        a.val,
        train_seqs=tr_s,
        n_cols=c_meta["n_label_cols"],
        require_label_source=None if a.allow_mixed_label_sources else c_meta["label_source"],
    )
    run_src = run_label_source(c_meta["label_source"], v_meta["label_source"])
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
    if a.standardize_loss != "auto":
        # A directory holds one experiment. Two students with the same name, the same
        # corpus and different losses are not a seed pair, and the A/B that measured this
        # would have overwritten half of itself.
        out = Path(f"{out}_std{a.standardize_loss}")
    _mixed = [
        (p.name, j.get("label_source"), (j.get("loss_standardization") or {}).get("applied"))
        for p in sorted(out.glob("*_meta.json"))
        for j in [json.loads(p.read_text())]
        if j.get("label_source") not in (None, run_src)
    ]
    if _mixed:
        raise SystemExit(
            f"{out} already holds students trained on {_mixed[0][1]!r} labels and this run "
            f"would add {run_src!r} ones. Use a different --out-root."
        )
    save_labels(out, va_y, panel)
    log.info(
        "corpus=%s (%s, %s labels) D=%d cols=%d (%s) val=%s n=%d cols=%d panel=%s",
        corpus_path.name,
        c_meta["label_id"],
        run_src,
        len(tr_s),
        c_meta["n_label_cols"],
        ", ".join(c_meta["conditions"]),
        Path(v_meta["path"]).name,
        v_meta["n"],
        v_meta["n_label_cols"],
        {k: len(v[0]) for k, v in panel.items()},
    )
    if c_meta["n_label_cols"] > 1:
        log.info(
            "two-condition run: the eval panel is measured in %s only, so it scores column "
            "%d; the contrast endpoint r2_diff x var(diff) is reported on the validation set",
            PANEL_CONDITION,
            PANEL_CONDITION_COLUMN,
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
            loss_standardize=a.standardize_loss,
            log=log.info,
        )
    log.info("DONE %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
