"""Train one proposed yeast architecture and report its score to evoloop.

WHY IT CALLS OUR HARNESS. The point of running evoloop beside our own AutoResearch loop is
to compare two SEARCH strategies. If the two trained their designs differently the comparison
would be between harnesses -- different augmentation, different schedule, different early
stopping -- and nothing could be attributed to the search. So this evaluator imports
``albench.yeast.harness.train_student``: the same trainer, the same input standard
(``albench/yeast/standard.py``: the 150 bp DREAM window, 4 channels, no shift) and the same
artefact layout that ``scripts/yeast/bench33_yeast.py`` writes. The only thing that differs
between the two systems is which designs get proposed.

Because the artefacts are the same, ``ar195_truncation`` / ``ar195_axes`` / ``ar195_diversity``
read an evoloop run and one of our loop's cells side by side, with no conversion step.

WHAT IS HIDDEN FROM THE AGENTS. Only the validation Pearson is returned as the score. Every
eval-panel number goes under ``diagnostics.hidden``, which evoloop stores and never shows a
writer. Otherwise the search would fit the test panel through the agents' reading of the
leaderboard.

NO ABSOLUTE PATHS. ``evoloop init`` copies this file into a search folder, so it cannot find
the repository from ``__file__``. Everything it needs is named by an environment variable and
every one of them is checked up front, with the command that produces the missing file.

Environment:
  ALBENCH_REPO       (required unless ``albench`` already imports) checkout of ALBench-S2F
  EVO_CORPUS         (required) nested yeast corpus .npz, e.g. pair_GluGly_d600000.npz
                     (the default family: two conditions) or random_d600000.npz (one)
  EVO_VAL            (required) yeast validation cache .npz; it must have the same number
                     of label columns as the corpus -- val_glugly20k.npz for the pair,
                     val_dream20k.npz for a single-condition corpus
  EVO_D              rows to take from the corpus (default: all of it)
  EVO_PANEL          eval-panel directory; ``none`` skips the panel (default: the asset)
  EVO_PANEL_MAX      subsample each panel class to this many rows (default: all)
  EVO_PANEL_CLASSES  comma list of panel classes (default: all of them)
  EVO_RECIPE         a name in ``albench.yeast.harness.RECIPES`` (default: e150)
  EVO_CHANNELS       4 (the yeast standard) or 6 (oracle-compatible); default 4
  EVO_SEED, EVO_ALLOWANCE, EVO_DATA_FRACTION, EVO_OUT_DIR   set by evoloop
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import evojob
import numpy as np


def _repo_on_path() -> None:
    """Make ``albench`` importable, or say exactly what to set."""
    try:
        import albench  # noqa: F401

        return
    except ImportError:
        pass
    repo = os.environ.get("ALBENCH_REPO")
    if not repo or not os.path.isdir(os.path.join(repo, "albench")):
        raise SystemExit(
            "ALBENCH_REPO must point at a checkout of ALBench-S2F "
            "(https://github.com/trchristensen-99/ALBench-S2F); got "
            f"{repo!r}. Set it in the `setup:` lines of your evoloop site file."
        )
    for p in (repo, os.path.join(repo, "experiments")):
        if p not in sys.path:
            sys.path.insert(0, p)


def _require(var: str, what: str, how: str) -> str:
    path = os.environ.get(var)
    if not path:
        raise SystemExit(f"{var} is not set. It must name {what}. {how}")
    if not os.path.exists(path):
        raise SystemExit(f"{var}={path} does not exist. It must name {what}. {how}")
    return path


BUILD = (
    "Build it with scripts/yeast/build_yeast_corpus.py from the DREAM 2022 release "
    "(Zenodo 10633252, doi:10.5281/zenodo.10633252); `albench doctor` lists the assets."
)


def main() -> int:
    job = evojob.Job()
    _repo_on_path()

    corpus_path = _require("EVO_CORPUS", "a nested yeast corpus .npz", BUILD)
    val_path = _require("EVO_VAL", "the yeast validation cache .npz", BUILD)

    import torch

    from albench.yeast.data import PANEL_CLASSES, load_corpus, load_eval_panel, load_validation
    from albench.yeast.harness import RECIPES, load_arch, save_labels, train_student
    from albench.yeast.standard import INPUT_LEN

    # --- data: the same corpus, split and panel a bench33_yeast run would use --------------
    D = int(float(os.environ.get("EVO_D", "0") or 0)) or None
    tr_s, tr_y, c_meta = load_corpus(corpus_path, D)
    # `data.fraction` in the brief trains the search on part of the corpus and retrains the
    # winners on all of it. Take a PREFIX, because the corpora are nested: a prefix of one is
    # the smaller corpus, so a fractional run differs from a full one only in how much data
    # it saw.
    frac = float(os.environ.get("EVO_DATA_FRACTION", "1") or 1)
    if frac < 1:
        n = max(1, int(frac * len(tr_s)))
        tr_s, tr_y = tr_s[:n], tr_y[:n]
    # The corpus decides the condition count; a validation set that disagrees is refused by
    # name rather than reshaped, so an evoloop search cannot train on two conditions and
    # select on one.
    # ... and it must come from the same label SOURCE: measured de Boer / DREAM values, or
    # the ye43 oracle's predictions. Training on one and selecting on the other runs happily
    # and reports a plausible number for a comparison nobody made. EVO_MIXED_LABEL_SOURCES=1
    # allows the one legitimate mix (an oracle-labelled pool, which has no oracle-labelled
    # validation set), and the stamp on every artefact then says so.
    _mixed = os.environ.get("EVO_MIXED_LABEL_SOURCES", "") == "1"
    va_s, va_y, v_meta = load_validation(
        val_path,
        train_seqs=tr_s,
        n_cols=c_meta["n_label_cols"],
        require_label_source=None if _mixed else c_meta["label_source"],
    )

    panel_env = os.environ.get("EVO_PANEL", "")
    if panel_env.lower() == "none":
        panel: dict = {}
    else:
        classes = tuple((os.environ.get("EVO_PANEL_CLASSES") or ",".join(PANEL_CLASSES)).split(","))
        panel = load_eval_panel(
            panel_env or None,
            classes=classes,
            max_per_class=int(float(os.environ.get("EVO_PANEL_MAX", "0") or 0)) or None,
        )
        # Nothing upstream guarantees the corpus excludes the panel: our builder does, a
        # corpus from elsewhere has made no such promise. Checking it here costs a set
        # intersection and is the difference between a held-out number and a memorised one.
        leaks = {k: len(set(tr_s).intersection(v[0])) for k, v in panel.items()}
        if any(leaks.values()):
            raise SystemExit(
                f"the training corpus contains eval-panel sequences: {leaks}. Rebuild it with "
                f"scripts/yeast/build_yeast_corpus.py, which excludes the panel by construction."
            )

    # --- build: a design that cannot be built is a rejected proposal, not a crash ----------
    # evoloop writes the design to `model.py` in the job's working directory, with the marked
    # block spliced in. `load_arch` takes that path and wants a class `Net` -- the same
    # contract every reference architecture and every proposal of our own loop obeys.
    arch_path = os.path.join(os.getcwd(), "model.py")
    channels = int(os.environ.get("EVO_CHANNELS", "4"))
    try:
        # n_out is passed in case the design accepts it (a reference architecture does); a
        # proposal that takes no arguments writes its own output width and is unaffected.
        _, build = load_arch(
            arch_path, n_out=(1 if tr_y.ndim == 1 else int(tr_y.shape[1])), seq_len=INPUT_LEN
        )
        net = build()
        with torch.no_grad():
            probe = net(torch.zeros(2, channels, INPUT_LEN))
        if probe.reshape(len(probe), -1).shape[1] != (1 if tr_y.ndim == 1 else tr_y.shape[1]):
            raise ValueError(
                f"forward returned shape {tuple(probe.shape)}; the corpus has "
                f"{1 if tr_y.ndim == 1 else tr_y.shape[1]} label column(s)"
            )
        del net, probe
    except Exception as exc:
        job.finish(score=None, valid=False, rejected=f"did not build: {type(exc).__name__}: {exc}")
        return 0

    # --- train ----------------------------------------------------------------------------
    # The allowance is in epochs, so it replaces the recipe's own epoch count rather than
    # capping it: a OneCycle schedule that anneals over 150 epochs and is cut off at 40 is not
    # a 40-epoch run, it is a truncated one, and the handoff's §1.5 is about exactly that
    # confusion. Shortening the ALLOWANCE shortens the schedule.
    recipe_name = os.environ.get("EVO_RECIPE", "e150")
    if recipe_name not in RECIPES:
        raise SystemExit(f"EVO_RECIPE={recipe_name!r}; choose one of {sorted(RECIPES)}")
    recipe = dict(RECIPES[recipe_name], name=recipe_name)
    if job.allowance:
        recipe["epochs"] = int(job.allowance)

    # A design may state its own recipe, as a proposal to our own loop can: `TRAIN = {...}` in
    # model.py. Architecture and recipe are not separable here (transplanting one strong
    # model's recipe onto another architecture has cost 0.02-0.07 Pearson), so a design that
    # needs a particular schedule must be able to say so.
    sys.path.insert(0, os.getcwd())
    import model as design  # noqa: E402

    recipe.update(getattr(design, "TRAIN", {}) or {})

    stop = {"asked": False}

    def on_epoch(ep: int, val_r: float, best: float):
        """evoloop's early-stopping ladder and status read this; it also ends weak runs."""
        job.report(ep + 1, float(best))
        if job.should_stop():
            stop["asked"] = True
            return "stop"
        return None

    t0 = time.time()
    out_dir = Path(job.out)
    save_labels(out_dir, va_y, panel)
    try:
        meta = train_student(
            out_dir=out_dir,
            name="r00_menu_000",
            arch=arch_path,
            recipe=recipe,
            train_seqs=tr_s,
            train_y=tr_y,
            val_seqs=va_s,
            val_y=va_y,
            panel=panel,
            seed=job.seed,
            seed_index=0,
            corpus_meta=c_meta,
            val_meta=v_meta,
            channels=channels,
            # The two loops exist to vary the search ALGORITHM and nothing else (§4.5). A
            # loss that differs between them would be a second axis, silently, inside the
            # one comparison the second loop is bought for -- so this takes the same default
            # as the architecture loop and is overridable the same way.
            loss_standardize=os.environ.get("EVO_LOSS_STANDARDIZE", "auto"),
            log=lambda s: print(s, flush=True),
            on_epoch=on_epoch,
        )
    except Exception as exc:
        job.finish(score=None, valid=False, rejected=f"{type(exc).__name__}: {exc}")
        return 0

    # --- score: validation for the agents, the panel hidden --------------------------------
    report = meta["report"]
    score = float(report["val_pearson"])
    hidden = {k: v for k, v in report.items() if k.startswith("test_")}

    # A behaviour descriptor: where this design's validation errors fall, bucketed by true
    # activity. Designs wrong in the same places get similar vectors, which is what an archive
    # or a crossover pairing needs -- and what §1.1 of the handoff measures corpora with.
    vp = np.load(out_dir / "r00_menu_000.npz")["val_pred"].reshape(len(va_y), -1)[:, 0]
    yv = np.asarray(va_y, float).reshape(len(va_y), -1)[:, 0]
    resid = vp - yv
    edges = np.quantile(yv, np.linspace(0, 1, 9))
    sig = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (yv >= lo) & (yv < hi)
        sig.append(float(np.nanmean(resid[m])) if m.any() else 0.0)

    job.finish(
        score=score,
        valid=bool(np.isfinite(score)),
        parameters=int(meta["n_params"]),
        best_epoch=int(meta["best_epoch"]),
        epochs_run=len(meta["history"]),
        signature=sig,
        stopped_early=stop["asked"],
        diagnostics={
            "val_pearson_forward_only": meta["val_pearson_forward_only"],
            "train_minutes": round((time.time() - t0) / 60, 2),
            "hidden": hidden,
        },
        captured={
            "environment": {"framework": f"PyTorch {torch.__version__}"},
            "training": {
                "recipe": {k: recipe[k] for k in sorted(recipe)},
                "input": {
                    "length": INPUT_LEN,
                    "channels": channels,
                    "window": "the 150 bp DREAM window (albench/yeast/standard.py)",
                    "shift_max": 0,
                    "rc_averaged": True,
                },
                "corpus": c_meta.get("label_id", ""),
            },
        },
    )
    print(json.dumps({"score": score, "params": meta["n_params"], "hidden": len(hidden)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
