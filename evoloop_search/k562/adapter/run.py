"""Train one design and report its score, using the SAME harness our own loop uses.

WHY IT CALLS OUR TRAINER. The point of this search is to compare evoloop's search strategy
against ours. If the two ran different training code, the comparison would be between
harnesses -- different augmentation, different schedules, different early stopping -- and
nothing could be attributed to the search. So this imports `arch_autoresearch.train_one` and
hands it the same data, the same split, the same input standard, the same recipe sampler and
the same wall-clock budget our loop uses. The only thing that differs between the two systems
is which designs get proposed.

FIVE THINGS THIS USED TO GET WRONG, each of which would have made the comparison meaningless
while producing a full, plausible leaderboard:

  * It never set the training loop's own shift. `train_one` read `AL_SHIFT_MAX` with a
    literal default of 10 and only `aa.main()`'s `--wide` branch ever set it to 0 -- a branch
    this file does not run, under `--export=NONE`, so every design got WideCrop's +-10 over
    REAL bases plus +-10 of ZERO padding: up to 20 bases of displacement with up to 10
    columns of the 240-bp input blanked. ar195's 218 models were trained with 0. The stamp
    hid it, because the harness tuple below omitted exactly that key, so arm1's meta read as
    ar195's minus the one setting that differed. Both halves are fixed: the value comes from
    `harness_shift_max`, and it is stamped.

  * It carved validation at random out of the training pool. That is the branch
    `load_chr_train_pool` refuses (AGENTS.md: chr7/13 are test, chr19/21/X validation, and
    the holdout is absolute) -- a model was selected on the chromosomes it trained on, and
    on a different validation set from every model our loop has produced, so no evoloop
    score could be put beside one of ours. It now calls the loader our loop calls.
  * It assumed ONE output column. The corpus our loop is searching is two-condition
    (K562 + HepG2); a one-output design on it dies on a broadcast error 20 GPU-minutes in,
    which reads as a bad proposal. The width now follows the pool and a mismatch is a
    rejected proposal, stated up front.
  * It replaced the sampled epoch count with the evoloop allowance (800). A one-cycle
    schedule only anneals in its last third, so an 800-epoch schedule early-stopped at 33
    is not a short run, it is a run evaluated at a learning rate it was never meant to be
    evaluated at -- the exact failure task.md warns the agents about. The allowance is now
    the DEFAULT epoch count (set it to the loop's 80), and a design that states its own
    `TRAIN = {"epochs": ...}` keeps it, exactly as a proposal does in our loop.
  * It gave each design the job's whole wall clock. Our models get
    `time_budget.per_model_cap_min(D, gpu)` -- ~118 min on an H100 and ~590 on a V100 at
    D=300k. Unbounded training would have let evoloop win on compute rather than on search.
    The cap is now the same number, counted ACROSS resumes.

RESUME. train_one checkpoints every epoch, so this evaluator can take a short time limit and
be continued after preemption. `evojob.Job` supplies the deadline, the stop request and the
state directory; train_one does the saving. The training seconds already spent are persisted
beside the recipe, because t0 restarts on every start and a per-start cap is not a cap.

WHAT IS HIDDEN. Only the validation score and a few shape diagnostics are returned to the
agents. Every held-out evaluation goes under `diagnostics.hidden`, which evoloop stores and
never shows a writer -- otherwise the search would be fitting the test sets through the
agents' reading of the leaderboard.

WHAT IS WRITTEN FOR THE READOUT. Besides evoloop's own `result.json`, each design writes the
artefact layout our loop writes -- `r00_arch_NNN.npz` (val_pred/test_pred) and
`r00_arch_NNN_meta.json` -- into ONE shared directory, `EVO_CELL_DIR`, plus `labels.npz`
once. One evoloop run is then one "cell" in our vocabulary, and
`scratchpad/dec23/ar195_{diversity,axes,truncation}.py` read it beside our own cells with no
conversion step. Because validation is the full chr19/21/X set for every run, the residual
vectors are aligned across both searches and can be correlated directly.

NO ABSOLUTE PATHS. `evoloop init` copies this file into a search folder, so it cannot find
the repository from `__file__`. Everything it needs is named by an environment variable:

  ALBENCH_REPO   (required unless `albench` already imports) checkout of ALBench-S2F
  EVO_POOL       (required) a K562 pool .npz, as our loop's --reservoir_cache takes
  EVO_D          training rows to draw from it (default: the whole pool), as --D
  EVO_CELL_DIR   where the loop-format artefacts go (default: beside this design's output)
  EVO_BASE_CAP_MIN   H100-equivalent per-model cap; default 0 = the measured budget
  EVO_SEED, EVO_ALLOWANCE, EVO_DATA_FRACTION, EVO_OUT_DIR   set by evoloop
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

import evojob
import numpy as np


def _repo_on_path() -> str:
    """Make `albench` importable, or say exactly what to set."""
    repo = os.environ.get("ALBENCH_REPO", "")
    try:
        import albench

        return repo or os.path.dirname(os.path.dirname(os.path.abspath(albench.__file__)))
    except ImportError:
        pass
    if not repo or not os.path.isdir(os.path.join(repo, "albench")):
        raise SystemExit(
            "ALBENCH_REPO must point at a checkout of ALBench-S2F "
            "(https://github.com/trchristensen-99/ALBench-S2F); got "
            f"{repo!r}. Set it in the `setup:` lines of your evoloop site file."
        )
    for p in (repo, os.path.join(repo, "experiments"), os.path.join(repo, "scripts/program_oct22")):
        if p not in sys.path:
            sys.path.insert(0, p)
    return repo


def _atomic_write(path: str, text: str) -> None:
    with open(path + ".part", "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(path + ".part", path)


def main() -> int:
    job = evojob.Job()
    seed = int(os.environ.get("EVO_SEED", "0"))
    _repo_on_path()
    pool = os.environ.get("EVO_POOL", "")
    if not pool or not os.path.exists(pool):
        raise SystemExit(
            f"EVO_POOL={pool!r} does not exist. It must name a K562 pool .npz of the kind our "
            "loop takes as --reservoir_cache, such as "
            "outputs/grid_pools/k562_nested/genomic_d10000.npz; `albench doctor` says how to "
            "obtain the assets it is built from."
        )

    import torch
    from scaling_hp_search import load_all_test_sets, load_chr_test_genomic, load_chr_train_pool

    from albench.arch_search import arch_autoresearch as aa
    from albench.arch_search.flank_context import wide_onehot
    from albench.arch_search.flank_context import wrap as wrap_ctx

    # The input standard is READ, not retyped. A literal 20/10 here keeps the old value the
    # day the context sweep moves the constant, while claiming to be the standard.
    from albench.arch_search.harness_standard import FLANK_CTX, SHIFT_MAX, harness_shift_max

    # THE TRAINING LOOP'S OWN SHIFT, set explicitly because this file calls train_one
    # directly and so never runs the branch in aa.main() that used to be the only place it
    # was set. Jobs run with --export=NONE, so nothing supplies it either: every design
    # trained here before 2026-12-24 got WideCrop's +-10 over REAL bases plus the loop's
    # +-10 of ZERO padding, in the arm whose whole purpose is that only the search differs
    # from ar195. It is 0 because WideCrop already does the shifting (SHIFT_MAX above is the
    # wrapper's, not the loop's -- they are different numbers with similar names, which is
    # most of why this was missable). It goes in the environment so the stamp below records
    # it, and is passed explicitly so the training path does not depend on the environment.
    HARNESS_SHIFT = harness_shift_max(task="k562", wide=True)
    os.environ["AL_SHIFT_MAX"] = str(HARNESS_SHIFT)
    from albench.core.contrast import contrast_metrics
    from albench.core.run_status import stop_fields
    from albench.core.time_budget import gpu_class, per_model_cap_min

    # --- data: the loader our loop calls, with the arguments our loop passes ---------------
    # chr_val=True is the whole point: validation is the real chr19/21/X set, the same rows
    # for every design and for every model our loop has trained, so the two searches can be
    # compared on aligned residuals rather than on two different validation sets.
    D = int(float(os.environ.get("EVO_D", "0") or 0)) or None
    # No `ref_only=`: it selects between two cache FILENAMES and is read only when no
    # reservoir_cache is given, so passing it here said something true-looking about a pool
    # it has no effect on. EVO_POOL decides which alleles are present.
    tr_s, tr_y, va_s, va_y = load_chr_train_pool(
        D,
        val_frac=0.1,
        seed=0,
        reservoir_cache=pool,
        chr_val=True,
    )
    frac = float(os.environ.get("EVO_DATA_FRACTION", "1") or 1)
    if frac < 1:  # a prefix, so a cheaper screen is a SUBSET of the full run, not another draw
        keep = max(1, int(frac * len(tr_s)))
        tr_s, tr_y = tr_s[:keep], tr_y[:keep]

    ytr = np.asarray(tr_y, np.float32)
    yva = np.asarray(va_y, np.float32)
    n_out = 1 if ytr.ndim == 1 else int(ytr.shape[1])

    def enc(ss):
        return wide_onehot([str(s) for s in ss], FLANK_CTX + SHIFT_MAX)

    Xtr, Xva = enc(tr_s), enc(va_s)

    # The design is imported AFTER n_out is known, so base/model.py can size its head from
    # EVO_N_OUT. A design that hard-codes a width is still checked below.
    os.environ["EVO_N_OUT"] = str(n_out)
    sys.path.insert(0, os.getcwd())
    import model as design  # base/model.py, with the design's block spliced in

    # --- build; a design that cannot be built is a rejected proposal, not a crash ---------
    try:
        net = wrap_ctx(design.build_model(), FLANK_CTX, SHIFT_MAX)
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        with torch.no_grad():
            probe = net(torch.from_numpy(Xtr[:2]))
        width = int(probe.reshape(len(probe), -1).shape[1])
        if width != n_out:
            raise ValueError(
                f"forward returned {width} value(s) per sequence; this corpus has {n_out} "
                f"condition(s), so the final layer must be nn.Linear(..., {n_out})"
            )
    except Exception as exc:
        job.finish(score=None, valid=False, rejected=f"did not build: {type(exc).__name__}: {exc}")
        return 0

    # --- the recipe, and the wall-clock budget, both as our loop sets them -----------------
    # The recipe must be IDENTICAL on a resume. sample_train draws at random on every call,
    # so a continued job would pick a different optimizer, fail to load the checkpoint's
    # parameter groups, and silently start over -- losing exactly the work resume exists to
    # keep. So it is persisted beside the checkpoint and re-read, and a design may state its
    # own recipe (`TRAIN = {...}` in model.py) just as our loop's proposals can.
    spec = getattr(design, "TRAIN", {}) or {}
    rec_path = os.path.join(job.checkpoints, "recipe.json")
    if os.path.exists(rec_path):
        tc = json.load(open(rec_path))
    else:
        import random as _random

        # Seeding the global module did NOT make this deterministic: sample_train's default
        # branch drew from its own fresh random.Random(), so the "deterministic given the
        # seed" claim above was false and a rebuild could pick a different optimizer. The
        # generator is now handed in, which is the only way to say it.
        tc = aa.sample_train(spec, rng=_random.Random(seed))
        # The allowance is the DEFAULT epoch count, not a cap on the schedule. Overriding a
        # design's own epochs with it truncates a one-cycle schedule before it anneals, which
        # costs 0.05-0.18 Pearson r here; set evaluation.allowance to the loop's 80.
        if "epochs" not in spec:
            tc["epochs"] = int(float(os.environ.get("EVO_ALLOWANCE") or tc["epochs"]))
        os.makedirs(job.checkpoints, exist_ok=True)
        _atomic_write(rec_path, json.dumps(tc))
    torch.manual_seed(seed)
    np.random.seed(seed)

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    cap_min = per_model_cap_min(len(tr_s), gpu, float(os.environ.get("EVO_BASE_CAP_MIN", "0") or 0))
    # Counted across resumes: train_one's own clock restarts on every start, so a per-start
    # cap is not a cap at all on a queue that preempts.
    spent_path = os.path.join(job.checkpoints, "spent.json")
    try:
        spent_s = float(json.load(open(spent_path))["train_seconds"])
    except Exception:
        spent_s = 0.0
    remaining_s = max(30.0, cap_min * 60.0 - spent_s)

    def on_epoch(ep, vmse, best):
        job.report(ep + 1, -float(best))  # reported as higher-is-better
        if job.should_stop():
            return "stop"
        if job.out_of_time():
            return "pause"
        return None

    t0 = time.time()
    net, info, used = aa.train_one(
        net,
        Xtr,
        ytr,
        Xva,
        yva,
        tc,
        device="cuda" if torch.cuda.is_available() else "cpu",
        max_sec=remaining_s,
        log=lambda s: print(s, flush=True),
        ckpt_dir=job.checkpoints,
        on_epoch=on_epoch,
        shift_max=HARNESS_SHIFT,
    )
    _atomic_write(
        spent_path, json.dumps({"train_seconds": spent_s + (time.time() - t0), "cap_min": cap_min})
    )
    if info.get("paused"):
        job.pause()  # leaves; the job is submitted again and train_one continues
        return 0
    if net is None:
        job.finish(score=None, valid=False, rejected=info.get("error", "training failed"))
        return 0

    # --- score: validation for the agents, everything else hidden -------------------------
    vp = aa.predict_rc(net, Xva)
    score = aa.pear(vp, yva)
    vr_cols = vcontrast = None
    if n_out > 1 and np.ndim(yva) > 1:
        vr_cols = [aa.pear(np.asarray(vp)[:, j], yva[:, j]) for j in range(n_out)]
        if n_out == 2:
            vcontrast = contrast_metrics(np.asarray(vp, float), np.asarray(yva, float))

    # Every evaluation set is labelled in ONE condition (the 18 human sets are K562 only), so
    # a multi-condition model is scored on them through column 0 and the meta says so.
    def col0(v):
        v = np.asarray(v)
        return v[:, 0] if v.ndim > 1 else v

    te_s, te_oracle, te_true = load_chr_test_genomic()
    te_pred = aa.predict_rc(net, enc(te_s))
    hidden = {"test_genomic": aa.pear(col0(te_pred), te_oracle)}
    hidden["test_genomic_measured"] = aa.pear(col0(te_pred), te_true)
    tests = load_all_test_sets()
    set_pred = {}
    for name, (sq, lab) in sorted(tests.items()):
        set_pred[name] = aa.predict_rc(net, enc(sq))
        hidden[f"test_{name}"] = aa.pear(col0(set_pred[name]), lab)
    # The brief names its held-out metric `test_pearson_genomic`. Alias rather than rename the
    # eval sets, so the other twenty keep the names the rest of the study uses -- without it
    # the leaderboard's test column is blank and the hidden score cannot be read back at all.
    hidden["test_pearson_genomic"] = hidden["test_genomic"]

    # A behaviour descriptor: where this design's validation errors fall, bucketed by true
    # activity. Designs that are wrong in the same places get similar vectors, which is what
    # an archive or a crossover pairing needs. Column 0 for a multi-condition run.
    resid = col0(vp).astype(float) - col0(yva).astype(float)
    y0 = col0(yva).astype(float)
    bins = np.quantile(y0, np.linspace(0, 1, 9))
    sig = [
        float(np.nanmean(resid[(y0 >= lo) & (y0 < hi)]) if ((y0 >= lo) & (y0 < hi)).any() else 0.0)
        for lo, hi in zip(bins[:-1], bins[1:])
    ]

    # --- the loop's own artefact layout, so one reader can see both searches ---------------
    cell = os.environ.get("EVO_CELL_DIR") or job.out
    os.makedirs(cell, exist_ok=True)
    num = int((re.findall(r"\d+", os.path.basename(job.out.rstrip("/"))) or ["0"])[-1])
    mid = f"r00_arch_{num:03d}"

    def savez(name: str, arrays: dict) -> None:
        # The temporary name ends in .npz on purpose: savez_compressed APPENDS .npz to a path
        # that does not, so a ".part" suffix would be saved as ".part.npz" and the rename
        # below would fail on a file that was never written.
        # The pid is in the temporary name because designs share this directory and run at the
        # same time: two of them writing one fixed temporary name would interleave.
        tmp = os.path.join(cell, "%s.%d.part.npz" % (name, os.getpid()))
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, os.path.join(cell, name + ".npz"))

    if not os.path.exists(os.path.join(cell, "labels.npz")):
        lab = {"val_labels": yva, "test_oracle": te_oracle, "test_true": te_true}
        for name, (_sq, lv) in tests.items():
            lab[f"oracle_{name}"] = lv
        savez("labels", lab)
    preds = {"val_pred": vp, "test_pred": te_pred}
    preds.update({f"pred_{k}": v for k, v in set_pred.items()})
    savez(mid, {k: np.asarray(v, np.float32) for k, v in preds.items()})
    meta = {
        "model_id": mid,
        "strategy": "evoloop_search",  # not arch_search: the one field that says which search
        "search": "evoloop",
        "evoloop_run": os.path.basename(os.path.dirname(os.path.dirname(job.out.rstrip("/")))),
        "evoloop_design": os.path.basename(job.out.rstrip("/")),
        "task": "k562",
        "input_length": 200 + 2 * FLANK_CTX,
        "round": 0,
        "n_params": int(n_params),
        "train_config": tc,
        "seed": seed,
        "optimizer_used": used,
        "D": len(tr_s),
        "pool": pool,
        "val_pearson": score,
        "best_val_pearson": score,
        "test_oracle_pearson": hidden["test_genomic"],
        "n_out": n_out,
        "test_scored_column": 0 if n_out > 1 else None,
        "val_pearson_per_col": vr_cols,
        "val_pearson_diff": None if vcontrast is None else vcontrast["r_diff"],
        "val_contrast_recovered": None if vcontrast is None else vcontrast["recovered"],
        "val_contrast": vcontrast,
        "val_mse": info.get("best_val_mse"),
        # From the training loop itself, beside the stamp above: if these two ever disagree,
        # the run says so rather than reading as a clean ar195 twin.
        "shift_max_used": info.get("shift_max_used"),
        **stop_fields(
            info,
            elapsed_s=spent_s + (time.time() - t0),
            cap_s=cap_min * 60,
            epochs_requested=tc.get("epochs"),
        ),
        "gpu": gpu,
        "gpu_class": gpu_class(gpu),
        "harness": {
            k: os.environ[k]
            for k in (
                "AL_RC_MODE",
                "AL_ONECYCLE_FULL",
                "AL_PATIENCE",
                "AL_EMA",
                "AL_RECIPE_MODE",
                # The key whose ABSENCE made arm1's meta read as ar195's. A setting that
                # differs between arms and is missing from the stamp cannot be audited.
                "AL_SHIFT_MAX",
            )
            if os.environ.get(k)
        }
        # Named apart from the wrapper's shift_max on purpose: one slides a wider window
        # over real plasmid, the other pads with zeros, and they used to stack.
        | {
            "flank_ctx": FLANK_CTX,
            "shift_max": SHIFT_MAX,
            "harness_shift_max": HARNESS_SHIFT,
        },
    }
    _atomic_write(os.path.join(cell, mid + "_meta.json"), json.dumps(meta, indent=2, default=str))

    job.finish(
        score=score,
        valid=bool(np.isfinite(score)),
        parameters=int(n_params),
        best_epoch=int(info.get("best_epoch", info.get("epochs_trained", 0)) or 0),
        epochs_run=int(info.get("epochs_trained", 0) or 0),
        signature=sig,
        diagnostics={
            "val_mse": float(info.get("best_val_mse", float("nan"))),
            "train_minutes": round((spent_s + time.time() - t0) / 60, 2),
            "cap_minutes": round(cap_min, 1),
            "truncated_by_time": bool(info.get("truncated_by_time")),
            "n_out": n_out,
            "model_id": mid,
            "hidden": hidden,
        },
        captured={
            "environment": {"framework": f"PyTorch {torch.__version__}", "gpu": gpu},
            "training": {
                "recipe": {k: tc[k] for k in sorted(tc)},
                "input": {
                    "length": 200 + 2 * FLANK_CTX,
                    "flank_ctx": FLANK_CTX,
                    "shift_max": SHIFT_MAX,
                    "harness_shift_max": HARNESS_SHIFT,
                    "rc_averaged": True,
                },
                "data": {"pool": os.path.basename(pool), "D": len(tr_s), "n_out": n_out},
            },
        },
    )
    print(json.dumps({"score": score, "params": n_params, "hidden": len(hidden), "id": mid}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
