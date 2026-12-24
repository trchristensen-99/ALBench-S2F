"""Train one design and report its score, using the SAME harness our own loop uses.

WHY IT CALLS OUR TRAINER. The point of this search is to compare evoloop's search strategy
against ours. If the two ran different training code, the comparison would be between
harnesses -- different augmentation, different schedules, different early stopping -- and
nothing could be attributed to the search. So this imports `arch_autoresearch.train_one` and
hands it the same data, the same input standard and the same recipe our loop uses. The only
thing that differs between the two systems is which designs get proposed.

RESUME. train_one now checkpoints every epoch, so this evaluator can take a short time limit
and be continued after preemption. `evojob.Job` supplies the deadline, the stop request and
the state directory; train_one does the saving.

WHAT IS HIDDEN. Only the validation score and a few shape diagnostics are returned to the
agents. Every held-out evaluation goes under `diagnostics.hidden`, which evoloop stores and
never shows a writer -- otherwise the search would be fitting the test sets through the
agents' reading of the leaderboard.

NO ABSOLUTE PATHS. `evoloop init` copies this file into a search folder, so it cannot find
the repository from `__file__`. Everything it needs is named by an environment variable:

  ALBENCH_REPO   (required unless `albench` already imports) checkout of ALBench-S2F
  EVO_POOL       (required) a nested K562 pool .npz, e.g. genomic_d10000.npz
  EVO_EVALSETS   directory of `*_oracle.npz` held-out sets; omit to score validation only
  EVO_SEED, EVO_ALLOWANCE, EVO_DATA_FRACTION, EVO_OUT_DIR   set by evoloop
"""

from __future__ import annotations

import json
import os
import sys
import time

import evojob
import numpy as np

FLANK_CTX, SHIFT_MAX = 20, 10  # the student input standard; not a free parameter here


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


def pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main() -> int:
    job = evojob.Job()
    seed = int(os.environ.get("EVO_SEED", "0"))
    repo = _repo_on_path()
    pool = os.environ.get("EVO_POOL", "")
    if not pool or not os.path.exists(pool):
        raise SystemExit(
            f"EVO_POOL={pool!r} does not exist. It must name a nested K562 pool .npz, such as "
            "outputs/grid_pools/k562_nested/genomic_d10000.npz; `albench doctor` says how to "
            "obtain the assets it is built from."
        )

    import torch

    from albench.arch_search import arch_autoresearch as aa
    from albench.arch_search.flank_context import wide_onehot
    from albench.arch_search.flank_context import wrap as wrap_ctx

    sys.path.insert(0, os.getcwd())
    import model as design  # base/model.py, with the design's block spliced in

    # --- data: the same pool, split and framing the loop uses -----------------------------
    z = np.load(pool, allow_pickle=True)
    seqs = np.asarray(z["sequences"], dtype=object)
    y = np.asarray(z["oracle_labels"], np.float32)
    frac = float(os.environ.get("EVO_DATA_FRACTION", "1") or 1)
    rng = np.random.default_rng(0)  # the split is fixed across designs, not per seed
    order = rng.permutation(len(seqs))
    n_val = max(1, int(0.1 * len(order)))
    va, tr = order[:n_val], order[n_val:]
    if frac < 1:
        tr = tr[: max(1, int(frac * len(tr)))]

    def enc(ss):
        return wide_onehot([str(s) for s in ss], FLANK_CTX + SHIFT_MAX)

    Xtr, ytr = enc(seqs[tr]), y[tr]
    Xva, yva = enc(seqs[va]), y[va]

    # --- build; a design that cannot be built is a rejected proposal, not a crash ---------
    try:
        net = wrap_ctx(design.build_model(), FLANK_CTX, SHIFT_MAX)
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        with torch.no_grad():
            probe = net(torch.from_numpy(Xtr[:2]))
        if probe.reshape(len(probe), -1).shape[1] != 1:
            raise ValueError(f"forward returned shape {tuple(probe.shape)}, expected one value")
    except Exception as exc:
        job.finish(score=None, valid=False, rejected=f"did not build: {type(exc).__name__}: {exc}")
        return 0

    # --- train, with the loop's own recipe and its resume hooks ---------------------------
    # The recipe must be IDENTICAL on a resume. sample_train draws at random on every call,
    # so a continued job would pick a different optimizer, fail to load the checkpoint's
    # parameter groups, and silently start over -- losing exactly the work resume exists to
    # keep. So it is persisted beside the checkpoint and re-read, and a design may state its
    # own recipe (`TRAIN = {...}` in model.py) just as our loop's proposals can.
    rec_path = os.path.join(job.checkpoints, "recipe.json")
    if os.path.exists(rec_path):
        tc = json.load(open(rec_path))
    else:
        import random as _random

        _random.seed(seed)  # deterministic given the seed, so a rebuild matches
        tc = aa.sample_train(getattr(design, "TRAIN", {}) or {})
        tc["epochs"] = int(float(os.environ.get("EVO_ALLOWANCE", tc["epochs"])))
        os.makedirs(job.checkpoints, exist_ok=True)
        with open(rec_path + ".part", "w") as fh:
            json.dump(tc, fh)
        os.replace(rec_path + ".part", rec_path)
    torch.manual_seed(seed)
    np.random.seed(seed)

    def on_epoch(ep, vmse, best):
        job.report(ep + 1, -float(best))  # reported as higher-is-better
        if job.should_stop():
            return "stop"
        if job.out_of_time():
            return "pause"
        return None

    t0 = time.time()
    net, info, _ = aa.train_one(
        net,
        Xtr,
        ytr,
        Xva,
        yva,
        tc,
        device="cuda" if torch.cuda.is_available() else "cpu",
        max_sec=10**9,  # the deadline is evojob's; this cap would hide a pause
        log=lambda s: print(s, flush=True),
        ckpt_dir=job.checkpoints,
        on_epoch=on_epoch,
    )
    if info.get("paused"):
        job.pause()  # leaves; the job is submitted again and train_one continues
        return 0
    if net is None:
        job.finish(score=None, valid=False, rejected=info.get("error", "training failed"))
        return 0

    # --- score: validation for the agents, everything else hidden -------------------------
    vp = aa.predict_rc(net, Xva)
    score = pearson(vp, yva)

    hidden = {}
    ev = os.environ.get("EVO_EVALSETS") or os.path.join(repo, "data/k562/test_sets_ag_s2_chrsplit")
    if os.path.isdir(ev):
        for f in sorted(os.listdir(ev)):
            if not f.endswith("_oracle.npz"):
                continue
            t = np.load(os.path.join(ev, f), allow_pickle=True)
            # oracle_mean is the canonical label on these sets; oracle_labels is what the
            # pools use, and true_label is the measured value where one exists. Take the
            # first that is present rather than assuming one naming.
            key = next(
                (k for k in ("oracle_mean", "oracle_labels", "true_label") if k in t.files), None
            )
            if "sequences" not in t.files or key is None:
                continue
            name = f[: -len("_oracle.npz")]
            hidden[f"test_{name}"] = pearson(
                aa.predict_rc(net, enc(np.asarray(t["sequences"], dtype=object))),
                np.asarray(t[key], np.float32),
            )

    # A behaviour descriptor: where this design's validation errors fall, bucketed by true
    # activity. Designs that are wrong in the same places get similar vectors, which is what
    # an archive or a crossover pairing needs.
    resid = np.asarray(vp, float) - np.asarray(yva, float)
    bins = np.quantile(yva, np.linspace(0, 1, 9))
    sig = [
        float(
            np.nanmean(resid[(yva >= lo) & (yva < hi)]) if ((yva >= lo) & (yva < hi)).any() else 0.0
        )
        for lo, hi in zip(bins[:-1], bins[1:])
    ]

    job.finish(
        score=score,
        valid=bool(np.isfinite(score)),
        parameters=int(n_params),
        best_epoch=int(info.get("best_epoch", info.get("epochs_trained", 0)) or 0),
        epochs_run=int(info.get("epochs_trained", 0) or 0),
        signature=sig,
        diagnostics={
            "val_mse": float(info.get("best_val_mse", float("nan"))),
            "train_minutes": round((time.time() - t0) / 60, 2),
            "hidden": hidden,
        },
        captured={
            "environment": {"framework": f"PyTorch {torch.__version__}"},
            "training": {
                "recipe": {k: tc[k] for k in sorted(tc)},
                "input": {
                    "length": 240,
                    "flank_ctx": FLANK_CTX,
                    "shift_max": SHIFT_MAX,
                    "rc_averaged": True,
                },
            },
        },
    )
    print(json.dumps({"score": score, "params": n_params, "hidden": len(hidden)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
