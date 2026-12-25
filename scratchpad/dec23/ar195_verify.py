"""Read every setting back out of a cell's OWN artefacts, never out of the launcher.

Each item here was silently wrong at some point this week, and in every case the launcher
printed the right thing while the run did something else: LLM_MODEL defaulted to sonnet for
139 cells, AL_RC_MODE was never set and cost 0.032 genomic r, AR_PER/AR_ROUNDS were applied
and then clobbered by a `case` fallback, and a flat time cap truncated 6 of 8 architectures
to 5-112 epochs of 300 while reporting cap_hit=False. So the only evidence this script will
accept is config.json, labels.npz and the model metas.

Usage:
  ar195_verify.py <cell-dir-or-glob> [...] [--rounds N --per_round N --elites N --n_out N
                                            --flank_ctx N --shift_max N]
With no expectations given, every cell is reported and only the settings that are
self-evidently wrong (model, RC mode, the standard, the n_out/label-column agreement) fail.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--rounds", type=int)
ap.add_argument("--per_round", type=int)
ap.add_argument("--elites", type=int)
ap.add_argument("--n_out", type=int, default=2)
ap.add_argument("--flank_ctx", type=int)
ap.add_argument("--shift_max", type=int)
ap.add_argument(
    "--logs",
    default="",
    help="glob of the wave's slurm logs. Only the proposer can be audited from logs rather "
    "than artefacts: a round whose LLM call fails is PRINTED and then skipped, leaving no "
    "file behind, so a cell drained by a session limit finishes early with exit 0 and looks "
    "exactly like a cell that finished.",
)
a = ap.parse_args()

# The standard is read from the module, so this check fails if a launcher ever drifts from it
# -- which is the whole reason ar129's "taken from harness_standard" comment was worth nothing.
#
# PER TASK, because there are two standards and they are deliberately different. The human
# one is 20 real plasmid bases each side of a 200-bp insert, shifted +-10, giving seq_len 240
# and wide=True. The yeast one is the 150 bp DREAM window with no flank context and no shift
# (the whole yeast construct is 223 bases; the flank does not extend, it runs out), so wide
# is False and ctx is (0, 10) by convention. Until 2026-12-24 this script asserted the human
# numbers unconditionally and therefore FAILED every yeast cell on three checks that are
# correct for it. The task is read off the artefact, which is exactly the rule this script
# exists to enforce.
try:
    from albench.arch_search.harness_standard import FLANK_CTX as STD_F
    from albench.arch_search.harness_standard import INPUT_LEN as STD_LEN
    from albench.arch_search.harness_standard import SHIFT_MAX as STD_S
except Exception:  # the verifier must still run outside the repo venv
    STD_F, STD_S, STD_LEN = 20, 10, 240
try:
    from albench.yeast.standard import INPUT_LEN as Y_LEN
except Exception:
    Y_LEN = 150

#: task -> (flank_ctx, shift_max, seq_len, wide expected?)
TASK_STANDARD = {
    "k562": (STD_F, STD_S, STD_LEN, True),
    "yeast": (-1, -1, Y_LEN, False),
}

dirs: list[Path] = []
for pat in a.dirs:
    dirs += [Path(p) for p in sorted(glob.glob(pat)) if Path(p).is_dir()]
if not dirs:
    raise SystemExit("ar195_verify: no cell directories matched")

failed = 0
for d in dirs:
    bad: list[str] = []
    cfg_p = d / "config.json"
    if not cfg_p.exists():
        print(f"{d.name:32s} NO config.json yet (cell has not loaded its pool)")
        continue
    cfg = json.load(open(cfg_p))
    g = cfg.get("args", {})
    h = g.get("harness", {})
    task = g.get("task", "k562")
    if task not in TASK_STANDARD:
        bad.append(f"task={task!r} -- no input standard is declared for it")
    t_F, t_S, t_LEN, t_wide = TASK_STANDARD.get(task, TASK_STANDARD["k562"])
    want_F = a.flank_ctx if a.flank_ctx is not None else t_F
    want_S = a.shift_max if a.shift_max is not None else t_S

    if cfg.get("LLM_MODEL") != "claude-opus-4-5":
        bad.append(f"LLM_MODEL={cfg.get('LLM_MODEL')!r}")
    if h.get("AL_RC_MODE") != "aug":
        bad.append(f"AL_RC_MODE={h.get('AL_RC_MODE')!r} (unset default `consistency` = -0.032 r)")
    if h.get("AL_ONECYCLE_FULL") != "1":
        bad.append(f"AL_ONECYCLE_FULL={h.get('AL_ONECYCLE_FULL')!r}")
    if t_wide:
        # The human standard has to show up in BOTH places: the harness block is what
        # training read, ctx_F/ctx_S is what the encoder and the proposer's contract were
        # built from. The yeast path writes neither, because it has no flank context at all.
        for k, want in (("flank_ctx", want_F), ("shift_max", want_S)):
            if h.get(k) != want:
                bad.append(f"harness {k}={h.get(k)!r} wanted {want}")
        if (g.get("ctx_F"), g.get("ctx_S")) != (want_F, want_S):
            bad.append(f"ctx_F/ctx_S={(g.get('ctx_F'), g.get('ctx_S'))} wanted {(want_F, want_S)}")
        if not g.get("wide"):
            bad.append("wide=False -- the insert was ZERO-PADDED to seq_len, not given real flanks")
    else:
        # A yeast run that somehow acquired flank context has attached HUMAN plasmid to a
        # yeast promoter, which is the worst version of this bug, not a lesser one.
        if g.get("wide"):
            bad.append(f"wide=True on task={task} -- {t_LEN} bp window, no flank context")
        if g.get("flank_ctx", -1) >= 0 or g.get("shift_max", -1) >= 0:
            bad.append(
                f"flank_ctx/shift_max={(g.get('flank_ctx'), g.get('shift_max'))} on "
                f"task={task} -- both must be -1 (albench/yeast/standard.py)"
            )
    if g.get("seq_len") != t_LEN:
        bad.append(f"seq_len={g.get('seq_len')} wanted {t_LEN} for task={task}")

    n_out = g.get("n_out")
    if n_out != a.n_out:
        bad.append(f"n_out={n_out} wanted {a.n_out}")
    # The decisive multi-condition check, and the one that was misread for a week: the
    # VALIDATION labels must carry the same number of columns as the training targets.
    # labels.npz is written by the loop itself after both column guards have passed.
    lab_p = d / "labels.npz"
    vcols = None
    if lab_p.exists():
        vl = np.load(lab_p, allow_pickle=True)["val_labels"]
        vcols = 1 if np.ndim(vl) == 1 else int(np.shape(vl)[1])
        if vcols != a.n_out:
            bad.append(f"val_labels has {vcols} column(s), n_out={a.n_out}")
    for k, want in (("rounds", a.rounds), ("per_round", a.per_round), ("elites", a.elites)):
        if want is not None and g.get(k) != want:
            bad.append(f"{k}={g.get(k)!r} wanted {want} (the AR_PER/AR_ROUNDS clobber)")
    # slow_nice is preemptible. Without --resume a preemption does not cost the model in
    # flight, it costs the whole cell: the loop restarts at round 0 in a directory that
    # already holds models, and the requeue trap would faithfully do that forever.
    if not g.get("resume"):
        bad.append("resume=False -- a preemption restarts this cell from round 0")

    metas = []
    for m in sorted(d.glob("*_meta.json")):
        try:
            metas.append(json.load(open(m)))
        except Exception:
            pass
    tr = [m for m in metas if m.get("val_pearson") is not None]
    caps = {m.get("time_cap_s") for m in tr if m.get("time_cap_s")}
    trunc = [m for m in tr if m.get("truncated_by_time")]
    scored_col = {m.get("test_scored_column") for m in tr if "test_scored_column" in m}
    # Every eval set has labels in ONE condition -- the 18 human sets are K562 only and the
    # yeast DREAM panel is glucose only -- so a two-column prediction MUST pick a column and
    # the choice has to be in the artefact. pear() now raises rather than ravelling, but a
    # run that never stamped the column cannot be audited later.
    if a.n_out > 1 and tr and scored_col - {0}:
        bad.append(f"test_scored_column={scored_col} -- the single-condition panel needs 0")
    if a.n_out > 1 and tr and not scored_col:
        bad.append("no test_scored_column stamped on any scored model")
    # The endpoint the library is actually bought for. A two-condition cell that never
    # computed it did not measure the hardest half of the task it set the proposer.
    if a.n_out > 1 and tr and not any(m.get("val_contrast_recovered") is not None for m in tr):
        bad.append(
            "no val_contrast_recovered on any scored model -- the contrast endpoint "
            "r2_diff x var(diff) was never computed"
        )
    # WHICH KIND OF LABEL, and UNDER WHICH LOSS. A cell is a leaderboard: its models are
    # ranked against each other, so two label sources or two losses inside one cell is two
    # experiments in one table and nothing in the per-model numbers says so. The loop refuses
    # to create that state; this is the check that it did, read from the models themselves
    # rather than from the loop's own guard files.
    srcs = {m.get("label_source") for m in tr if m.get("label_source")}
    if len(srcs) > 1:
        bad.append(f"models disagree on label_source: {sorted(srcs)}")
    stds = {
        bool((m.get("loss_standardization") or {}).get("applied"))
        for m in tr
        if m.get("loss_standardization")
    }
    if len(stds) > 1:
        bad.append("models disagree on whether the loss was standardised per condition")
    if task == "yeast" and tr and not srcs:
        bad.append("no label_source stamped on any scored model (pre-2026-12-24 cell?)")

    eps = [m.get("epochs_trained") for m in tr if m.get("epochs_trained")]
    req = [m.get("epochs_requested") for m in tr if m.get("epochs_requested")]
    vp = sorted(m["val_pearson"] for m in tr)
    cap_txt = ("/".join(f"{c / 60:.0f}m" for c in sorted(caps))) if caps else "?"
    status = "FAIL" if bad else ("ok  " if tr else "live")
    print(
        f"{status} {d.name:34s} task={task} {g.get('rounds')}x{g.get('per_round')} "
        f"el={g.get('elites')} "
        f"n_out={n_out} valcols={vcols} rc={h.get('AL_RC_MODE')} ctx={g.get('ctx_F')}/{g.get('ctx_S')} "
        + (f"labels={'/'.join(sorted(srcs))} " if srcs else "")
        + (f"std_loss={'/'.join(str(s) for s in sorted(stds))} " if stds else "")
        + f"| {len(tr)}/{len(metas)} scored, cap {cap_txt}, epochs {min(eps, default='-')}-"
        + f"{max(eps, default='-')} of req {min(req, default='-')}-{max(req, default='-')}, "
        + f"{len(trunc)} truncated"
        + (f", val_r max {vp[-1]:.4f} med {vp[len(vp) // 2]:.4f}" if vp else "")
    )
    # The two numbers the proposer was told it is judged on. The DIFFERENCE is the one that
    # separates a real two-condition model from one that predicts a single number and copies
    # it: that model scores well on each column and near zero on their difference.
    cols = [m.get("val_pearson_per_col") for m in tr if m.get("val_pearson_per_col")]
    dif = [m.get("val_pearson_diff") for m in tr if m.get("val_pearson_diff") is not None]
    rec = [
        m.get("val_contrast_recovered") for m in tr if m.get("val_contrast_recovered") is not None
    ]
    cond = ("glucose", "glycerol") if task == "yeast" else ("K562", "HepG2")
    if cols:
        k = [c[0] for c in cols]
        hh = [c[1] for c in cols if len(c) > 1]
        print(
            f"       per-condition val r: {cond[0]} med {np.median(k):.4f}"
            + (f", {cond[1]} med {np.median(hh):.4f}" if hh else "")
            + (f", DIFFERENCE med {np.median(dif):.4f} max {max(dif):.4f}" if dif else "")
        )
    # The endpoint the library is actually bought for: ABSOLUTE recovered contrast,
    # r2_diff x var(diff), not a ratio -- a ratio rewards the easy pair whose differences
    # are smallest. A cell whose models have a respectable r_diff and a near-zero recovered
    # contrast has a difference head that never left its initialisation.
    if rec:
        print(
            f"       contrast recovered (r2_diff x var_diff): med {np.median(rec):.4f} "
            f"max {max(rec):.4f} over {len(rec)} models"
        )
    for b in bad:
        print(f"       !! {b}")
    failed += bool(bad)

print(f"\n{len(dirs)} cells, {failed} with a configuration mismatch")
raise SystemExit(1 if failed else 0)
