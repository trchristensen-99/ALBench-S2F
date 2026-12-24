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
try:
    from albench.arch_search.harness_standard import FLANK_CTX as STD_F
    from albench.arch_search.harness_standard import INPUT_LEN as STD_LEN
    from albench.arch_search.harness_standard import SHIFT_MAX as STD_S
except Exception:  # the verifier must still run outside the repo venv
    STD_F, STD_S, STD_LEN = 20, 10, 240
want_F = a.flank_ctx if a.flank_ctx is not None else STD_F
want_S = a.shift_max if a.shift_max is not None else STD_S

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

    if cfg.get("LLM_MODEL") != "claude-opus-4-5":
        bad.append(f"LLM_MODEL={cfg.get('LLM_MODEL')!r}")
    if h.get("AL_RC_MODE") != "aug":
        bad.append(f"AL_RC_MODE={h.get('AL_RC_MODE')!r} (unset default `consistency` = -0.032 r)")
    if h.get("AL_ONECYCLE_FULL") != "1":
        bad.append(f"AL_ONECYCLE_FULL={h.get('AL_ONECYCLE_FULL')!r}")
    # The standard has to show up in BOTH places: the harness block is what training read,
    # ctx_F/ctx_S is what the encoder and the proposer's contract were built from.
    for k, want in (("flank_ctx", want_F), ("shift_max", want_S)):
        if h.get(k) != want:
            bad.append(f"harness {k}={h.get(k)!r} wanted {want}")
    if (g.get("ctx_F"), g.get("ctx_S")) != (want_F, want_S):
        bad.append(f"ctx_F/ctx_S={(g.get('ctx_F'), g.get('ctx_S'))} wanted {(want_F, want_S)}")
    if not g.get("wide"):
        bad.append("wide=False -- the insert was ZERO-PADDED to seq_len, not given real flanks")
    if g.get("seq_len") != STD_LEN:
        bad.append(f"seq_len={g.get('seq_len')} wanted INPUT_LEN={STD_LEN}")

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
    # The eval panel is K562-only (18 sets, all 1-D), so a two-column prediction MUST pick a
    # column and the choice has to be in the artefact. pear() now raises rather than
    # ravelling, but a run that never stamped the column cannot be audited later.
    if a.n_out > 1 and tr and scored_col - {0}:
        bad.append(f"test_scored_column={scored_col} -- the K562-only panel needs column 0")
    if a.n_out > 1 and tr and not scored_col:
        bad.append("no test_scored_column stamped on any scored model")

    eps = [m.get("epochs_trained") for m in tr if m.get("epochs_trained")]
    req = [m.get("epochs_requested") for m in tr if m.get("epochs_requested")]
    vp = sorted(m["val_pearson"] for m in tr)
    cap_txt = ("/".join(f"{c / 60:.0f}m" for c in sorted(caps))) if caps else "?"
    status = "FAIL" if bad else ("ok  " if tr else "live")
    print(
        f"{status} {d.name:34s} {g.get('rounds')}x{g.get('per_round')} el={g.get('elites')} "
        f"n_out={n_out} valcols={vcols} rc={h.get('AL_RC_MODE')} ctx={g.get('ctx_F')}/{g.get('ctx_S')} "
        f"| {len(tr)}/{len(metas)} scored, cap {cap_txt}, epochs {min(eps, default='-')}-"
        f"{max(eps, default='-')} of req {min(req, default='-')}-{max(req, default='-')}, "
        f"{len(trunc)} truncated"
        + (f", val_r max {vp[-1]:.4f} med {vp[len(vp) // 2]:.4f}" if vp else "")
    )
    # The two numbers the proposer was told it is judged on. The DIFFERENCE is the one that
    # separates a real two-condition model from one that predicts a single number and copies
    # it: that model scores well on each column and near zero on their difference.
    cols = [m.get("val_pearson_per_col") for m in tr if m.get("val_pearson_per_col")]
    dif = [m.get("val_pearson_diff") for m in tr if m.get("val_pearson_diff") is not None]
    if cols:
        k = [c[0] for c in cols]
        h = [c[1] for c in cols if len(c) > 1]
        print(
            f"       per-condition val r: K562 med {np.median(k):.4f}"
            + (f", HepG2 med {np.median(h):.4f}" if h else "")
            + (f", DIFFERENCE med {np.median(dif):.4f} max {max(dif):.4f}" if dif else "")
        )
    for b in bad:
        print(f"       !! {b}")
    failed += bool(bad)

print(f"\n{len(dirs)} cells, {failed} with a configuration mismatch")
raise SystemExit(1 if failed else 0)
