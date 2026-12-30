#!/bin/bash
# w300 PREFLIGHT -- prove both data paths end to end on a real GPU before ~270 GPU-hours are
# committed to them.
#
# WHY A PREFLIGHT AND NOT JUST THE GUARDS IN THE WAVE SCRIPTS. The wave scripts' guards fire
# before training and are good, but they check things the LAUNCHER can see: a pool exists, the
# GPU is the right class, claude is on PATH. They cannot tell you that a yeast model comes out
# at 150 bp with AL_SHIFT_MAX=0, or that the human path resolves its 18-set eval panel and
# writes test_pred_ood, because those facts only exist once a model has been TRAINED and a
# meta WRITTEN. This job trains one tiny model on each path and reads the artefacts back.
#
# LANE: fast. Priority 4000, 4 h wall, 2 h100 + 2 v100 -- it is the only lane that starts
# immediately when the H100 lanes are contended, and 4 h is far more than this needs.
#
# This job is DISPOSABLE: it writes to $K/outputs/w300_preflight and nothing reads it
# afterwards. Its only product is the pass/fail printed at the end.
#SBATCH --job-name=w300pre
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=fast
# Set with the QoS, always: fast MaxWall is 04:00:00. A TimeLimit above a QoS MaxWall parks the
# job on QOSMaxWallDurationPerJobLimit and looks exactly like ordinary queueing.
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/%x_%j.log
set -uo pipefail

K=/grid/koo/home/christen/nov25_extra
LIVE=/grid/wsbs/home_norepl/christen/ALBench-S2F
SNAP=$K/w300/repo
PY=$LIVE/.venv/bin/python
OUT=$K/outputs/w300_preflight
rm -rf "$OUT"; mkdir -p "$OUT/yeast" "$OUT/human" || exit 1

export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
export PATH="/grid/wsbs/home_norepl/christen/.local/bin:$PATH"
export CLAUDE_BIN=/grid/wsbs/home_norepl/christen/.local/bin/claude
export LLM_MODEL=claude-opus-4-5
export AL_RC_MODE=aug
export AL_ONECYCLE_FULL=1

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "=== w300 preflight on $GPU_NAME ($(hostname)) ==="
echo "snapshot: $SNAP   sha: $(cat $K/w300/PINNED_SHA 2>/dev/null)"
fail=0

command -v claude >/dev/null && echo "  OK   claude on PATH: $(command -v claude)" || { echo "  FAIL claude not on PATH"; fail=$((fail+1)); }

# ---------------------------------------------------------------- 1. YEAST, one tiny model
# --task yeast, AL_SHIFT_MAX=0 exported (the snapshotted trainer honours the override only
# inside `if args.wide:`, which a yeast run never enters).
echo
echo "--- [1/2] yeast: 1 round x 1 model, D=30000, cap 6 min ---"
(
  export PYTHONPATH="$SNAP:$SNAP/experiments"
  export AL_ARCH_CONTEXT=none
  export AL_SHIFT_MAX=0
  cd "$SNAP" || exit 1
  "$PY" -u -m albench.arch_search.arch_autoresearch \
    --task yeast \
    --reservoir_cache "$SNAP/outputs/yeast_corpus/pair_GluGly_d30000.npz" \
    --val_cache "$SNAP/outputs/yeast_corpus/val_glugly20k.npz" \
    --D 30000 --out_dir "$OUT/yeast" \
    --rounds 1 --per_round 1 --max_params 6000000 \
    --model_max_min 6 --budget_hours 0.6 < /dev/null
) 2>&1 | tail -25
echo "  yeast rc=$?"

# ---------------------------------------------------------------- 2. HUMAN, one tiny model
# NO AL_SHIFT_MAX and NO AL_ARCH_CONTEXT here -- exporting AL_SHIFT_MAX makes the human path
# raise SystemExit when it disagrees with the task standard, and that is the single most
# likely way for the human wave to die six hours in.
echo
echo "--- [2/2] human: 1 round x 1 model, D=30000 multicell, cap 6 min ---"
(
  # LIVE repo, not the snapshot -- paths.py anchors REPO_ROOT on albench.__file__, so human
  # code imported from $SNAP would resolve its repo-relative assets under a tree that excludes
  # outputs/ and 113 GB of data/. This mirrors w300_human_capacity.sbatch exactly, which is the
  # point: a preflight that exercised a different import path would prove nothing.
  export PYTHONPATH="$LIVE:$LIVE/experiments"
  export ALBENCH_REPO="$LIVE"
  export ALBENCH_EVAL_MULTICELL="$K/eval_multicell"
  export HP_ALLOW_UNSTAMPED=1
  cd "$LIVE" || exit 1
  "$PY" -u -m albench.arch_search.arch_autoresearch \
    --task k562 \
    --reservoir_cache "$K/pools_multicell/genomic_d30000/genomic_d30000.multicell.npz" \
    --n_out 2 --D 30000 --out_dir "$OUT/human" \
    --rounds 1 --per_round 1 --max_params 40000000 \
    --model_max_min 6 --budget_hours 0.6 \
    --flank_ctx 20 --shift_max 10 \
    --guidance none --style reflect < /dev/null
) 2>&1 | tail -25
echo "  human rc=$?"

# ---------------------------------------------------------------- 3. read the artefacts back
echo
echo "=== ARTEFACT CHECKS (the point of this job) ==="
"$PY" - "$OUT" <<'PYEOF'
import glob, json, os, sys
root = sys.argv[1]
bad = 0
# task -> (expected input_length, expected harness AL_SHIFT_MAX)
WANT = {"yeast": (150, "0"), "k562": (240, "0")}
for leg, task in (("yeast", "yeast"), ("human", "k562")):
    d = os.path.join(root, leg)
    metas = sorted(glob.glob(os.path.join(d, "r*_arch_*_meta.json")))
    print(f"\n[{leg}] {len(metas)} model meta(s) in {d}")
    if not metas:
        # Zero models is the failure this whole preflight exists to surface. A cell that
        # trains nothing exits 0 and is indistinguishable from a finished one.
        print(f"  FAIL no model meta written for {leg} -- nothing was trained")
        bad += 1
        continue
    m = json.load(open(metas[0]))
    il, sm = WANT[task]
    checks = [
        ("task", m.get("task"), task),
        ("input_length", m.get("input_length"), il),
        ("n_out", m.get("n_out"), 2),
        ("harness.AL_SHIFT_MAX", (m.get("harness") or {}).get("AL_SHIFT_MAX"), sm),
    ]
    for name, got, want in checks:
        ok = str(got) == str(want)
        print(f"  {'OK  ' if ok else 'FAIL'} {name}: {got!r} (expected {want!r})")
        bad += 0 if ok else 1
    # Stamps that make the run auditable rather than merely correct.
    for name in ("D", "n_train", "shift_max_used", "gpu", "time_cap_s", "stop_reason"):
        got = m.get(name)
        ok = got is not None
        print(f"  {'OK  ' if ok else 'FAIL'} {name}: {got!r}")
        bad += 0 if ok else 1
    cfg = os.path.join(d, "config.json")
    if os.path.exists(cfg):
        c = json.load(open(cfg))
        got = c.get("LLM_MODEL")
        ok = got == "claude-opus-4-5"
        print(f"  {'OK  ' if ok else 'FAIL'} config LLM_MODEL: {got!r}")
        bad += 0 if ok else 1
    else:
        print("  FAIL no config.json"); bad += 1
    # The human leg must carry the OOD prediction, because that is the endpoint the whole
    # capacity wave is aimed at and nothing else in the pipeline produces it.
    if task == "k562":
        import numpy as np
        lp, pp = os.path.join(d, "labels.npz"), metas[0].replace("_meta.json", ".npz")
        for p, key in ((lp, "oracle_ood"), (pp, "test_pred_ood")):
            try:
                ok = key in np.load(p, allow_pickle=True)
            except Exception as e:
                ok = False
                print(f"  FAIL {key}: cannot read {p}: {e}")
            if ok:
                print(f"  OK   {key} present in {os.path.basename(p)}")
            else:
                print(f"  FAIL {key} MISSING in {os.path.basename(p)} -- the OOD readout is impossible")
                bad += 1
print(f"\nPREFLIGHT ARTEFACT FAILURES: {bad}")
sys.exit(1 if bad else 0)
PYEOF
rc=$?
echo
if [ $rc -eq 0 ]; then
  echo "w300 PREFLIGHT: PASS -- both paths train, stamp and write their endpoints."
else
  echo "w300 PREFLIGHT: FAIL ($rc) -- do NOT trust the waves until this is explained."
fi
exit $rc
