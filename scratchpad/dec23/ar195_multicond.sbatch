#!/bin/bash
# ar195: restart the architecture search MULTI-CONDITION (K562 + HepG2, exactly two outputs),
# varying the LOOP SETUP across cells so we learn what produces DIFFERENT architectures.
#
# WHY A LOOP-SETUP EXPERIMENT AND NOT MORE MODELS. Across 307 models and 27 cells, prediction
# r was 0.9392 within a cell against 0.9394 between cells, and residual r 0.7132 against
# 0.7064. Re-running one cell produced as much functional diversity as changing the loop. The
# one axis that moved anything was ROUND WIDTH: shape_r2x12 sat at 0.634 residual r and
# supplied all eight of the most complementary pairs. So width is the primary axis here and
# every other axis is measured against it -- and two cells are plain REPLICATES of the ends of
# the width ladder, because without them a between-cell difference cannot be told from the
# re-run noise that has swallowed every previous comparison.
#
# MODEL COUNT IS HELD FIXED at 8 for every 300k cell (rounds x per_round), not the wall clock.
# Best-of-N rises with N, so a wall-clock-matched comparison would quietly be a comparison of
# N, and a width ladder is exactly where that would bite: wide rounds finish sooner.
#
# WHAT WIDTH MEANS MECHANICALLY. The proposals inside one round share a single context and
# cannot see each other, so a 1x8 cell structurally CANNOT refine -- it gets no feedback step
# at all -- while 8x1 is seven feedback steps deep. --elites is inert in round 0 for the same
# reason, which is a property of width, not a confound to remove.
#
# EVERY SETTING BELOW WAS SILENTLY WRONG AT SOME POINT THIS WEEK, so this cell asserts them
# from the run's OWN config.json at the end, and ar195_verify.py reads them from every cell
# while the wave is live. A launcher that prints what it meant to pass is precisely what hid
# the sonnet default for 139 cells, the unset RC mode, and the AR_PER clobber.
#SBATCH --job-name=ar195
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --gres=gpu:1
# UNTYPED gres. On slow_nice a TYPED request (gpu:h100:1) charges the per-type counter while
# MaxJobsPU=40 is what actually binds, so the typed form reaches ~20 cards and the untyped
# form reaches 40. GPU TYPE is opt-in through AR_CONSTRAINT, used only by the 600k anchors;
# the 300k wave deliberately takes whatever is free, which today is V100.
#SBATCH --exclude=bamgpu23
# bamgpu23 advertises four healthy H100s and fails every CUDA init -- probed directly, a bare
# matmul still fails. It is the only idle H100 node, so an unexcluded job lands there first.
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ar195_%A_%a.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/ar195" /tmp/$USER/mpl /tmp/$USER/tmp

# The proposer writes the architectures, so its capability bounds the whole search. This
# defaulted to sonnet for 139 cells and nothing in the run metadata recorded it.
export LLM_MODEL="${LLM_MODEL:-claude-opus-4-5}"
export PATH="/grid/wsbs/home_norepl/christen/.local/bin:$PATH"
if [ "${AR_ACCOUNT:-lab}" = "cshl" ]; then
  export CLAUDE_BIN=/grid/koo/home/christen/bin_claude_cshl
  export CLAUDE_CONFIG_DIR=/grid/koo/home/christen/.claude_cshl
  export PATH="/grid/koo/home/christen:$PATH"
else
  export CLAUDE_BIN=/grid/wsbs/home_norepl/christen/.local/bin/claude
fi
command -v claude >/dev/null || { echo "ar195: claude CLI not on PATH"; exit 1; }

# THE REVERSE-COMPLEMENT PROTOCOL. train_one's unset default is `consistency`, measured at
# -0.032 genomic r against `aug` with the same LegNet and recipe at 30k. Leaving it unset is a
# choice and not a neutral one, so it is set here and stamped into args.harness.
export AL_RC_MODE="${AR_RC:-aug}"
# A one-cycle schedule only anneals at its END, so without this the default patience of 8
# breaks out mid-schedule and the model is scored at a learning rate it was never meant to be
# evaluated at.
export AL_ONECYCLE_FULL=1

# THE INPUT STANDARD, READ FROM harness_standard.py RATHER THAN RETYPED. ar129 passes a
# literal `--flank_ctx 20 --shift_max 10` under a comment claiming it comes from the standard;
# if the sw38_ context sweep ever moves the constant, that cell keeps the old value and says
# it is using the new one. This reads the module, so editing harness_standard.py is enough.
read -r STD_F STD_S < <(.venv/bin/python -c \
  'from albench.arch_search.harness_standard import FLANK_CTX, SHIFT_MAX; print(FLANK_CTX, SHIFT_MAX)')
[ -n "${STD_F:-}" ] && [ -n "${STD_S:-}" ] || { echo "ar195: could not read harness_standard"; exit 1; }

D="${AR_D:-300000}"
i=$SLURM_ARRAY_TASK_ID
CTX_FULL="$KOO/bin/ar195_ctx_${D}.txt"
CTX_SIZE="$KOO/bin/ar195_ctx_${D}_sizeonly.txt"
# THE SIZE LADDER (cells 80+) reads a per-size note generated from time_budget's constants
# rather than a hand-written one, and draws EVERY rung from the one 639,279-row chr-train
# corpus. That matters: the 600k anchors that supplied six of the ten most complementary
# pairs among competent models are the only cells in this study trained on that corpus AND
# the only ones at that size, so "size decorrelates residuals" is, as it stands, confounded
# with "a different corpus decorrelates residuals". Holding the corpus fixed and moving only
# D separates them. The corpus is nested -- 0 of the 300,000 rows at D=300k are absent from
# the 600k prefix -- so a rung really is a prefix of the next and nothing but quantity varies.
CTX_SZ_FULL="$KOO/bin/ar195_ctx_sz${D}.txt"
CTX_SZ_SIZE="$KOO/bin/ar195_ctx_sz${D}_sizeonly.txt"
SZ_POOL="$KOO/pools_multicell/ar190_600k/chr_train_all_alleles.multicell.npz"
# THE CORPUS LADDER (cells 100+). MEASURED, over 126 models above a 0.95 val_r floor and
# against a replicate baseline (two different cells, same configuration): swapping the CORPUS
# at equal D moves residual correlation by -0.253, swapping D moves it by -0.053, and
# swapping the LOOP SHAPE moves it by -0.0005. Loop shape -- the axis this whole study was
# built on -- is worth nothing once it is compared against the right baseline. Corpus is
# worth five times size. These cells make it an axis instead of an accident.
case "${AR_CORPUS:-}" in
  genomic)     CORPUS_POOL="$KOO/pools_multicell/genomic_d300000.multicell.npz";          CORPUS_TXT="drawn from the human genome by the genomic reservoir sampler" ;;
  evoaug)      CORPUS_POOL="$KOO/pools_multicell/evoaug_paper2023_d300000.multicell.npz"; CORPUS_TXT="generated by the EvoAug augmentation sampler over genomic sequence" ;;
  mutagenesis) CORPUS_POOL="$KOO/pools_multicell/mutagenesis_d300000.multicell.npz";      CORPUS_TXT="produced by saturating mutagenesis of genomic sequence" ;;
  random)      CORPUS_POOL="$KOO/pools_multicell/random_d300000.multicell.npz";           CORPUS_TXT="drawn as random synthetic sequence, not from the genome" ;;
  motif_ct)    CORPUS_POOL="$KOO/pools_multicell/motif_ct_enriched_d1000000.multicell.npz"; CORPUS_TXT="synthesised with cell-type-enriched transcription-factor motifs planted in them" ;;
  motif_core)  CORPUS_POOL="$KOO/pools_multicell/motif_shared_core_d1000000.multicell.npz"; CORPUS_TXT="synthesised with core transcription-factor motifs shared across cell types planted in them" ;;
  chrtrain)    CORPUS_POOL="$SZ_POOL";                                                    CORPUS_TXT="from the chromosome-train split (reference and alternate alleles)" ;;
  *)           CORPUS_POOL=""; CORPUS_TXT="" ;;
esac
CTX_CP="$KOO/bin/ar195_ctx_cp_${AR_CORPUS:-none}_${D}.txt"

# THE CELL TABLE. Model count = ROUNDS x PER, fixed at 8 for the 300k wave.
#   0-3   the WIDTH ladder, everything else at the archive default. The primary axis.
#   4-5   plain REPLICATES of the ends of that ladder: the re-run baseline any between-cell
#         difference has to beat. Without these the wave cannot be interpreted.
#   6-7   refinement pressure at fixed width.
#   8-9   prompt framing at fixed width.
#   10-11 the CAMEO prior, on and off, at both ends of the width ladder.
#   20-21 the 600k anchors (6 models), H100-only via AR_CONSTRAINT.
EXTRA=()
POOL_OVERRIDE=""
case "$i" in
  0)  TAG=w1x8;            ROUNDS=1; PER=8; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  1)  TAG=w2x4;            ROUNDS=2; PER=4; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  2)  TAG=w4x2;            ROUNDS=4; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  3)  TAG=w8x1;            ROUNDS=8; PER=1; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  4)  TAG=w1x8_rep2;       ROUNDS=1; PER=8; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  5)  TAG=w8x1_rep2;       ROUNDS=8; PER=1; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  6)  TAG=w4x2_el0;        ROUNDS=4; PER=2; ELITES=0; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  7)  TAG=w4x2_el4;        ROUNDS=4; PER=2; ELITES=4; LOCAL=0.40:0.80; STYLE=explore_reflect; GUID=known_good; CTXF="$CTX_FULL" ;;
  8)  TAG=w4x2_explore;    ROUNDS=4; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=explore;         GUID=open;       CTXF="$CTX_FULL" ;;
  9)  TAG=w4x2_ensaware;   ROUNDS=4; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=known_good; CTXF="$CTX_FULL"
      EXTRA+=(--ensemble_aware --phase_split 2) ;;
  10) TAG=w4x2_noprior;    ROUNDS=4; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=minimal;    CTXF="$CTX_SIZE" ;;
  11) TAG=w1x8_noprior;    ROUNDS=1; PER=8; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=minimal;    CTXF="$CTX_SIZE" ;;
  20) TAG=a_w2x3;          ROUNDS=2; PER=3; ELITES=0; LOCAL=0.25:0.60; STYLE=explore;         GUID=open;       CTXF="$CTX_FULL" ;;
  21) TAG=a_w3x2;          ROUNDS=3; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  # ---------------------------------------------------------------------------------------
  # SECOND WAVE (indices 30+). Rows 0-21 above are UNTOUCHED: cells from the first wave are
  # still running and some will requeue into this same file, so changing a row would hand a
  # resumed cell a different configuration than the one that wrote its config.json.
  #
  # 30-35: REPLICATES. The first wave had one replicate at each end of the width ladder; this
  # takes the ends to four and gives the middle rungs a second. This is the denominator for
  # the whole experiment -- the previous study found residual r 0.7132 within a cell against
  # 0.7064 between cells, so a between-cell difference is uninterpretable without a
  # well-estimated within-cell spread, and two cells give a range rather than a spread.
  30) TAG=w1x8_rep3;       ROUNDS=1; PER=8; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  31) TAG=w1x8_rep4;       ROUNDS=1; PER=8; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  32) TAG=w8x1_rep3;       ROUNDS=8; PER=1; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  33) TAG=w8x1_rep4;       ROUNDS=8; PER=1; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  34) TAG=w2x4_rep2;       ROUNDS=2; PER=4; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  35) TAG=w4x2_rep2;       ROUNDS=4; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  # 40-46: the WIDE family, a SECOND fixed model count of 12. Width is the only axis that has
  # ever produced measurably different architectures here, and the cell that did it was
  # shape_r2x12 -- twelve proposals in a round, which a budget of 8 cannot reach. Model count
  # is held fixed WITHIN this family at 12; it is NOT comparable with the 8-model family
  # above, and the `f12` in every tag is there so no one accidentally pools them.
  # These are also the cheapest cells in PROPOSER calls (one round = one call), which is the
  # binding constraint for an unattended wave.
  40) TAG=f12_w1x12;       ROUNDS=1; PER=12; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;        GUID=none;       CTXF="$CTX_FULL" ;;
  41) TAG=f12_w2x6;        ROUNDS=2; PER=6;  ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;        GUID=none;       CTXF="$CTX_FULL" ;;
  45) TAG=f12_w1x12_rep2;  ROUNDS=1; PER=12; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;        GUID=none;       CTXF="$CTX_FULL" ;;
  46) TAG=f12_w2x6_rep2;   ROUNDS=2; PER=6;  ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;        GUID=none;       CTXF="$CTX_FULL" ;;
  # 50-53: the non-width axes get the replicate they lacked, and two of them are crossed with
  # MAX width. 53 is the sharpest control in the wave: at 1x8 there is no history in round 0,
  # so --elites is structurally inert and w1x8_el0 must match w1x8 in expectation. If it does
  # not, the gap is re-run noise and every elites comparison in this study is measuring that.
  50) TAG=w4x2_ensaware_rep2; ROUNDS=4; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;      GUID=known_good; CTXF="$CTX_FULL"
      EXTRA+=(--ensemble_aware --phase_split 2) ;;
  51) TAG=w4x2_noprior_rep2;  ROUNDS=4; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;      GUID=minimal;    CTXF="$CTX_SIZE" ;;
  52) TAG=w1x8_explore;    ROUNDS=1; PER=8; ELITES=2; LOCAL=0.25:0.60; STYLE=explore;         GUID=open;       CTXF="$CTX_FULL" ;;
  53) TAG=w1x8_el0;        ROUNDS=1; PER=8; ELITES=0; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  # ---------------------------------------------------------------------------------------
  # THIRD WAVE (indices 60+). Rows above are again untouched, for the same reason: cells from
  # waves one and two are still running and requeue into this file.
  #
  # 60-67 COMPLETE THE 12-MODEL WIDTH LADDER. The 8-model family's widest reachable round is
  # 8; the cell that actually produced complementary architectures in the previous study was
  # shape_r2x12. Wave two opened this family at its wide end (1x12, 2x6) and these fill the
  # rungs between that and the deep end, so the ladder spans 1x12 ... 12x1 at a model count
  # held fixed at 12 THROUGHOUT. Still not comparable with the 8-model family: the `f12`
  # prefix is the guard against pooling them.
  60) TAG=f12_w3x4;        ROUNDS=3;  PER=4;  ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;       GUID=none;       CTXF="$CTX_FULL" ;;
  61) TAG=f12_w4x3;        ROUNDS=4;  PER=3;  ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;       GUID=none;       CTXF="$CTX_FULL" ;;
  62) TAG=f12_w6x2;        ROUNDS=6;  PER=2;  ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;       GUID=none;       CTXF="$CTX_FULL" ;;
  63) TAG=f12_w12x1;       ROUNDS=12; PER=1;  ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;       GUID=none;       CTXF="$CTX_FULL" ;;
  64) TAG=f12_w1x12_rep3;  ROUNDS=1;  PER=12; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;       GUID=none;       CTXF="$CTX_FULL" ;;
  65) TAG=f12_w2x6_rep3;   ROUNDS=2;  PER=6;  ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;       GUID=none;       CTXF="$CTX_FULL" ;;
  66) TAG=f12_w3x4_rep2;   ROUNDS=3;  PER=4;  ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;       GUID=none;       CTXF="$CTX_FULL" ;;
  # 68-69: a fifth replicate at each end of the 8-model ladder. The within-cell spread is the
  # denominator for every between-cell claim this wave will make, and it is the one quantity
  # that only more replicates can buy.
  68) TAG=w1x8_rep5;       ROUNDS=1;  PER=8;  ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;       GUID=none;       CTXF="$CTX_FULL" ;;
  69) TAG=w8x1_rep5;       ROUNDS=8;  PER=1;  ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;       GUID=none;       CTXF="$CTX_FULL" ;;
  # 70-73: the prior and framing axes crossed with width, which wave two only sampled at the
  # 1x8 and 4x2 rungs. If the prior matters more at one width than another, that interaction
  # is the only thing in this study that would beat width on its own.
  70) TAG=f12_w1x12_noprior; ROUNDS=1; PER=12; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;      GUID=minimal;    CTXF="$CTX_SIZE" ;;
  71) TAG=f12_w1x12_explore; ROUNDS=1; PER=12; ELITES=2; LOCAL=0.25:0.60; STYLE=explore;      GUID=open;       CTXF="$CTX_FULL" ;;
  72) TAG=w2x4_explore;    ROUNDS=2;  PER=4;  ELITES=2; LOCAL=0.25:0.60; STYLE=explore;       GUID=open;       CTXF="$CTX_FULL" ;;
  73) TAG=w2x4_noprior;    ROUNDS=2;  PER=4;  ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;       GUID=minimal;    CTXF="$CTX_SIZE" ;;
  # ---------------------------------------------------------------------------------------
  # FOURTH WAVE: THE SIZE LADDER (80-84). These five indices are SHAPES, not cells -- D comes
  # from AR_D, so each index becomes one cell per rung and five indices give twenty cells
  # across D = 150k / 300k / 450k / 600k. 900k was asked for and is not possible: the corpus
  # holds 639,279 rows, so 600k is the top rung that exists.
  #
  # WHY THIS AND NOT MORE WIDTH RUNGS. With a 0.95 quality floor the two 600k anchors supply
  # six of the ten most complementary pairs while being 2 of 41 cells, and between-cell
  # residual decorrelation from loop shape is only -0.033. Size looks like the bigger lever.
  # The shapes here are deliberately the three the width ladder already characterised
  # (1x8, 2x4, 4x2) so that shape is a controlled covariate rather than a second free axis,
  # and the model count stays 8 throughout.
  80) TAG=sz_w2x4;      ROUNDS=2; PER=4; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect; GUID=none; CTXF="$CTX_SZ_FULL"; POOL_OVERRIDE="$SZ_POOL" ;;
  81) TAG=sz_w2x4_rep2; ROUNDS=2; PER=4; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect; GUID=none; CTXF="$CTX_SZ_FULL"; POOL_OVERRIDE="$SZ_POOL" ;;
  82) TAG=sz_w1x8;      ROUNDS=1; PER=8; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect; GUID=none; CTXF="$CTX_SZ_FULL"; POOL_OVERRIDE="$SZ_POOL" ;;
  83) TAG=sz_w1x8_rep2; ROUNDS=1; PER=8; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect; GUID=none; CTXF="$CTX_SZ_FULL"; POOL_OVERRIDE="$SZ_POOL" ;;
  84) TAG=sz_w4x2;      ROUNDS=4; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect; GUID=none; CTXF="$CTX_SZ_FULL"; POOL_OVERRIDE="$SZ_POOL" ;;
  # 85-89: more shapes and more replicates per rung. The ladder's first pass gave each rung
  # three shapes and one replicate; the size axis has to be read against a replicate floor
  # exactly as the loop-shape axis was, so every rung needs several same-configuration cells.
  # 88 adds the DEEP end (8x1) at each rung, which the first pass left out -- without it the
  # ladder characterises size only at wide and middle shapes.
  85) TAG=sz_w2x4_rep3; ROUNDS=2; PER=4; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect; GUID=none; CTXF="$CTX_SZ_FULL"; POOL_OVERRIDE="$SZ_POOL" ;;
  86) TAG=sz_w1x8_rep3; ROUNDS=1; PER=8; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect; GUID=none; CTXF="$CTX_SZ_FULL"; POOL_OVERRIDE="$SZ_POOL" ;;
  87) TAG=sz_w4x2_rep2; ROUNDS=4; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect; GUID=none; CTXF="$CTX_SZ_FULL"; POOL_OVERRIDE="$SZ_POOL" ;;
  88) TAG=sz_w8x1;      ROUNDS=8; PER=1; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect; GUID=none; CTXF="$CTX_SZ_FULL"; POOL_OVERRIDE="$SZ_POOL" ;;
  89) TAG=sz_w1x8_rep4; ROUNDS=1; PER=8; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect; GUID=none; CTXF="$CTX_SZ_FULL"; POOL_OVERRIDE="$SZ_POOL" ;;
  # 100-103: the CORPUS ladder. D and shape are held fixed and AR_CORPUS selects the pool, so
  # these are the cleanest cells in the study: one axis moves and it is the one that measures
  # largest. 103 is the deep shape, kept only so corpus can be read at more than one width.
  100) TAG=cp_${AR_CORPUS:-none}_w2x4;      ROUNDS=2; PER=4; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect; GUID=none; CTXF="$CTX_CP"; POOL_OVERRIDE="$CORPUS_POOL" ;;
  101) TAG=cp_${AR_CORPUS:-none}_w1x8;      ROUNDS=1; PER=8; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect; GUID=none; CTXF="$CTX_CP"; POOL_OVERRIDE="$CORPUS_POOL" ;;
  102) TAG=cp_${AR_CORPUS:-none}_w2x4_rep2; ROUNDS=2; PER=4; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect; GUID=none; CTXF="$CTX_CP"; POOL_OVERRIDE="$CORPUS_POOL" ;;
  103) TAG=cp_${AR_CORPUS:-none}_w1x8_rep2; ROUNDS=1; PER=8; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect; GUID=none; CTXF="$CTX_CP"; POOL_OVERRIDE="$CORPUS_POOL" ;;
  *)  echo "ar195: no cell $i"; exit 1 ;;
esac
# Env overrides applied AFTER the table so the table cannot silently clobber them -- the ar129
# failure, where a `case` on the array index reset AR_PER/AR_ROUNDS to 6x4 through its `*)`
# fallback and a sweep over loop shape ran identical cells. Each override lands in the tag, so
# an overridden cell cannot share a directory with the cell it came from.
[ -n "${AR_ROUNDS:-}" ]   && { ROUNDS="$AR_ROUNDS"; TAG="${TAG}_r${ROUNDS}"; }
[ -n "${AR_PER:-}" ]      && { PER="$AR_PER";       TAG="${TAG}_p${PER}"; }
[ -n "${AR_ELITES:-}" ]   && { ELITES="$AR_ELITES"; TAG="${TAG}_el${ELITES}"; }
[ -n "${AR_GUIDANCE:-}" ] && { GUID="$AR_GUIDANCE"; TAG="${TAG}_g${GUID}"; }

# TWO OUTPUTS IS THE POINT OF THIS LAUNCHER, so n_out defaults to 2 and a one-column pool is
# refused here rather than 3 minutes into the cell. The loop checks the TRAIN and the VAL
# column counts separately: the multi-condition path died for a week because
# load_chr_train_pool stacked two label columns for training and returned a ONE-column
# validation set, and the resulting error named the val-set size (29,449), which is how it was
# misread as a bad proposal for a week.
NOUT="${AR_NOUT:-2}"
case "$D" in
  300000) DEF_POOL="$KOO/pools_multicell/genomic_d300000.multicell.npz" ;;
  600000) DEF_POOL="$KOO/pools_multicell/ar190_600k/chr_train_all_alleles.multicell.npz" ;;
  *)      DEF_POOL="" ;;
esac
POOL="${AR_POOL:-${POOL_OVERRIDE:-$DEF_POOL}}"
[ -f "$POOL" ] || { echo "ar195: no multi-condition pool for D=$D at '${POOL}'"; exit 1; }
[ -f "$CTXF" ] || { echo "ar195: no context file $CTXF"; exit 1; }
TAG="${TAG}_n${NOUT}_d${D}"
[ -n "${AR_SUFFIX:-}" ] && TAG="${TAG}_${AR_SUFFIX}"
OUT="$KOO/outputs/ar195/$TAG"
mkdir -p "$OUT"

# Prove the proposer answers before spending the allocation on loading 300k sequences and 18
# evaluation sets. Running many cells at once can exhaust one account's session limit, which
# surfaces as "the CLI did not answer" and looks like a code fault in sacct but is a quota.
AUTH=/tmp/$USER/tmp/ar195_auth_$i.txt
echo "Reply with the word OK." | timeout 180 "$CLAUDE_BIN" -p --model "$LLM_MODEL" >"$AUTH" 2>&1 \
  || { echo "ar195: the CLI did not answer -- $(tail -2 "$AUTH" 2>/dev/null)"; exit 1; }
echo "ar195: proposer reachable ($(tr -d '\n' <"$AUTH" | cut -c1-40))"

# NO --model_max_min. Passing it is taken AS GIVEN and bypasses per_model_cap_min entirely, so
# ar190's flat 420 would be applied unchanged to a V100 -- where D=600k needs 727 min and D=300k
# needs 583. That is the same shape as the flat 20-minute cap that truncated 6 of 8
# architectures to 5-112 epochs of 300. Omitting it asks for the MEASURED budget, which scales
# with D (exponent 0.87) and with GPU class (V100 = 5x H100), and the 300k wave runs on V100.
ARGS=(--rounds "$ROUNDS" --per_round "$PER" --D "$D" --resume
      --style "$STYLE" --guidance "$GUID"
      --budget_hours "${AR_BUDGET_HOURS:-720}"
      --max_params "${AR_MAX_PARAMS:-40000000}"
      --reservoir_cache "$POOL" --n_out "$NOUT"
      --flank_ctx "$STD_F" --shift_max "$STD_S"
      --context_file "$CTXF"
      --out_dir "$OUT")
[ "$ELITES" != "0" ] && ARGS+=(--elites "$ELITES" --local_share "$LOCAL")

echo "ar195 $TAG: model=$LLM_MODEL rounds=${ROUNDS}x${PER} (=$((ROUNDS * PER)) models) elites=$ELITES"
echo "ar195   local=$LOCAL style=$STYLE guidance=$GUID n_out=$NOUT D=$D rc=$AL_RC_MODE ctx=$STD_F shift=$STD_S"
echo "ar195   pool=$POOL"
echo "ar195   context=$CTXF"

requeue_self() {
  if [ "${AR_NO_REQUEUE:-0}" = "1" ]; then echo "ar195: requeue suppressed"; return; fi
  echo "ar195: wall or preemption reached; resubmitting to continue from $OUT"
  /cm/shared/apps/slurm/current/bin/sbatch \
    --qos="${AR_QOS:-$SLURM_JOB_QOS}" --partition=gpuq --account=cshlsbs \
    --gres=gpu:1 ${AR_CONSTRAINT:+--constraint=$AR_CONSTRAINT} --exclude=bamgpu23 \
    --time="${AR_TIME:-2-00:00:00}" --array="${SLURM_ARRAY_TASK_ID}" \
    --export=ALL,AR_D="$D" "$KOO/bin/ar195_multicond.sbatch" || echo "ar195: resubmit failed"
}
trap requeue_self USR1

.venv/bin/python -m albench.arch_search.arch_autoresearch "${ARGS[@]}" "${EXTRA[@]}" &
LOOP_PID=$!
wait $LOOP_PID
RC=$?
if [ $RC -ne 0 ]; then requeue_self; fi

# Assert the knobs bit, from the cell's OWN artefacts. Same script the live wave is checked
# with, so a cell that finishes and a cell that is still running are held to one standard.
.venv/bin/python "$KOO/bin/ar195_verify.py" "$OUT" \
  --rounds "$ROUNDS" --per_round "$PER" --elites "$ELITES" --n_out "$NOUT" \
  --flank_ctx "$STD_F" --shift_max "$STD_S"
echo "ar195 $TAG done"
