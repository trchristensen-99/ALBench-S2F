"""Generate and label one pool, so training sets can be drawn from it by subsetting.

One pool per (strategy, parameters, generation seed). Every training set for that
combination -- every size on the scaling curve, every subset replicate -- is then a
NESTED subset of this pool, so a scaling comparison varies only the amount of data
rather than also varying which sequences were drawn.

Cost, measured 2026-09-15 rather than projected: the AG oracle labels at ~300
sequences/s in steady state, so a 300k pool is ~17 minutes. (An earlier 256-sequence
probe suggested 29.7 seq/s, but that was ~90% one-time JAX compilation; it amortises
away at real batch sizes.)

Usage:
    python scripts/build_pool.py --strategy zoonomia --size 300000 \
        --set rate_mode=per_position --generation-seed 0 --out-dir outputs/pools
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from albench.pools import PoolSpec, write_pool  # noqa: E402
from albench.registry import Context, get  # noqa: E402

logger = logging.getLogger("build_pool")


def _coerce(v: str):
    low = v.strip().lower()
    if low in ("none", "null"):
        return None
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strategy", required=True)
    ap.add_argument("--size", type=int, default=300_000)
    ap.add_argument("--generation-seed", type=int, default=0)
    ap.add_argument("--task", default="k562", choices=["k562", "yeast"])
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", default=[])
    ap.add_argument("--out-dir", default="outputs/pools")
    ap.add_argument("--oracle", default="ag_s2")
    # Left to default to the human oracle's id, a yeast pool claimed to have been labelled
    # by `oracle_v3`, the K562 oracle -- a wrong provenance stamp on a correct pool, which is
    # the kind of thing nobody can un-believe later. The stamp now follows --task unless it
    # is given explicitly. albench/yeast/data.py still refuses a yeast pool stamped
    # `oracle_v3` by name, so the guard and the default now say the same thing.
    ap.add_argument(
        "--oracle-id",
        default=None,
        help="label-space stamp written into the pool. Default: oracle_v3 for --task k562, "
        "yeast_dream_rnn_ye43_10fold for --task yeast. It records WHICH MODEL produced the "
        "labels, so set it rather than correcting it afterwards.",
    )
    ap.add_argument(
        "--guide-model",
        default=None,
        help=(
            "directory of a saved LegNet bank to use as the FITNESS model for "
            "model-in-the-loop strategies, instead of the oracle. Labelling still uses "
            "the oracle. Guiding with the oracle makes a model-guided arm an upper "
            "bound -- it selects at the labeller's own argmax, which no collaborator "
            "can reproduce -- so the realistic arm guides with a student trained on "
            "data we already have, e.g. outputs/wed41/bench38_ln_e500_wd2_30k_c20"
        ),
    )
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="exit successfully if this pool already exists (makes array resubmission safe)",
    )
    args = ap.parse_args()
    if args.oracle_id is None:
        args.oracle_id = "yeast_dream_rnn_ye43_10fold" if args.task == "yeast" else "oracle_v3"
        logger.info("  --oracle-id not given; stamping %s (--task %s)", args.oracle_id, args.task)

    params = {}
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        params[k.strip()] = _coerce(v)

    # The fitness model is part of what a model-guided pool IS, so it belongs in the
    # identity: an oracle-guided ise_maximize and a bank-guided one are different pools
    # and must not collide on the same content hash, or --skip-existing will hand back
    # whichever was built first under the other one's name.
    sspec = get(args.strategy)
    guide_id = None
    if "oracle" in (sspec.assets or ()):
        guide_id = (
            f"bank:{Path(args.guide_model).name}" if args.guide_model else f"oracle:{args.oracle}"
        )

    spec = PoolSpec(
        strategy=args.strategy,
        params={**params, **({"guide_model": guide_id} if guide_id else {})},
        size=args.size,
        generation_seed=args.generation_seed,
        task=args.task,
    )
    out = spec.path(args.out_dir)
    if args.skip_existing and out.exists() and out.stat().st_size > 0:
        logger.info("SKIP pool already present: %s", out)
        return 0

    logger.info("pool %s", spec.pool_id)
    logger.info(
        "  strategy=%s params=%s size=%d gen_seed=%d",
        spec.strategy,
        params,
        spec.size,
        spec.generation_seed,
    )

    # ---- generate ----------------------------------------------------------
    t0 = time.time()
    # Load the genomic pool only for strategies that derive from it, so a purely
    # generative strategy does not pay for reading it.
    pool_seqs = None
    if sspec.needs_pool:
        # `bg_cache` is the HUMAN genomic background (314,981 Gosai CREs). A derived
        # strategy under task="yeast" would perturb human 200-mers and drop an 80-bp
        # fragment of one into the yeast promoter context -- a defensible arm, but not
        # the arm anyone asked for, and indistinguishable from the intended one once
        # written. Refuse rather than substitute.
        if args.task != "k562":
            raise SystemExit(
                f"{args.strategy} derives from a candidate pool, and the only one wired "
                f"up is the human genomic background. Building it for task={args.task} "
                f"would silently perturb human sequence. A {args.task} version needs its "
                f"own background set declared in albench/paths.py first."
            )
        from albench.paths import resolve

        z = np.load(resolve("bg_cache"), allow_pickle=True)
        pool_seqs = [str(s) for s in z["sequences"]]

    # A model-in-the-loop strategy needs its fitness model BEFORE generation, not just
    # a labeller afterwards, and the adapter refuses to run without one rather than
    # falling back to random mutagenesis. Loading it here is also what makes the
    # resulting pool honest about what it is: the sequences were selected by the same
    # ensemble that then labels them, so the arm is an upper bound on what
    # model-guided design can deliver, not an estimate of it. A realistic arm guides
    # with a student trained on data we already have (--guide-model), which is the
    # comparison that tells a collaborator what to expect.
    guide = None
    if guide_id is not None:
        t_g = time.time()
        if args.guide_model:
            from albench.ensemble.bank import LegNetBank

            guide = LegNetBank(args.guide_model)
            logger.info("  %s in %.0fs", guide.describe(), time.time() - t_g)
        else:
            from experiments.exp1_1_scaling import _load_oracle

            guide = _load_oracle(args.task, oracle_type=args.oracle)
            logger.warning(
                "  fitness model is the ORACLE (%s, %.0fs): this arm is an UPPER BOUND, "
                "not an estimate -- it selects at the argmax of the same ensemble that "
                "labels it. Pass --guide-model for the realistic arm.",
                args.oracle,
                time.time() - t_g,
            )

    ctx = Context(task=args.task, pool_sequences=pool_seqs, oracle=guide)
    seqs, _meta = sspec.generate(spec.size, ctx, seed=spec.generation_seed, **params)
    gen_s = time.time() - t0
    logger.info(
        "  generated %d sequences in %.0fs (%.0f seq/s)",
        len(seqs),
        gen_s,
        len(seqs) / max(gen_s, 1e-6),
    )

    n_unique = len(set(seqs))
    if n_unique < 0.99 * len(seqs):
        # Duplicates waste oracle time and inflate apparent coverage. Warn loudly
        # rather than silently labelling the same sequence many times.
        logger.warning(
            "  WARNING: only %d/%d sequences are unique (%.1f%% duplicates). "
            "Check the strategy's capacity at this size.",
            n_unique,
            len(seqs),
            100 * (1 - n_unique / len(seqs)),
        )

    # ---- label -------------------------------------------------------------
    t0 = time.time()
    from experiments.exp1_1_scaling import _load_oracle
    from scripts.generate_labeled_pools import _label_sequences

    # Reuse the fitness model when it is the same ensemble: loading the AG oracle twice
    # costs more than the labelling itself.
    oracle = guide if guide is not None else _load_oracle(args.task, oracle_type=args.oracle)
    logger.info("  oracle loaded in %.0fs", time.time() - t0)

    t0 = time.time()
    labels = _label_sequences(oracle, seqs)
    lab_s = time.time() - t0
    logger.info("  labelled in %.0fs (%.0f seq/s)", lab_s, len(seqs) / max(lab_s, 1e-6))

    write_pool(out, seqs, labels, spec, oracle_id=args.oracle_id)
    logger.info("DONE %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
