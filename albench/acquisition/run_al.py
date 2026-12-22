"""One round of acquisition: score the candidates with a trained bank, select, write a pool.

This is deliberately selection ONLY. The models are trained by the study's canonical
trainer, which already applies the tuned per-size recipe, the 240-bp input standard,
reverse-complement averaging and the 18 evaluation sets; a second training path here would
be a second place for those to drift, and the study has been burnt by exactly that before.
So an acquisition arm is a loop at the shell level: train, select, train, select, and the
models that get reported are the same objects Arm A produces.

The written pool is in nested-pool format -- ``sequences`` plus ``oracle_labels`` plus the
provenance stamps -- so the trainer consumes it with ``--pool`` and needs no special case,
and so the file says for ever which method and round produced it.

Two things that are not optional:

*The seed prefix is shared.* Every method starts from the SAME labelled set, so the only
difference between arms is the selection rule. Pools are prefix-nested, so the seed set is
the first ``--seed-size`` rows and the candidates are everything after it.

*Labels are revealed, not invented.* The candidate pool is already oracle-labelled; the
selection rule may not look at ``oracle_labels``, and this module never passes them to the
acquisition function. Only the selected rows' labels are copied into the output.

    python -m albench.acquisition.run_al --pool <big.npz> --bank <dir> --method epistemic \
        --seed-size 30000 --current <prev.npz> --select 10000 --out <next.npz>
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

#: Rules the study has run end to end. Their absence is a broken install, not a choice.
REQUIRED_METHODS = (
    "random",
    "epistemic",
    "badge",
    "badge_epistemic_only",
    "badge_kmeanspp_only",
    "batchbald",
    "activity_normalized",
    "diversity_kmeans",
    "unc_then_diverse",
    "expected_activity",
    "coverage_random",
    "coverage_epistemic",
)


def _methods() -> tuple[str, ...]:
    """Every acquisition rule, taken from the registry -- there is no second list.

    There used to be two tables. ``ACQ_REGISTRY`` and this module's ``METHODS`` shared
    only six names: six registered methods were unreachable from the AL loop, and six
    methods the study actually runs (``epistemic``, ``activity_normalized``,
    ``coverage_random``, ``coverage_epistemic``, ``expected_activity``,
    ``unc_then_diverse``) were absent from the registry, so they could not be swept and
    ``albench list`` did not show them. One class even had two spellings, one per table.

    That is not a bug with one instance. It produced a real one downstream: a readout
    regex built from a hand-kept copy of this list filed ``coverage_random`` as rule
    ``random`` -- inside the control it is supposed to be compared against -- and
    dropped four live methods with no counter. Deriving the list closes the class.
    """
    from albench.core.registry import acq_names

    names = acq_names()
    # The registry's own bootstrap logs and SWALLOWS an import failure so one broken
    # strategy cannot hide the rest -- which would leave this list silently short, i.e.
    # the same class of silent failure in a new place. Name the rules the study runs and
    # refuse to start without them, rather than offering a quietly truncated --method.
    missing = [m for m in REQUIRED_METHODS if m not in names]
    if missing:
        raise SystemExit(
            f"the acquisition registry is incomplete: {missing} did not register. "
            "albench.core.registry._bootstrap logs the import error as a warning and "
            "continues; re-run with logging at WARNING to see which import failed."
        )
    return names


METHODS = _methods()


def build_acq(method: str, seed: int, oversample: float = 4.0, **params):
    """Construct the rule from its registry Spec, with its declared parameters.

    ``oversample`` stays an explicit argument because it is an existing command line;
    it is forwarded as the declared parameter of the one rule that has it.
    """
    from albench.core.registry import get_acq

    spec = get_acq(method)
    if "oversample" in spec.params and "oversample" not in params:
        params["oversample"] = oversample
    return spec.build(seed=seed, **params)


def _acq_params_used(method: str, seed: int, oversample: float, overrides: dict) -> dict:
    """The rule's declared parameters as actually resolved, defaults included."""
    from albench.core.registry import get_acq

    spec = get_acq(method)
    used = {k: p.default for k, p in spec.params.items()}
    if "oversample" in used and "oversample" not in overrides:
        used["oversample"] = oversample
    for k, v in overrides.items():
        if k not in spec.params:
            raise SystemExit(f"{method}: unknown --acq-param {k!r}. Tunable: {sorted(spec.params)}")
        used[k] = spec.params[k].coerce(v)
    return {"canonical_name": spec.name, "seed": int(seed), **used}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="the large candidate pool (nested, labelled)")
    ap.add_argument("--current", default="", help="pool already acquired; default = the prefix")
    ap.add_argument("--seed-size", type=int, default=30_000)
    ap.add_argument("--bank", required=True, help="directory of .pt checkpoints to score with")
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--select", type=int, required=True)
    ap.add_argument("--cap", type=int, default=200_000, help="candidates scored per round")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--bank-head",
        default="",
        help="for a multi-output (two-cell) bank: which scalar the rule scores -- "
        "k562, hepg2, mean, sum or diff. `diff` asks where the two cells disagree, "
        "which is a different question from where either is uncertain",
    )
    ap.add_argument(
        "--embed-layer",
        default="",
        help="layer the diversity/k-means rules measure distance in (e.g. main.1). The "
        "default penultimate layer is ~1-D along predicted activity, so a distance rule "
        "there re-ranks by activity; see scratchpad/nov25/layer_probe.py",
    )
    ap.add_argument(
        "--oversample",
        type=float,
        default=4.0,
        help="unc_then_diverse: shortlist size as a multiple of the batch (1 = pure uncertainty)",
    )
    ap.add_argument(
        "--acq-param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a declared parameter of the chosen rule, repeatable "
        "(e.g. --acq-param n_strata=20). `albench list --kind acquisition` prints every "
        "parameter, its default and its help; an undeclared key is refused rather than "
        "ignored.",
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    acq_params = {}
    for item in a.acq_param:
        if "=" not in item:
            raise SystemExit(f"--acq-param expects KEY=VALUE, got {item!r}")
        _k, _v = item.split("=", 1)
        acq_params[_k] = _v

    z = np.load(a.pool, allow_pickle=True)
    seqs = np.array([str(s) for s in z["sequences"]], dtype=object)
    # Labels are OPTIONAL. No selection rule reads them (see the module docstring), and
    # requiring them forces the whole candidate pool through the oracle before a single
    # sequence is chosen -- about 9 hours per cell at 10M, to produce labels that are then
    # thrown away for 98.5% of the rows. An unlabelled pool selects normally and its
    # selection carries NaN labels, to be filled by labelling just the chosen rows.
    if "oracle_labels" in z.files:
        y = np.asarray(z["oracle_labels"], np.float32)
    else:
        y = np.full(len(seqs), np.nan, np.float32)
        print(f"pool has no oracle_labels; {len(seqs):,} candidates will be scored unlabelled")
    if str(z.get("oracle_id", "")) and str(z["oracle_id"]) != "oracle_v3":
        raise SystemExit(f"pool was labelled by {z['oracle_id']}, not oracle_v3")

    if a.seed_size and not np.isfinite(y[: a.seed_size]).all():
        raise SystemExit(
            f"the first {a.seed_size:,} rows are the already-labelled seed corpus and must "
            "carry real oracle_labels; only the CANDIDATE rows may be unlabelled"
        )

    if a.current and os.path.exists(a.current):
        cz = np.load(a.current, allow_pickle=True)
        have = {str(s) for s in cz["sequences"]}
    else:
        have = set(seqs[: a.seed_size].tolist())
    taken = np.array([s in have for s in seqs])
    cand_idx = np.flatnonzero(~taken)
    print(
        f"{len(seqs):,} in pool | {int(taken.sum()):,} already labelled | "
        f"{len(cand_idx):,} candidates",
        flush=True,
    )
    if len(cand_idx) < a.select:
        raise SystemExit(f"only {len(cand_idx):,} candidates left, need {a.select:,}")

    # Scoring every candidate of a 1M pool with a 3-member ensemble is the slow step and
    # buys little: a uniform subsample of the candidates is itself a valid candidate set,
    # and keeping it fixed per round keeps the arms comparable.
    rng = np.random.default_rng(a.seed)
    if len(cand_idx) > a.cap:
        cand_idx = np.sort(rng.choice(cand_idx, a.cap, replace=False))
        print(f"scoring a {a.cap:,} subsample of the candidates", flush=True)

    t0 = time.time()
    if a.method == "random":
        pick_local = rng.choice(len(cand_idx), a.select, replace=False)
        extra: dict = {}
    else:
        from albench.acquisition.legnet_bank import LegNetBank

        bank = LegNetBank(a.bank)
        if a.embed_layer:
            bank.embed_layer = a.embed_layer
        if a.bank_head:
            bank.head = a.bank_head
        print(
            f"bank: {len(bank)} members from {a.bank}"
            + (f" | embedding at {a.embed_layer}" if a.embed_layer else ""),
            flush=True,
        )
        if not bank.separates_uncertainty:
            raise SystemExit(
                "the bank has one member, so epistemic uncertainty is identically zero "
                "and every candidate would score the same; train more seeds first"
            )
        acq = build_acq(a.method, a.seed, a.oversample, **acq_params)
        cands = [str(s) for s in seqs[cand_idx]]
        pick_local = np.asarray(acq.select(bank, cands, a.select))
        extra = {"n_informative_": getattr(acq, "n_informative_", None)}
        # Coverage rules record what they actually achieved per stratum. Without it the
        # claim "this corpus covers the activity range" rests on the rule's intent rather
        # than on what the candidate pool allowed it to do.
        for k in ("realised_per_stratum_", "n_short_strata_"):
            if getattr(acq, k, None) is not None:
                extra[k] = getattr(acq, k)
    pick = cand_idx[pick_local]
    print(f"selected {len(pick):,} in {time.time() - t0:.0f}s", flush=True)

    keep = np.flatnonzero(taken)
    new_idx = np.concatenate([keep, pick])
    out_seqs, out_y = seqs[new_idx], y[new_idx]
    if len(set(out_seqs.tolist())) != len(out_seqs):
        raise SystemExit("the acquired pool contains duplicate sequences")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    # A mixed candidate pool records which reservoir each row came from; carry that column onto
    # the selection. Without it the realised mixture -- the whole point of handing a rule
    # several reservoirs at once -- has to be reconstructed afterwards by matching sequence
    # strings back to the pool, which only works while that pool still exists.
    src = {"source": np.asarray(z["source"])[new_idx]} if "source" in z.files else {}
    np.savez(
        a.out,
        sequences=out_seqs,
        oracle_labels=out_y,
        **src,
        strategy=str(z.get("strategy", "")),
        params=str(z.get("params", "")),
        seed=int(z["seed"]) if "seed" in z.files else a.seed,
        oracle_id=str(z.get("oracle_id", "oracle_v3")),
        oracle_dir=str(z.get("oracle_dir", "")),
        acq_method=a.method,
        acq_seed=a.seed,
        acq_from=os.path.basename(a.pool),
        acq_selected=int(len(pick)),
    )
    meta = {
        "method": a.method,
        "selected": int(len(pick)),
        "total": int(len(out_seqs)),
        "candidates_scored": int(len(cand_idx)),
        "bank": a.bank,
        "bank_members": None if a.method == "random" else len(bank),
        "seconds": round(time.time() - t0, 1),
        "label_mean_selected": round(float(np.mean(y[pick])), 4),
        "label_mean_pool": round(float(np.mean(y)), 4),
        "embed_layer": a.embed_layer or "penultimate",
        # A hybrid quoted without its oversample is not a reproducible rule: at 1 it
        # is plain uncertainty, at the pool ratio it is plain farthest-point.
        "oversample": float(a.oversample) if a.method == "unc_then_diverse" else None,
        # Every knob the rule was built with, resolved against the registry defaults, so
        # the file says for ever which rule this was and not merely its name. Parameters
        # get stamped into output artefacts (AGENTS.md); a rule quoted without them is
        # not reproducible.
        "acq_params": _acq_params_used(a.method, a.seed, a.oversample, acq_params),
        "bank_head": a.bank_head or "scalar",
        **extra,
    }
    with open(a.out.replace(".npz", "_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps(meta, indent=1))
    print(f"wrote {a.out} ({len(out_seqs):,} sequences)")


if __name__ == "__main__":
    main()
