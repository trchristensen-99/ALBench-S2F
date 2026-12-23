"""Read the rx190 +100k grid out: the table, Hsu's MCB best-set, and what acquisition cost.

The arms are named <reservoir>_<rule>_rep<R>, and the two things being compared are the
reservoir and the rule, so both groupings are reported. MCB is run per endpoint and per
grouping, because a best-set is a statement about one endpoint and pooling endpoints would
hide that the panel disagrees with itself.

TRUNCATION. A schedule cut short by the walltime has twice been read in this project as a
real effect, so every member is checked for epochs_reached == epochs_requested before its
numbers are used, and a short member is excluded and listed rather than quietly averaged in.

VARIANCE EXPLAINED. r is reported with r^2 beside it. They are monotone in each other, so
they never reorder a comparison, but a gap of 0.01 in r is a different-sized claim at r=0.5
than at r=0.9 and r^2 is where that shows.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import re
from collections import defaultdict

import numpy as np

from albench.acquisition.run_al import METHODS


def _arm_re(prefix: str, suffix: str) -> re.Pattern:
    """``<prefix><reservoir>_<rule><suffix>``, with the rule taken from the loop's own list.

    Two bugs lived in the hand-written version of this. The rule alternation was a short
    hand-kept list (`none|random|epistemic|badge\\w*|expected_activity`), so the four
    methods added on 2026-11-24/25 -- activity_normalized, batchbald, diversity_kmeans,
    unc_then_diverse -- matched nothing and were dropped with no counter, reading exactly
    like arms that had not run. And `(.+)` is greedy, so `coverage_random` was split as
    reservoir `<res>_coverage` + rule `random`: a coverage arm was filed under a reservoir
    that does not exist AND counted as the random control it is supposed to be compared
    against. Building the alternation from ``run_al.METHODS`` longest-first fixes both,
    and keeps the two in step when a method is next added.
    """
    rules = "|".join(re.escape(x) for x in sorted(METHODS, key=len, reverse=True))
    return re.compile(rf"{prefix}(.+?)_(none|{rules}){suffix}")


ARM_RE = _arm_re(r"rx190_", r"_rep(\d+)$")
# The selected batch size is read off the file name, not assumed. The composition block used
# a hard-coded 100,000 tail while the name carried the real count, so an arm selected at any
# other size would have had seed-pool rows counted into its "realised composition".
SEL_RE = _arm_re(r"sel_rx190_", r"_rep(\d+)_n(\d+)\.npz$")

# The endpoints that discriminate, in the order they should be read. `ood` is 22,962
# cell-type-specific DESIGNED sequences (r between K562 and HepG2 is 0.09 against 0.84 on
# genomic), so it is labelled for what it is rather than as a generic out-of-distribution set.
PANEL = ["random_32k", "genomic", "ins_low", "ood", "D:inversion"]
MEASURED = ["test_r_K562", "test_r_HepG2", "test_r_SKNSH", "test_r_mean"]
PRETTY = {"ood": "ood (cell-type-specific designs)"}
# True names, used everywhere a rule is printed. The on-disk tags keep the registry name so
# provenance still resolves, but a table must not call the rule "epistemic": what it ranks by
# is ensemble disagreement, i.e. uncertainty. The other two are renamed for the same reason --
# BADGE's epistemic/aleatoric fusion divides by a constant on this bank, so it IS epistemic
# weighting, and the rule registered as diversity_kmeans is greedy farthest-point (LCMD),
# which is not k-means.
RULE_DISPLAY = {
    "epistemic": "uncertainty",
    "badge": "badge (epistemic weighting)",
    "badge_epistemic_only": "uncertainty (badge control)",
    "badge_kmeanspp_only": "k-means++ only (badge control)",
    "diversity_kmeans": "diversity (farthest-point/LCMD)",
    "expected_activity": "expected activity",
    "none": "none (base)",
}


def rule_name(r: str) -> str:
    return RULE_DISPLAY.get(r, r)


def _expected_cells() -> set[tuple[str, str, int]]:
    """The (reservoir, rule, replicate) cells the manifest asked for, or an empty set.

    Taken from the manifest module rather than re-listed here: three naming conventions
    have already cost this project a dead-looking run, and a readout that keeps its own
    copy of the grid is the fourth. An import failure is not fatal -- the readout still
    reports what it found -- but it stops claiming a denominator it cannot see.
    """
    try:
        spec = importlib.util.spec_from_file_location(
            "rx190_manifest", os.path.join(os.path.dirname(__file__), "rx190_manifest_dec22.py")
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return {(c["reservoir"], c["rule"], c["rep"]) for c in mod.cells()}
    except Exception as exc:  # noqa: BLE001
        print(f"  (manifest unreadable, so 'found' has no denominator: {exc})")
        return set()


def load_mcb():
    spec = importlib.util.spec_from_file_location(
        "mcb155",
        os.path.join(
            os.path.dirname(__file__), "..", "..", "scratchpad", "nov25", "mcb155_best_strategy.py"
        ),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.mcb


def pear(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def member_endpoints(meta_path: str) -> tuple[dict, dict]:
    """(endpoints, status) for one trained member."""
    j = json.load(open(meta_path))
    rep = j.get("report") or {}
    status = {
        "name": os.path.basename(meta_path).replace("_meta.json", ""),
        "epochs_requested": j.get("epochs_requested"),
        "epochs_reached": j.get("epochs_reached"),
        "best_epoch": j.get("best_epoch"),
        "train_min": round(j.get("train_time_sec", float("nan")) / 60, 1),
        "n_train": j.get("n_train"),
        "gpu": j.get("gpu"),
        "panel_error": rep.get("panel_error"),
    }
    # A member whose loop did not reach the epoch count it asked for was cut off; its
    # one-cycle schedule never annealed, so its numbers are not on the same scale as the rest.
    status["truncated"] = bool(
        status["epochs_requested"] and status["epochs_reached"] != status["epochs_requested"]
    )
    ep = {k: rep[k] for k in MEASURED if k in rep}
    if "test_r_delta_K562_minus_HepG2" in rep:
        ep["test_r_delta"] = rep["test_r_delta_K562_minus_HepG2"]
    for k, v in (rep.get("panel_r_K562") or {}).items():
        ep[k] = v

    npz = meta_path.replace("_meta.json", ".npz")
    if os.path.exists(npz):
        z = np.load(npz, allow_pickle=True)
        # The rearrangement EFFECT endpoints: how well the model tracks what the edit DID,
        # which a raw correlation on the edited set does not measure because the two sets
        # share almost all of their signal.
        if "test_pred_genomic" in z.files:
            pg, yg = z["test_pred_genomic"][:, 0], z["oracle_genomic"]
            for s in ("inversion", "translocation", "ins_low", "sub_low", "del_low"):
                if f"test_pred_{s}" in z.files and len(z[f"test_pred_{s}"]) == len(pg):
                    ep[f"D:{s}"] = pear(z[f"test_pred_{s}"][:, 0] - pg, z[f"oracle_{s}"] - yg)
    return ep, status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/grid/koo/home/christen/nov25_extra/rx190/models")
    ap.add_argument("--sel", default="/grid/koo/home/christen/nov25_extra/rx190/sel")
    ap.add_argument("--data", default="/grid/koo/home/christen/nov25_extra/rx190/data")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--json", default="")
    ap.add_argument(
        "--exclude",
        default="",
        help="comma list of reservoirs to leave out of the MCB -- a reservoir whose batch the "
        "base already contains is a reweighting control, not a competitor, and letting it sit "
        "in the comparison widens the spread every other arm is judged against",
    )
    ap.add_argument(
        "--include_truncated",
        action="store_true",
        help="use members whose schedule was cut short; off by default and for a reason",
    )
    a = ap.parse_args()
    mcb = load_mcb()

    cells: dict[tuple[str, str, int], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    statuses, dropped = [], []
    unparsed: list[str] = []
    for meta in sorted(glob.glob(f"{a.root}/**/*_meta.json", recursive=True)):
        name = os.path.basename(meta).replace("_meta.json", "")
        m = ARM_RE.match(name)
        if not m:
            # Silently skipping an arm is indistinguishable from the arm not having run,
            # so collect them and say so at the end. EVERY unmatched member is collected,
            # not only the ones already spelt `rx190_*`: the way an arm goes missing here is
            # that its launcher line loses its `--tag`, and the trainer then falls back to
            # `mc180_<cfg>_s<seed>`, which carries no prefix at all. Filtering on the prefix
            # made exactly that case -- a real 3-hour run, under the right arm directory --
            # the one case with no trace in the run-health block.
            unparsed.append(name)
            continue
        res, rule, rep = m.group(1), m.group(2), int(m.group(3))
        ep, st = member_endpoints(meta)
        st.update(reservoir=res, rule=rule, rep=rep)
        statuses.append(st)
        if st["truncated"] and not a.include_truncated:
            dropped.append(st)
            continue
        for k, v in ep.items():
            if isinstance(v, (int, float)) and np.isfinite(v):
                cells[(res, rule, rep)][k].append(float(v))

    if not cells:
        raise SystemExit(f"no usable members under {a.root}")

    # Members inside one replicate are technical replicates and are averaged FIRST.
    arm: dict[tuple[str, str], dict[int, dict[str, float]]] = defaultdict(dict)
    for (res, rule, rep), d in cells.items():
        arm[(res, rule)][rep] = {k: float(np.mean(v)) for k, v in d.items()}
    n_members = {
        k: {r: len(next(iter(cells[(k[0], k[1], r)].values()), [])) for r in v}
        for k, v in arm.items()
    }

    endpoints = [
        e
        for e in PANEL + MEASURED + ["test_r_delta"]
        if any(e in m for v in arm.values() for m in v.values())
    ]

    # How much of each arm's acquired batch the base already had. An arm at 100% did not
    # acquire anything: it duplicated rows the student already trains on, which upweights
    # them and nothing more. Shown beside the scores because it changes what the row means.
    dup: dict[tuple[str, str], list[float]] = defaultdict(list)
    for pf in sorted(glob.glob(f"{a.data}/*.provenance.json")):
        j = json.load(open(pf))
        dup[(j["reservoir"], j["rule"])].append(j["duplicates_added_vs_base"] / max(j["n_add"], 1))

    print("=" * 104)
    print(
        "rx190  base 639,279 measured Gosai rows + 100,000 acquired   |   tuned MPRA-LegNet e300_wd05, 3 cells"
    )
    print("=" * 104)
    print(f"\n{'arm':<34}{'reps':>5}{'mem':>5}{'dup%':>7}", end="")
    for e in endpoints:
        print(f"{e[:11]:>13}", end="")
    print()
    for key in sorted(arm, key=lambda k: (k[0] != "base", k[0], k[1])):
        res, rule = key
        reps = sorted(arm[key])
        d = dup.get(key)
        dtxt = f"{np.mean(d):.0%}" if d else ("-" if res == "base" else "?")
        print(
            f"{res + ' / ' + rule_name(rule):<34}{len(reps):>5}"
            f"{sum(n_members[key].values()):>5}{dtxt:>7}",
            end="",
        )
        for e in endpoints:
            vals = [arm[key][r][e] for r in reps if e in arm[key][r]]
            print(f"{np.mean(vals):>13.4f}" if vals else f"{'-':>13}", end="")
        print()

    print(f"\n{'arm':<34}{'':>10}", end="")
    for e in endpoints:
        print(f"{e[:11]:>13}", end="")
    print("     (variance explained, r^2)")
    for key in sorted(arm, key=lambda k: (k[0] != "base", k[0], k[1])):
        print(f"{key[0] + ' / ' + rule_name(key[1]):<34}{'':>10}", end="")
        for e in endpoints:
            vals = [arm[key][r][e] for r in sorted(arm[key]) if e in arm[key][r]]
            print(f"{np.mean(vals) ** 2:>13.4f}" if vals else f"{'-':>13}", end="")
        print()

    # ---- MCB. The base arm is excluded: its replicates are seeds, not draws. ----
    excluded = {x for x in a.exclude.split(",") if x}
    if excluded:
        print(f"\n  MCB excludes reservoir(s): {sorted(excluded)}")
    results = {}
    imbalance: dict[tuple[str, str], dict] = {}
    for group in ("rule", "reservoir", "arm"):
        for e in endpoints:
            # BLOCK ON EVERYTHING THAT IS NOT THE COMPARISON. Collapsing straight to the
            # replicate index and averaging whatever happens to be there is how this read
            # out as a result: with a half-finished grid, `epistemic` rep3 averaged
            # {genomic, motif_shared_core, random, union6} while `random` rep3 averaged
            # {genomic, random}, so the "paired" difference was partly a difference in
            # RESERVOIR -- the lever this project has measured at about 4x the rule's. On
            # the live tree it moved random_32k from gap +0.0094, best set [epistemic], to
            # +0.0046, best set [epistemic, random]: the verdict, not just the number.
            # Blocking on (the other factors, rep) gives each strategy one value per block
            # and lets mcb's own intersection drop the blocks that are not complete.
            block_of = {
                "rule": lambda res, rule, rep: (res, rep),
                "reservoir": lambda res, rule, rep: (rule_name(rule), rep),
                "arm": lambda res, rule, rep: (rep,),
            }[group]
            scores: dict[str, dict[tuple, list[float]]] = defaultdict(lambda: defaultdict(list))
            for (res, rule), byrep in arm.items():
                if res == "base" or res in excluded:
                    continue
                key = {
                    "rule": rule_name(rule),
                    "reservoir": res,
                    "arm": f"{res}/{rule_name(rule)}",
                }[group]
                for rep, d in byrep.items():
                    if e in d:
                        scores[key][block_of(res, rule, rep)].append(d[e])
            flat = {k: {r: float(np.mean(v)) for r, v in d.items()} for k, d in scores.items()}
            flat = {k: v for k, v in flat.items() if len(v) >= 2}
            shared = set.intersection(*[set(v) for v in flat.values()]) if flat else set()
            if len(flat) < 2 or len(shared) < 2:
                continue
            offered = {b for v in flat.values() for b in v}
            if offered - shared:
                imbalance[(group, e)] = {
                    "used": sorted(str(b) for b in shared),
                    "dropped": sorted(str(b) for b in offered - shared),
                }
            try:
                results[(group, e)] = mcb(flat, a.alpha)
            except SystemExit:
                continue

    for group in ("rule", "reservoir", "arm"):
        hits = [(g, e) for (g, e) in results if g == group]
        if not hits:
            continue
        blocked_on = {
            "rule": "(reservoir, replicate)",
            "reservoir": "(rule, replicate)",
            "arm": "(replicate,)",
        }[group]
        print(
            f"\n{'=' * 104}\nHsu's MCB over {group.upper()}S, blocked on {blocked_on}, "
            f"one-sided Dunnett at alpha {a.alpha}"
        )
        print("=" * 104)
        for _, e in sorted(hits, key=lambda x: PANEL.index(x[1]) if x[1] in PANEL else 99):
            r = results[(group, e)]
            print(
                f"\n  {PRETTY.get(e, e)}  | {len(r['replicates'])} complete blocks | df {r['df']} | "
                f"paired se {r['se_diff']:.4f} | Dunnett {r['dunnett']:.3f}"
            )
            # An incomplete block is a cell one strategy ran and another did not. It is
            # dropped rather than averaged over, and said so here, because a silently
            # unbalanced average is a comparison of the missing factor.
            imb = imbalance.get((group, e))
            if imb:
                print(
                    f"    {len(imb['dropped'])} incomplete block(s) DROPPED (not every "
                    f"{group} ran there): {', '.join(imb['dropped'])}"
                )
            for s in sorted(r["strategies"], key=lambda x: -r["intervals"][x]["mean"]):
                it = r["intervals"][s]
                tag = "in the best set" if it["can_be_best"] else "NOT the best"
                print(
                    f"    {s:<26}{it['mean']:>9.4f}  gap {it['gap_to_best_other']:>+8.4f}  "
                    f"[{it['lo']:+.4f}, {it['hi']:+.4f}]  {tag}"
                )
            print(f"    best set: {r['best_set']}")

    # ---- what the rule actually bought ----
    # On a mixture pool a selection rule is also a composition choice: the rule reweights the
    # component reservoirs, and this project has repeatedly found composition to be a larger
    # lever than the rule label suggests. Reading the realised shares off the `source` column
    # says whether two rules differ because they rank differently or because they ended up
    # buying different reservoirs.
    comp: dict[str, dict[str, float]] = {}
    for sf in sorted(glob.glob(f"{a.sel}/sel_rx190_*.npz")):
        m = SEL_RE.match(os.path.basename(sf))
        if not m:
            continue
        z = np.load(sf, allow_pickle=True)
        if "source" not in z.files:
            continue
        n_sel = int(z["acq_selected"]) if "acq_selected" in z.files else int(m.group(4))
        src = np.asarray(z["source"], dtype=object)[-n_sel:]
        u, c = np.unique(src.astype(str), return_counts=True)
        comp[f"{m.group(1)}/{m.group(2)}/rep{m.group(3)}"] = dict(zip(u, (c / c.sum()).round(4)))
    if comp:
        names = sorted({k for v in comp.values() for k in v})
        print(
            f"\n{'=' * 104}\nRealised composition of the acquired 100,000 (share by source reservoir)\n{'=' * 104}"
        )
        print(f"{'arm':<34}", end="")
        for n in names:
            print(f"{n[:13]:>15}", end="")
        print()
        agg: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for k, v in comp.items():
            res, rule, _ = k.split("/")
            agg[(res, rule)].append(v)
        for (res, rule), vs in sorted(agg.items()):
            print(f"{res + ' / ' + rule_name(rule):<34}", end="")
            for n in names:
                print(f"{np.mean([v.get(n, 0.0) for v in vs]):>15.3f}", end="")
            print()

    # ---- acquisition cost ----
    print(
        f"\n{'=' * 104}\nAcquisition cost per 100,000 selected (one 300,000-candidate pool)\n{'=' * 104}"
    )
    print(
        f"{'rule':<28}{'dev':>6}{'runs':>6}{'median s':>12}{'min':>10}{'max':>10}{'per 1M cand, h':>17}"
    )
    by_rule: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for mf in sorted(glob.glob(f"{a.sel}/*_meta.json")):
        j = json.load(open(mf))
        if j.get("selected"):
            by_rule[j["method"]].append((float(j["seconds"]), int(j["candidates_scored"])))
    for rule, vals in sorted(by_rule.items(), key=lambda kv: np.median([v[0] for v in kv[1]])):
        s = [v[0] for v in vals]
        # kmeans++ is O(k*n), so seconds scale linearly in the candidate count; this is the
        # number the 100M+ reservoir has to be planned against.
        per_1m = np.median([v[0] / v[1] * 1e6 for v in vals]) / 3600
        dev = "CPU" if rule.startswith("badge") else "H100"
        print(
            f"{rule_name(rule):<28}{dev:>6}{len(s):>6}{np.median(s):>12.1f}{min(s):>10.1f}"
            f"{max(s):>10.1f}{per_1m:>17.2f}"
        )
    print(
        "\n  The badge rows ran on the CPU queue and the rest on an H100, so the seconds are not\n"
        "  comparable across that line. badge_epistemic_only is the control that shows it: it is\n"
        "  the same computation as `epistemic`, so their ratio is the DEVICE. BADGE measured\n"
        "  against its own two controls, which share its hardware, is the method cost."
    )

    # ---- what did not run, and what was cut short ----
    print(f"\n{'=' * 104}\nRun health\n{'=' * 104}")
    done = {(s["reservoir"], s["rule"], s["rep"]) for s in statuses}
    print(f"  members found: {len(statuses)}   usable: {len(statuses) - len(dropped)}")
    # Found is not the same as expected. The MCB blocks on (reservoir, replicate) and
    # DROPS an incomplete block, so a grid that is three members short reads as a smaller
    # but still coherent experiment -- the ood verdict moved between best set
    # ['uncertainty'] and ['random', 'uncertainty'] purely on how much of the grid had
    # landed. A count with no denominator cannot show that, so take the denominator from
    # the one table every stage derives its task list from.
    # The denominator is the MANIFEST's size, not `len(done) + len(missing)`. `done` also
    # holds cells the manifest does not list -- the three `base_none_rep*` arms are written
    # into rx190_train.tsv but are not grid cells -- so the old form reported "0 of 33
    # missing" for a 30-cell grid and would have been inflated further by any stray member
    # under --root. A denominator that counts things outside the thing it denominates is
    # how a short grid reads as a complete one.
    expected = _expected_cells()
    missing = sorted(expected - done)
    if missing:
        print(
            f"  {len(missing)} of {len(expected)} manifest cells have NO member "
            f"yet; every block containing one is dropped from the MCB above:"
        )
        for res, rule, rep in missing:
            print(f"    {res} / {rule_name(rule)} rep{rep}")
        print("  RE-RUN THIS READOUT once they land: the best set can change.")
    elif expected:
        print(f"  every one of the {len(expected)} manifest cells has a member")
    extra_cells = sorted(done - expected) if expected else []
    if extra_cells:
        print(
            f"  {len(extra_cells)} cell(s) with members that the manifest does not list "
            f"(counted nowhere in the denominator above): "
            + ", ".join(f"{r}/{rule_name(u)} rep{p}" for r, u, p in extra_cells)
        )
    if unparsed:
        # An arm whose name the parser does not recognise is NOT an arm that did not run.
        print(
            f"  {len(unparsed)} member(s) under --root whose arm name could not be parsed "
            f"and whose numbers are in NO row above:"
        )
        for n in sorted(set(unparsed)):
            why = (
                "rule not in run_al.METHODS?"
                if n.startswith("rx190_")
                else "no rx190_ prefix -- was --tag passed to the trainer?"
            )
            print(f"    {n}  ({why})")
    if dropped:
        print("  TRUNCATED, excluded from every number above:")
        for s in dropped:
            print(
                f"    {s['name']}: reached {s['epochs_reached']} of {s['epochs_requested']} epochs"
            )
    else:
        print("  no member was truncated: every run reached the epoch count it requested")
    noteworthy = [s for s in statuses if s["panel_error"]]
    for s in noteworthy:
        print(f"  PANEL MISSING on {s['name']}: {s['panel_error']}")
    tmin = [s["train_min"] for s in statuses if np.isfinite(s["train_min"])]
    if tmin:
        print(f"  training wall time: median {np.median(tmin):.0f} min, max {max(tmin):.0f} min")

    if a.json:
        json.dump(
            {
                "arms": {
                    f"{k[0]}/{k[1]}": {str(r): v for r, v in d.items()} for k, d in arm.items()
                },
                "mcb": {f"{g}|{e}": v for (g, e), v in results.items()},
                "acquisition_seconds": {k: [v[0] for v in vals] for k, vals in by_rule.items()},
                "members": statuses,
                "endpoints": endpoints,
            },
            open(a.json, "w"),
            indent=1,
            default=str,
        )
        print(f"\n  wrote {a.json}")
    print(f"  cells present: {len(done)}")
    print("DONE_RX190_READOUT")


if __name__ == "__main__":
    main()
