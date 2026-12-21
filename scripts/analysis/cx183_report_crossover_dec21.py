"""Read the crossover and head-count arms out in two separate label-scale columns (cx183).

WHY two columns and never one: oracle_v3 labels and the measured Gosai log2FC differ by a
measured +0.053 to +0.060 offset, so a table that mixes them invents a winner. Everything
trained on our oracle landscape is reported against oracle labels, everything trained on the
measurement is reported against the measurement, and the CAMEO numbers quoted beside the second
column are the deposit's own, at the row count they were actually measured on.

The head-count section reports three things, not two: the 3-head model, the 2-head model, and
the FREE read-off of the 3-head model's two relevant outputs at the epoch chosen the way the
2-head model chooses it. Without that third row a reader cannot tell a head-count effect from a
checkpoint-selection effect.

The filter section exists because the lfcSE <= 1 filter is not neutral: the 6.1% it drops are
4-6x noisier and slightly MORE active, so it mildly depletes high activity. Performance is
therefore reported on activity strata of the test set, not only in the aggregate, since an
aggregate r can be flat while the top decile moves.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from glob import glob
from pathlib import Path

import numpy as np

CELLS = ("K562", "HepG2", "SKNSH")
PAIR = ("K562", "HepG2")


def pear(a, b, m=None) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    k = np.isfinite(a) & np.isfinite(b)
    if m is not None:
        k = k & m
    if k.sum() < 3 or a[k].std() == 0 or b[k].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[k], b[k])[0, 1])


def load_metas(d: str, pattern: str) -> list[dict]:
    out = []
    for p in sorted(glob(str(Path(d) / pattern))):
        try:
            out.append(json.load(open(p)))
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] {p}: {e}")
    return out


def fmt(x, w=7, p=4) -> str:
    # The placeholder has to honour the requested width, or a 2-head row (which has no third
    # cell) shifts every column after it and the table reads as if the numbers were different.
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return f"{'n/a':>{w}}"
    return f"{x:{w}.{p}f}"


def oracle_column(d: str, three_way: str | None) -> None:
    print("\n" + "=" * 100)
    print(
        "COLUMN 1 -- OUR ORACLE LANDSCAPE (oracle_v3 K562, genomic, D=300k). Pearson r vs ORACLE labels."
    )
    print("=" * 100)
    metas = load_metas(d, "cx181_*_meta.json")
    if not metas:
        print("  no cx181 runs found")
    else:
        by = defaultdict(list)
        for m in metas:
            by[m["arch_key"] if "arch_key" in m else m["model_id"].rsplit("_s", 1)[0]].append(m)
        print(
            f"{'architecture':34s} {'params':>11s} {'seeds':>5s} {'r median':>9s} {'r best':>8s} {'epochs':>8s}  note"
        )
        for k, ms in sorted(
            by.items(), key=lambda kv: -float(np.median([x["test_oracle_pearson"] for x in kv[1]]))
        ):
            rs = [x["test_oracle_pearson"] for x in ms]
            eps = [x.get("epochs_trained") or 0 for x in ms]
            trunc = any(x.get("truncated_by_time") for x in ms)
            src = ms[0].get("architecture_from", {})
            print(
                f"{k:34s} {ms[0]['n_params']:>11,} {len(ms):>5d} {fmt(float(np.median(rs)), 9)} "
                f"{fmt(max(rs), 8)} {int(np.median(eps)):>8d}  "
                f"{src.get('cameo_id', '')}" + ("  [TRUNCATED BY TIME]" if trunc else "")
            )
    if three_way and Path(three_way).exists():
        tw = json.load(open(three_way))
        print("\n  references in this same column (from three_way_summary.json):")
        for k in ("legnet_300k", "ar129_300k"):
            if k in tw:
                v = tw[k]
                print(
                    f"    {v['name']:42s} n={v['n']:<4d} best {fmt(v['best'])} median {fmt(v['median'])}"
                    f" stack {fmt(v['stack'])}"
                )
        print("    NOTE: 'stack' is an ensemble of all n members; a single CAMEO model belongs")
        print("          beside 'best'/'median', not beside 'stack'.")


def real_column(d: str, pack: str | None) -> dict[str, list[dict]]:
    print("\n" + "=" * 100)
    print(
        "COLUMN 2 -- THE EXPERIMENTAL LANDSCAPE (measured Gosai log2FC). Pearson r vs MEASURED labels."
    )
    print("=" * 100)
    metas = [m for m in load_metas(d, "cx182_*_meta.json") if not m.get("smoke")]
    if not metas:
        print("  no cx182 runs found")
        return {}
    by = defaultdict(list)
    for m in metas:
        by[(m["arch_key"], m["heads"], m["lfcSE_filter"], tuple(m["loss"]["head_weights"]))].append(
            m
        )

    print(
        f"{'architecture':26s} {'h':>2s} {'params':>10s} {'K562':>8s} {'HepG2':>8s} {'SKNSH':>8s} "
        f"{'pair':>8s} {'r(K-H)':>8s} {'n':>2s}"
    )
    for (k, h, filt, lw), ms in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if not filt or lw[2:] not in ((), (1.0,)):
            continue
        r = [m["report"] for m in ms]
        row = {
            c: float(np.median([x.get(f"all_test_r_{c}", np.nan) for x in r])) for c in CELLS[:h]
        }
        print(
            f"{k:26s} {h:>2d} {ms[0]['n_params']:>10,} "
            + "".join(fmt(row.get(c), 8) for c in CELLS)
            + fmt(float(np.median([x["all_test_r_mean_pair"] for x in r])), 8)
            + fmt(float(np.median([x["all_test_r_delta_K562_minus_HepG2"] for x in r])), 8)
            + f" {len(ms):>2d}"
        )
    if pack and Path(pack).exists():
        print("\n  CAMEO's own deposited numbers, in this same column:")
        for e in json.load(open(pack))["models"]:
            rows = {"full": "669k rows", "40pct": "268k rows"}.get(e.get("cameo_train_rows"), "?")
            print(
                f"    {e['cameo_id']:10s} {e['cameo_class']:16s} {e['cameo_params_3out'] / 1e6:5.2f}M "
                f"3-cell mean r {e['cameo_test_pearson_mean']}  ({rows}, their loss/recipe)"
            )
        print("    NOTE: CAMEO's scores come from a student-t/heteroscedastic loss with manifold")
        print("          mixup (and VAT for the pair-pool model). We train plain MSE with mixing")
        print("          off, so a gap here is their RECIPE as much as their architecture.")
    return by


def head_count(by: dict) -> None:
    print("\n" + "=" * 100)
    print("HEAD COUNT -- 3 heads vs 2 heads vs the free read-off, same rows, same recipe")
    print("=" * 100)
    got = defaultdict(dict)
    for (k, h, filt, lw), ms in by.items():
        if not filt or lw[2:] not in ((), (1.0,)):
            continue
        got[k][h] = ms
    print(
        f"{'architecture':26s} {'K562 3h':>8s} {'K562 2h':>8s} {'d':>7s} | {'HepG2 3h':>8s} "
        f"{'HepG2 2h':>8s} {'d':>7s} | {'r(K-H) 3h':>9s} {'r(K-H) 2h':>9s} {'d':>7s}"
    )
    acc = defaultdict(list)
    for k in sorted(got):
        if 2 not in got[k] or 3 not in got[k]:
            continue
        m3 = [m["report"] for m in got[k][3]]
        m2 = [m["report"] for m in got[k][2]]
        line = f"{k:26s}"
        for c in PAIR:
            a = float(np.median([x[f"all_test_r_{c}"] for x in m3]))
            b = float(np.median([x[f"all_test_r_{c}"] for x in m2]))
            acc[c].append(b - a)
            line += fmt(a, 8) + fmt(b, 8) + fmt(b - a, 7, 4) + " |"
        a = float(np.median([x["all_test_r_delta_K562_minus_HepG2"] for x in m3]))
        b = float(np.median([x["all_test_r_delta_K562_minus_HepG2"] for x in m2]))
        acc["delta"].append(b - a)
        line += fmt(a, 9) + fmt(b, 9) + fmt(b - a, 7, 4)
        print(line)
    print("\n  paired 2-head minus 3-head, over architectures:")
    for k, v in acc.items():
        if v:
            print(
                f"    {k:8s} mean {np.mean(v):+.4f}  median {np.median(v):+.4f}  sd {np.std(v, ddof=1) if len(v) > 1 else float('nan'):.4f}  n={len(v)}"
            )

    print("\n  THE FREE ALTERNATIVE -- read the two relevant outputs off the 3-head model")
    print(
        "  ('pair' = 3-head weights at the epoch chosen by K562+HepG2 validation r, no retraining)"
    )
    print(
        f"{'architecture':26s} {'K562 3h/all':>11s} {'K562 3h/pair':>12s} {'K562 2h':>8s} | "
        f"{'HepG2 3h/pair':>13s} {'HepG2 2h':>8s}"
    )
    ro = defaultdict(list)
    for k in sorted(got):
        if 2 not in got[k] or 3 not in got[k]:
            continue
        m3 = [m["report"] for m in got[k][3]]
        m2 = [m["report"] for m in got[k][2]]
        a_all = float(np.median([x["all_test_r_K562"] for x in m3]))
        a_pair = float(np.median([x["pair_test_r_K562"] for x in m3]))
        b = float(np.median([x["all_test_r_K562"] for x in m2]))
        h_pair = float(np.median([x["pair_test_r_HepG2"] for x in m3]))
        h2 = float(np.median([x["all_test_r_HepG2"] for x in m2]))
        ro["K562"].append(b - a_pair)
        ro["HepG2"].append(h2 - h_pair)
        print(f"{k:26s}{fmt(a_all, 11)}{fmt(a_pair, 12)}{fmt(b, 8)} |{fmt(h_pair, 13)}{fmt(h2, 8)}")
    print("\n  retrain-for-2-heads minus free read-off:")
    for k, v in ro.items():
        if v:
            print(f"    {k:8s} mean {np.mean(v):+.4f}  median {np.median(v):+.4f}  n={len(v)}")

    wt = {k: v for (k, h, f, lw), v in by.items() if f and h == 3 and lw[2:] not in ((), (1.0,))}
    if wt:
        print("\n  gradient-share probe (3 heads, third cell down-weighted):")
        for k, ms in sorted(wt.items()):
            r = [m["report"] for m in ms]
            print(
                f"    {k:26s} w={ms[0]['loss']['head_weights']}  "
                f"K562 {fmt(float(np.median([x['all_test_r_K562'] for x in r])))} "
                f"HepG2 {fmt(float(np.median([x['all_test_r_HepG2'] for x in r])))}"
            )


def filter_effect(d: str, data: str) -> None:
    print("\n" + "=" * 100)
    print("lfcSE FILTER -- what dropping the noisiest 6.1% costs, by test-set activity stratum")
    print("=" * 100)
    metas = [m for m in load_metas(d, "cx182_*_meta.json") if not m.get("smoke")]
    pairs = defaultdict(dict)
    for m in metas:
        pairs[(m["arch_key"], m["heads"], m["seed"] % 10)][m["lfcSE_filter"]] = m
    usable = {k: v for k, v in pairs.items() if True in v and False in v}
    if not usable:
        print("  no filtered/unfiltered pair finished; the filter cost is NOT measured")
        return
    z = np.load(data, allow_pickle=True)
    te_y = np.asarray(z["test_y"], np.float32)
    k562 = te_y[:, 0]
    strata = {
        "all": np.ones(len(k562), bool),
        "top decile |log2FC|": np.abs(k562) >= np.quantile(np.abs(k562), 0.9),
        "top decile log2FC": k562 >= np.quantile(k562, 0.9),
        "bottom 50%  |log2FC|": np.abs(k562) <= np.quantile(np.abs(k562), 0.5),
    }
    print(f"{'architecture':26s} {'stratum':22s} {'filtered':>9s} {'unfiltered':>11s} {'d':>8s}")
    for (k, h, s), v in sorted(usable.items()):
        pf = np.load(Path(d) / f"{v[True]['name']}.npz")["all_test_pred"]
        pu = np.load(Path(d) / f"{v[False]['name']}.npz")["all_test_pred"]
        # A length mismatch means the predictions and the labels came from different test
        # splits, which would silently compare two populations; say so instead of broadcasting.
        if len(pf) != len(k562) or len(pu) != len(k562):
            print(
                f"{k:26s} SKIPPED: predictions are {len(pf)}/{len(pu)} rows but "
                f"{Path(data).name} test_y is {len(k562)} -- different test splits"
            )
            continue
        for sname, mask in strata.items():
            a, b = pear(pf[:, 0], k562, mask), pear(pu[:, 0], k562, mask)
            print(f"{k:26s} {sname:22s}{fmt(a, 9)}{fmt(b, 11)}{fmt(a - b, 8)}")
    print("\n  d > 0 means the filter HELPED on that stratum. The dropped rows are noisier but")
    print("  slightly more active, so a positive d everywhere except the top decile would be")
    print("  the signature of a filter that buys reliability at the cost of high-activity cover.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cx181_dir", required=True)
    ap.add_argument("--cx182_dir", required=True)
    ap.add_argument("--data", required=True, help="mc180_data.npz, for test labels")
    ap.add_argument("--pack", default=None)
    ap.add_argument("--three_way", default=None)
    args = ap.parse_args()

    oracle_column(args.cx181_dir, args.three_way)
    by = real_column(args.cx182_dir, args.pack)
    if by:
        head_count(by)
    filter_effect(args.cx182_dir, args.data)
    print("\nDONE_CX183")


if __name__ == "__main__":
    main()
