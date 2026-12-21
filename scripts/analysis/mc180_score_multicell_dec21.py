"""Score the mc180 three-cell LegNet seeds against the REAL Gosai measurements.

Two things it must not do. It must not blend members with a plain mean -- the canonical blend
in this project is the positive ElasticNetCV stack fitted on each cell's own held-out
validation predictions (albench.ensemble.stack), and a mean collapses on uneven members; the
mean is printed anyway, as a control, never as the headline. And it must not quietly mix the
two label scales: every number here is Pearson r against the measurement, with the same
predictions scored against oracle_v3 K562 printed separately so the offset is visible.

Gosai discards an oligo whose replicate lfcSE exceeds 1 in any cell. The project's canonical
chr7+13 genomic test set turns out to lie ENTIRELY inside that filter, so masking it would
report the same number twice. The contrast is therefore drawn on the chromosome SUPERSET --
every Table S2 row on chr7 or chr13 -- scored unfiltered and filtered, with the reliability
ceiling sqrt(1 - mean(se^2)/var(y)) each view implies, because a Pearson r cannot be read
against CAMEO's number without knowing which of the two populations it was measured on.
"""

from __future__ import annotations

import argparse
import json
from glob import glob
from pathlib import Path

import numpy as np

CELLS = ("K562", "HepG2", "SKNSH")


def pear(a, b, m=None) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    k = np.isfinite(a) & np.isfinite(b)
    if m is not None:
        k = k & m
    if k.sum() < 3:
        return float("nan")
    return float(np.corrcoef(a[k], b[k])[0, 1])


def mse(a, b, m=None) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    k = np.isfinite(a) & np.isfinite(b)
    if m is not None:
        k = k & m
    return float(np.mean((a[k] - b[k]) ** 2)) if k.sum() else float("nan")


def ceiling(y, se, m) -> float:
    """The best Pearson r any predictor can reach against a label carrying this much replicate noise."""
    k = np.isfinite(y) & np.isfinite(se) & m
    return float(np.sqrt(max(0.0, 1.0 - np.mean(se[k] ** 2) / np.var(y[k]))))


def block(P, view) -> dict:
    """Every number for one prediction matrix on one evaluation view."""
    y, m = view["y"], view["mask"]
    d = {}
    for j, c in enumerate(CELLS):
        d[f"r_{c}"] = pear(P[:, j], y[:, j], m)
        d[f"mse_{c}"] = mse(P[:, j], y[:, j], m)
    d["r_mean"] = float(np.mean([d[f"r_{c}"] for c in CELLS]))
    d["r_delta_K562_minus_HepG2"] = pear(P[:, 0] - P[:, 1], y[:, 0] - y[:, 1], m)
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/grid/wsbs/home_norepl/christen/ALBench-S2F")
    ap.add_argument("--data", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    import sys

    sys.path.insert(0, a.repo)
    from albench.ensemble.stack import fit_elasticnet_stack

    z = np.load(a.data, allow_pickle=True)
    va_y = np.asarray(z["val_y"], np.float64)
    te_y = np.asarray(z["test_y"], np.float64)
    te_se = np.asarray(z["test_se"], np.float64)
    ta_y = np.asarray(z["testall_y"], np.float64)
    ta_se = np.asarray(z["testall_se"], np.float64)
    ta_ok = np.asarray(z["testall_se_ok"], bool)
    or_k562 = (
        np.asarray(z["test_oracle_k562"], np.float64) if "test_oracle_k562" in z.files else None
    )

    VIEWS = [
        dict(
            name="canonical chr7+13 (study test set)",
            key="test_pred",
            y=te_y,
            se=te_se,
            mask=np.ones(len(te_y), bool),
        ),
        dict(
            name="all chr7+13, UNFILTERED",
            key="testall_pred",
            y=ta_y,
            se=ta_se,
            mask=np.ones(len(ta_y), bool),
        ),
        dict(
            name="all chr7+13, Gosai lfcSE<=1",
            key="testall_pred",
            y=ta_y,
            se=ta_se,
            mask=ta_ok,
        ),
    ]
    te_ok = np.isfinite(te_se).all(1) & (te_se <= 1.0).all(1)
    print(
        f"canonical test n={len(te_y):,}, of which lfcSE<=1 everywhere: {int(te_ok.sum()):,} ({te_ok.mean():.2%})\n"
        f"chr7+13 superset n={len(ta_y):,}, of which lfcSE<=1 everywhere: {int(ta_ok.sum()):,} ({ta_ok.mean():.2%})"
    )
    for v in VIEWS:
        v["n"] = int(v["mask"].sum())
        v["ceiling"] = {
            c: ceiling(v["y"][:, j], v["se"][:, j], v["mask"]) for j, c in enumerate(CELLS)
        }
        print(
            f"  [{v['name']}] n={v['n']:,}  reliability ceiling: "
            + "  ".join(f"{c} {v['ceiling'][c]:.4f}" for c in CELLS)
        )

    recs = []
    for npz in sorted(glob(str(Path(a.dir) / "*.npz"))):
        mp = npz[:-4] + "_meta.json"
        if not Path(mp).exists():
            continue
        meta = json.loads(Path(mp).read_text())
        if meta.get("smoke"):
            print(f"  skipping smoke run {Path(npz).name}")
            continue
        d = np.load(npz)
        shapes = {k: d[k].shape for k in ("val_pred", "test_pred", "testall_pred") if k in d.files}
        want = {"val_pred": va_y.shape, "test_pred": te_y.shape, "testall_pred": ta_y.shape}
        if shapes != want:
            print(f"  SHAPE SKIP {Path(npz).name}: {shapes} != {want}")
            continue
        recs.append((Path(npz).stem, meta, {k: np.asarray(d[k], np.float64) for k in want}))
    if not recs:
        raise SystemExit(f"no scoreable members in {a.dir}")
    print(f"\n{len(recs)} members: " + ", ".join(r[0] for r in recs))

    out = {
        "n_members": len(recs),
        "cfg": recs[0][1].get("cfg"),
        "n_train": recs[0][1].get("n_train"),
        "views": {v["name"]: {"n": v["n"], "ceiling": v["ceiling"]} for v in VIEWS},
        "members": [],
        "stack": {},
        "plain_mean": {},
    }

    # One stack per cell, each fitted on that cell's own validation predictions (stack.py's
    # invariant), then applied unchanged to every evaluation view.
    blends, stk = {}, {k: np.zeros_like(recs[0][2][k]) for k in ("test_pred", "testall_pred")}
    for j, c in enumerate(CELLS):
        vX = np.stack([p["val_pred"][:, j] for _, _, p in recs])
        fin = np.isfinite(va_y[:, j])
        tX = np.stack([p["test_pred"][:, j] for _, _, p in recs])
        _, _, info, enet = fit_elasticnet_stack(
            vX[:, fin], va_y[fin, j], tX, return_info=True, return_estimator=True
        )
        blends[c] = {k: info[k] for k in ("n_models", "n_kept", "alpha", "l1_ratio")}
        for k in stk:
            stk[k][:, j] = enet.predict(np.stack([p[k][:, j] for _, _, p in recs]).T)
    out["stack"]["blend"] = blends
    mean_pred = {k: np.mean([p[k] for _, _, p in recs], 0) for k in stk}

    for name, meta, p in recs:
        row = {
            "name": name,
            "seed": meta.get("seed"),
            "best_epoch": meta.get("best_epoch"),
            "train_min": round((meta.get("train_time_sec") or 0) / 60, 1),
            "gpu": meta.get("gpu"),
            "val_r_mean": float(np.mean([pear(p["val_pred"][:, j], va_y[:, j]) for j in range(3)])),
        }
        for v in VIEWS:
            row[v["name"]] = block(p[v["key"]], v)
        if or_k562 is not None:
            row["r_K562_oracle_labels"] = pear(p["test_pred"][:, 0], or_k562)
        out["members"].append(row)
    for label, P in (("stack", stk), ("plain_mean", mean_pred)):
        for v in VIEWS:
            out[label][v["name"]] = block(P[v["key"]], v)
        if or_k562 is not None:
            out[label]["r_K562_oracle_labels"] = pear(P["test_pred"][:, 0], or_k562)

    hdr = (
        ["member", "best ep"]
        + [f"r {c}" for c in CELLS]
        + ["r mean", "r delta"]
        + [f"mse {c}" for c in CELLS]
    )

    def line(tag, d):
        vals = (
            [d[f"r_{c}"] for c in CELLS]
            + [d["r_mean"], d["r_delta_K562_minus_HepG2"]]
            + [d[f"mse_{c}"] for c in CELLS]
        )
        return f"  {tag:>22s}  " + "  ".join(f"{v:9.4f}" for v in vals)

    for v in VIEWS:
        print(f"\n=== {v['name']}  (n={v['n']:,}, REAL measured labels) ===")
        print("  " + "  ".join(f"{h:>9s}" for h in hdr))
        for row in out["members"]:
            print(line(f"{row['name'][-14:]} ep{row['best_epoch']}", row[v["name"]]))
        print(line("ENET STACK", out["stack"][v["name"]]))
        print(line("plain mean (control)", out["plain_mean"][v["name"]]))
    print("\nstack blend per cell: " + json.dumps(blends))
    if or_k562 is not None:
        canon = VIEWS[0]["name"]
        offs = [r["r_K562_oracle_labels"] - r[canon]["r_K562"] for r in out["members"]]
        s = out["stack"]
        print(
            f"\noracle-vs-real offset on the SAME predictions (K562, canonical test set): "
            f"members median {np.median(offs):+.4f}; stack {s['r_K562_oracle_labels'] - s[canon]['r_K562']:+.4f} "
            f"(oracle {s['r_K562_oracle_labels']:.4f} vs real {s[canon]['r_K562']:.4f})"
        )
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2, default=str))
        print(f"\nwrote {a.json}")
    print("DONE_MC180_SCORE", flush=True)


if __name__ == "__main__":
    main()
