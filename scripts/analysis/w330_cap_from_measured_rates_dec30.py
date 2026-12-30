"""w330 part 2: project every measured model's FULL-schedule cost to a larger D, and read the
cap straight off that distribution instead of off a round number.

sec/epoch is a rate, so it is recoverable even from a model the clock cut short
(train_time_sec / epochs_trained). Scaling it by D/D0 is exact for a fixed architecture --
per-epoch cost is linear in the number of rows -- so a cap can be sized to a stated completion
rate rather than hoped at. The number that matters is not the median model but the p90/p95 one:
the cap has to be loose enough that the EXPENSIVE architectures, which are the large ones,
finish, or capacity and convergence stay entangled the way they are in ar195.
"""

from __future__ import annotations

import json
import os

import numpy as np

K = "/grid/koo/home/christen/nov25_extra"
OUT = f"{K}/outputs"


def load(dirs):
    rows = []
    for d in dirs:
        root = f"{OUT}/{d}"
        if not os.path.isdir(root):
            continue
        for dp, _dn, fns in os.walk(root):
            for fn in fns:
                if fn.endswith("_meta.json"):
                    try:
                        with open(f"{dp}/{fn}") as fh:
                            m = json.load(fh)
                    except Exception:  # noqa: BLE001
                        continue
                    m["_wave"] = d
                    m["_cell"] = os.path.basename(dp)
                    rows.append(m)
    return rows


def rate_rows(rows, cls):
    """(sec/epoch, epochs_requested, n_params, best_r, id) for models with a usable rate."""
    out = []
    for m in rows:
        g = str(m.get("gpu", "")).lower()
        if cls.lower() not in g:
            continue
        ep = m.get("epochs_trained") or 0
        ts = m.get("train_time_sec") or 0
        if ep < 3 or ts <= 0:
            continue
        req = m.get("epochs_requested") or ep
        out.append(
            (
                ts / ep,
                req,
                m.get("n_params") or 0,
                m.get("best_val_pearson") or m.get("val_pearson") or np.nan,
                f"{m['_cell']}/{m.get('model_id', '?')}",
            )
        )
    return out


def cap_table(label, rows, D0, Ds, caps_min):
    need0 = np.array([r[0] * r[1] for r in rows])  # sec to finish the schedule it was given
    par = np.array([r[2] for r in rows], dtype=float)
    print(f"\n  {label}  n={len(rows)}  measured at D={D0:,}")
    print(
        f"    full-schedule need at D={D0:,}: "
        f"med={np.median(need0) / 60:.0f}min p75={np.percentile(need0, 75) / 60:.0f} "
        f"p90={np.percentile(need0, 90) / 60:.0f} p95={np.percentile(need0, 95) / 60:.0f} "
        f"max={need0.max() / 60:.0f}min"
    )
    big = par >= np.percentile(par, 75)
    print(
        f"    upper-quartile-params models only (n={big.sum()}): "
        f"med={np.median(need0[big]) / 60:.0f}min p90={np.percentile(need0[big], 90) / 60:.0f} "
        f"p95={np.percentile(need0[big], 95) / 60:.0f}min"
    )
    print(f"    {'D':>9s} " + " ".join(f"{c:>6d}m" for c in caps_min) + "   |  cap for 90% / 95%")
    for D in Ds:
        need = need0 * (D / D0)
        frac = [100 * np.mean(need <= c * 60) for c in caps_min]
        c90 = np.percentile(need, 90) / 60
        c95 = np.percentile(need, 95) / 60
        print(
            f"    {D:>9,} "
            + " ".join(f"{f:>6.0f}%" for f in frac)
            + f"   |  {c90:>6.0f} / {c95:.0f} min"
        )


def main() -> None:
    print("=" * 96)
    print("YEAST -- rates measured at D=30,000 (y230 H100 / y230v V100) and D=100,000 (w310)")
    print("=" * 96)
    y = load(["y230", "y230v", "w310", "yeast_ladder", "tb253"])
    y = [m for m in y if (m.get("task") or "yeast") == "yeast"]
    for cls in ("H100", "V100"):
        r30 = [
            x
            for x in rate_rows(
                [m for m in y if (m.get("D") or m.get("n_train") or 30000) == 30000], cls
            )
        ]
        if r30:
            cap_table(
                f"yeast {cls}",
                r30,
                30_000,
                (100_000, 300_000, 600_000, 1_000_000),
                (60, 120, 240, 360, 480, 720),
            )
    r100 = rate_rows([m for m in y if (m.get("D") or m.get("n_train") or 0) == 100000], "H100")
    if r100:
        cap_table(
            "yeast H100 (measured at 100k)",
            r100,
            100_000,
            (300_000, 600_000, 1_000_000),
            (60, 120, 240, 360, 480, 720),
        )

    print()
    print("=" * 96)
    print("HUMAN -- rates from ar195/w320")
    print("=" * 96)
    h = load(["ar195", "w320"])
    h = [m for m in h if (m.get("task") or "k562") == "k562"]
    for cls in ("H100", "V100"):
        # ar195 metas mostly predate the D stamp; the wave ran at D=300,000 (ar195_multicond)
        rr = rate_rows(h, cls)
        if rr:
            cap_table(
                f"human {cls} (assuming the unstamped ar195 rows are D=300k)",
                rr,
                300_000,
                (300_000, 600_000, 1_000_000),
                (120, 170, 240, 360, 480, 720),
            )

    print()
    print("=" * 96)
    print("THE ARCHITECTURES WORTH SCALING UP: best yeast models already measured")
    print("=" * 96)
    best = []
    for m in y:
        r = m.get("best_val_pearson") or m.get("val_pearson")
        if r is None or not m.get("n_params"):
            continue
        ep = m.get("epochs_trained") or 0
        ts = m.get("train_time_sec") or 0
        best.append(
            (
                r,
                m.get("val_contrast_recovered"),
                m["n_params"],
                (m.get("D") or m.get("n_train") or -1),
                str(m.get("gpu", ""))[:12],
                (ts / ep) if ep >= 3 and ts else float("nan"),
                m.get("epochs_requested") or 0,
                m["_cell"],
                m.get("model_id", "?"),
                bool(m.get("truncated_by_time")),
            )
        )
    best.sort(key=lambda t: -t[0])
    print(
        f"  {'val r':>7s} {'contrast':>8s} {'params':>11s} {'D':>8s} {'gpu':12s} "
        f"{'s/ep':>7s} {'req_ep':>6s} {'trunc':>5s}  cell/model"
    )
    for t in best[:25]:
        c = f"{t[1]:.4f}" if isinstance(t[1], float) else "   -   "
        print(
            f"  {t[0]:>7.4f} {c:>8s} {t[2]:>11,} {t[3]:>8} {t[4]:12s} "
            f"{t[5]:>7.1f} {t[6]:>6} {str(t[9]):>5s}  {t[7]}/{t[8]}"
        )

    # cost of scaling each of the top models up, on H100
    print()
    print("  cost to retrain each top-10 architecture to its FULL schedule at larger D (H100):")
    for t in best[:10]:
        if not np.isfinite(t[5]) or t[3] <= 0:
            continue
        for D in (300_000, 600_000, 1_000_000):
            hrs = t[5] * (D / t[3]) * max(t[6], 100) / 3600
            print(f"    {t[7]}/{t[8]:14s} params={t[2]:>9,}  D={D:>9,}  {hrs:>6.1f} h/model")
        print()


if __name__ == "__main__":
    main()
