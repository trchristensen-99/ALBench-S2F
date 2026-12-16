"""How far can each acquisition rule actually scale, measured rather than assumed.

The meeting's ask was to make reservoirs as big as inference time allows -- 100M candidates,
maybe a billion -- and to build timing curves so the ceiling is known rather than guessed.
Two separate costs decide that ceiling and they scale differently:

    SCORING    one forward pass per candidate. Linear in pool size, and the same for every
               rule, so it sets a floor nobody escapes.
    SELECTION  what the rule does with those scores. Top-k is a sort. k-means++ and
               farthest-point are O(N*k), which at k=150,000 is the term that actually bites
               -- the LCMD rewrite that made it 66s at 700k candidates mattered because of
               this, not because of the forward pass.

Timing each at several pool sizes gives the exponent for each rule, and the exponent is what
says whether 100M is an afternoon or a fortnight. Extrapolating from one size would assume
the thing being measured.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def timeit(fn, *a, **k):
    t0 = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="100000,300000,1000000,3000000")
    ap.add_argument("--k", type=int, default=30000, help="selection budget")
    ap.add_argument("--dim", type=int, default=64, help="embedding width for distance rules")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sizes = [int(s) for s in a.sizes.split(",")]
    rng = np.random.default_rng(0)
    rows = []

    for n in sizes:
        # Synthetic scores and embeddings: the question is how the RULE scales with n, and a
        # real pool would confound that with how long it takes to build one.
        scores = rng.standard_normal(n).astype(np.float32)
        emb = rng.standard_normal((n, a.dim)).astype(np.float32)
        k = min(a.k, n // 2)
        r = {"n": n, "k": k}

        _, r["topk_s"] = timeit(lambda: np.argpartition(-scores, k)[:k])
        _, r["sort_s"] = timeit(lambda: np.argsort(-scores)[:k])

        def fps():
            """Farthest-point, the kernel inside LCMD and k-means++ alike."""
            sq = (emb * emb).sum(1)
            sel = np.empty(min(k, 2000), np.int64)
            cur = int(np.argmax(scores))
            mind = np.full(n, np.inf, np.float32)
            for i in range(len(sel)):
                sel[i] = cur
                d = sq - 2.0 * (emb @ emb[cur]) + sq[cur]
                np.minimum(mind, d, out=mind)
                mind[cur] = -np.inf
                cur = int(np.argmax(mind))
            return sel

        # Capped at 2,000 picks and scaled up: the full k would dominate the wall clock and
        # the per-pick cost is what varies with n.
        _, t = timeit(fps)
        r["fps_2000_s"] = t
        r["fps_full_projected_s"] = t * (k / 2000.0)
        rows.append(r)
        print(
            f"n={n:>10,} k={k:>7,}  topk {r['topk_s']:.3f}s  sort {r['sort_s']:.3f}s  "
            f"fps(2k) {t:.3f}s  fps(k) ~{r['fps_full_projected_s']:.1f}s",
            flush=True,
        )

    # The exponent, which is the number that answers "can we do 100M".
    out = {"rows": rows, "k": a.k, "dim": a.dim}
    ns = np.array([r["n"] for r in rows], float)
    for key in ("topk_s", "sort_s", "fps_2000_s"):
        y = np.array([r[key] for r in rows], float)
        ok = y > 0
        if ok.sum() > 1:
            slope = float(np.polyfit(np.log(ns[ok]), np.log(y[ok]), 1)[0])
            out[f"{key}_exponent"] = slope
            at100m = float(np.exp(np.interp(np.log(1e8), np.log(ns[ok]), np.log(y[ok]))))
            # interp does not extrapolate, so project on the fitted line instead.
            c = float(np.polyfit(np.log(ns[ok]), np.log(y[ok]), 1)[1])
            at100m = float(np.exp(slope * np.log(1e8) + c))
            out[f"{key}_at_100M_s"] = at100m
            print(f"\n{key}: exponent {slope:.2f}; projected {at100m:.1f}s at 100M candidates")
    if "fps_2000_s_at_100M_s" in out:
        full = out["fps_2000_s_at_100M_s"] * (a.k / 2000.0)
        out["fps_full_at_100M_hours"] = full / 3600.0
        print(f"farthest-point at 100M for k={a.k:,}: ~{full / 3600.0:.1f} hours")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
