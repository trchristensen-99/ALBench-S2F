"""Do cheap proxies for farthest-point selection pick the same sequences?

Timing (tm156) showed the diversity rules are bounded by a CONSTANT, not by their exponent:
farthest-point starts ~190x above a sort at 1M and grows no faster, because it makes one
full pass over the pool per pick. So an approximation pays by cutting passes or shrinking
what each pass costs, and the question is whether it still picks the same sequences.

Two things are measured, because they can disagree:

  OVERLAP      the fraction of the exact selection a proxy recovers. A proxy can be fast and
               pick a quite different set that is just as good, so a low overlap is not by
               itself a failure -- it is a reason to look at the second measure.
  SPREAD       the minimum pairwise distance the selection achieves, which is what
               farthest-point is maximising. If a proxy matches the exact rule's spread it
               has done the job whatever it picked.

Proxies, cheapest first:
  random_projection   distances in d' << d dims; a Johnson-Lindenstrauss projection preserves
                      pairwise distance to within a factor that shrinks with d'.
  subsample_coreset   exact FPS on a uniform subsample, then fill from the nearest unselected
                      candidates; turns N*k into (fN)*k.
  bucket_lsh          hash to buckets by sign of random projections, take the top-scoring
                      member of each; a single O(N) pass with no pairwise term at all.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def fps_exact(emb, k, start):
    n = len(emb)
    sq = (emb * emb).sum(1)
    sel = np.empty(k, np.int64)
    cur = start
    mind = np.full(n, np.inf, np.float32)
    for i in range(k):
        sel[i] = cur
        d = sq - 2.0 * (emb @ emb[cur]) + sq[cur]
        np.minimum(mind, d, out=mind)
        mind[cur] = -np.inf
        cur = int(np.argmax(mind))
    return sel


def fps_projected(emb, k, start, dim, rng):
    # Johnson-Lindenstrauss: a random Gaussian projection preserves pairwise distances, so
    # the ORDER farthest-point walks in is mostly preserved while each pass costs d'/d.
    P = rng.standard_normal((emb.shape[1], dim)).astype(np.float32) / np.sqrt(dim)
    return fps_exact((emb @ P).astype(np.float32), k, start)


def fps_coreset(emb, k, start, frac, rng):
    n = len(emb)
    m = max(k, int(n * frac))
    idx = rng.choice(n, size=m, replace=False)
    if start not in idx:
        idx[0] = start
    sub = emb[idx]
    local = fps_exact(sub, min(k, len(sub)), int(np.where(idx == start)[0][0]))
    return idx[local]


def bucket_lsh(emb, k, scores, bits, rng):
    # One O(N) pass: sign of random projections gives a bucket id, and the best-scoring
    # member of each bucket is taken. No pairwise distance is ever computed.
    P = rng.standard_normal((emb.shape[1], bits)).astype(np.float32)
    code = (emb @ P > 0).astype(np.uint8)
    key = np.zeros(len(emb), np.int64)
    for b in range(bits):
        key = (key << 1) | code[:, b]
    order = np.argsort(-scores)
    seen, out = set(), []
    for i in order:
        kk = int(key[i])
        if kk in seen:
            continue
        seen.add(kk)
        out.append(i)
        if len(out) >= k:
            break
    if len(out) < k:  # too few buckets: top up by score
        for i in order:
            if i not in out:
                out.append(int(i))
            if len(out) >= k:
                break
    return np.array(out[:k], np.int64)


def spread(emb, sel, rng, probe=2000):
    """Mean nearest-neighbour distance inside the selection -- what FPS maximises."""
    s = sel if len(sel) <= probe else rng.choice(sel, probe, replace=False)
    E = emb[s]
    sq = (E * E).sum(1)
    D = sq[:, None] - 2.0 * (E @ E.T) + sq[None, :]
    np.fill_diagonal(D, np.inf)
    return float(np.sqrt(np.maximum(D.min(1), 0)).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500_000)
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    # Clustered rather than uniform: a real embedding has structure, and on uniform noise
    # every method looks equally good because there is nothing to find.
    centers = rng.standard_normal((40, a.dim)).astype(np.float32) * 3.0
    which = rng.integers(0, 40, a.n)
    emb = (centers[which] + rng.standard_normal((a.n, a.dim)).astype(np.float32)).astype(np.float32)
    scores = rng.standard_normal(a.n).astype(np.float32)
    start = int(np.argmax(scores))

    t0 = time.perf_counter()
    exact = fps_exact(emb, a.k, start)
    t_exact = time.perf_counter() - t0
    s_exact = spread(emb, exact, rng)
    print(f"exact farthest-point: {t_exact:.2f}s  spread {s_exact:.4f}")

    rows = [
        {
            "method": "exact",
            "seconds": t_exact,
            "speedup": 1.0,
            "overlap": 1.0,
            "spread": s_exact,
            "spread_ratio": 1.0,
        }
    ]
    ex = set(exact.tolist())

    def run(name, fn):
        t = time.perf_counter()
        sel = fn()
        dt = time.perf_counter() - t
        ov = len(ex & set(sel.tolist())) / len(ex)
        sp = spread(emb, sel, rng)
        rows.append(
            {
                "method": name,
                "seconds": dt,
                "speedup": t_exact / dt,
                "overlap": ov,
                "spread": sp,
                "spread_ratio": sp / s_exact,
            }
        )
        print(
            f"{name:<26}{dt:>8.2f}s  {t_exact / dt:>6.1f}x  overlap {ov:>6.1%}  "
            f"spread {sp:.4f} ({sp / s_exact:.3f} of exact)"
        )

    for d in (8, 16, 32):
        run(f"random_projection_d{d}", lambda d=d: fps_projected(emb, a.k, start, d, rng))
    for f in (0.02, 0.10):
        run(f"subsample_coreset_{f:g}", lambda f=f: fps_coreset(emb, a.k, start, f, rng))
    for b in (12, 16):
        run(f"bucket_lsh_{b}bit", lambda b=b: bucket_lsh(emb, a.k, scores, b, rng))

    best = max(
        (r for r in rows if r["method"] != "exact"),
        key=lambda r: r["spread_ratio"] * min(r["speedup"], 50),
    )
    print(
        f"\nbest speed-for-spread trade: {best['method']} "
        f"({best['speedup']:.1f}x, {best['spread_ratio']:.3f} of exact spread)"
    )
    print("Overlap and spread disagree by design: a proxy that picks different sequences but")
    print("achieves the same spread has done farthest-point's job, so spread is the one to")
    print("judge on. The in-silico check that matters next is downstream model r.")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"rows": rows, "n": a.n, "k": a.k, "dim": a.dim}, indent=1))
    print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
