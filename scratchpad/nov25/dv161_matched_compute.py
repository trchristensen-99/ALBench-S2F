"""Is a fast proxy on a bigger reservoir better than the exact rule on a small one?

dv159 asked whether a proxy picks as well as exact farthest-point at the SAME pool size,
which is the wrong comparison for the decision actually facing us. The reservoir is not
fixed: if a proxy runs 12x faster, it can be pointed at a pool 12x larger for the same wall
clock. The question is therefore three-way, per proxy:

    exact on N          what we do today
    proxy on N          what the proxy costs us in selection quality
    proxy on N x speedup   what the proxy BUYS by making a bigger pool affordable

A proxy that loses 6% of the spread at matched N but can see twelve times as many candidates
may still come out ahead, because a larger pool contains better candidates to begin with.
That trade is the whole argument for approximating, and dv159 could not see it.

Spread is measured per selected sequence, so the three numbers are comparable even though
the pools differ in size: a bigger pool should raise the achievable spread, and the question
is whether it raises it enough to pay for the proxy's loss.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def make_pool(n, dim, rng, n_centers=40):
    c = rng.standard_normal((n_centers, dim)).astype(np.float32) * 3.0
    w = rng.integers(0, n_centers, n)
    return (c[w] + rng.standard_normal((n, dim)).astype(np.float32)).astype(np.float32)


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


def coreset(emb, k, start, frac, rng):
    n = len(emb)
    m = max(k, int(n * frac))
    idx = rng.choice(n, size=m, replace=False)
    idx[0] = start
    local = fps_exact(emb[idx], min(k, m), 0)
    return idx[local]


def lsh(emb, k, scores, bits, rng):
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
        out.append(int(i))
        if len(out) >= k:
            break
    for i in order:
        if len(out) >= k:
            break
        if int(i) not in out:
            out.append(int(i))
    return np.array(out[:k], np.int64)


def spread(emb, sel, rng, probe=1500):
    s = sel if len(sel) <= probe else rng.choice(sel, probe, replace=False)
    E = emb[s]
    sq = (E * E).sum(1)
    Dm = sq[:, None] - 2.0 * (E @ E.T) + sq[None, :]
    np.fill_diagonal(Dm, np.inf)
    return float(np.sqrt(np.maximum(Dm.min(1), 0)).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300_000, help="the reservoir we can afford exactly")
    ap.add_argument("--k", type=int, default=1500)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    base = make_pool(a.n, a.dim, rng)
    sc = rng.standard_normal(a.n).astype(np.float32)
    t0 = time.perf_counter()
    ex = fps_exact(base, a.k, int(np.argmax(sc)))
    t_exact = time.perf_counter() - t0
    s_exact = spread(base, ex, rng)
    print(f"exact on N={a.n:,}: {t_exact:.2f}s  spread {s_exact:.4f}\n")
    rows = [
        {"method": "exact", "pool": a.n, "seconds": t_exact, "spread": s_exact, "vs_exact": 1.0}
    ]

    proxies = [
        ("coreset_0.10", lambda e, k, s_, r: coreset(e, k, int(np.argmax(s_)), 0.10, r)),
        ("coreset_0.02", lambda e, k, s_, r: coreset(e, k, int(np.argmax(s_)), 0.02, r)),
        ("lsh_14bit", lambda e, k, s_, r: lsh(e, k, s_, 14, r)),
    ]

    for name, fn in proxies:
        t = time.perf_counter()
        sel = fn(base, a.k, sc, rng)
        dt = time.perf_counter() - t
        sp = spread(base, sel, rng)
        speed = t_exact / dt if dt > 0 else 1.0
        rows.append(
            {
                "method": name,
                "pool": a.n,
                "seconds": dt,
                "spread": sp,
                "vs_exact": sp / s_exact,
                "speedup": speed,
            }
        )
        print(
            f"{name} on N={a.n:,}: {dt:.2f}s ({speed:.1f}x)  spread {sp:.4f} "
            f"({sp / s_exact:.3f} of exact)"
        )

        # The point of the exercise: the same wall clock buys a pool `speed` times larger.
        big_n = int(min(a.n * speed, 20_000_000))
        big = make_pool(big_n, a.dim, rng)
        bsc = rng.standard_normal(big_n).astype(np.float32)
        t = time.perf_counter()
        bsel = fn(big, a.k, bsc, rng)
        bdt = time.perf_counter() - t
        bsp = spread(big, bsel, rng)
        rows.append(
            {
                "method": f"{name}_on_bigger",
                "pool": big_n,
                "seconds": bdt,
                "spread": bsp,
                "vs_exact": bsp / s_exact,
                "speedup": speed,
            }
        )
        verdict = "BEATS exact" if bsp > s_exact else "still below exact"
        print(
            f"   -> same budget on N={big_n:,}: {bdt:.2f}s  spread {bsp:.4f} "
            f"({bsp / s_exact:.3f} of exact)  {verdict}\n"
        )
        del big, bsc

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"rows": rows, "k": a.k, "n": a.n}, indent=1))
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
