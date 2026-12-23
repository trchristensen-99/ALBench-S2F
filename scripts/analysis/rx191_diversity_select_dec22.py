"""Diversity acquisition over a HETEROGENEOUS ensemble, two ways, and how far apart they land.

Why not prediction-space diversity: a trained student's penultimate layer is close to
one-dimensional along predicted activity, so "diverse predictions" collapses to "spread of
predicted activity" and the rule silently becomes a stratified activity sampler. Diversity
is supposed to be about SEQUENCE features, so both variants here work in the models'
representation spaces and never touch the predicted scalar.

Two ways to combine several models' spaces, because there is no canonical one:

  (a) JOINT. z-score each model's embedding columns WITHIN that model, concatenate, PCA to a
      common dimension, and run one k-means++ over the joint space. Z-scoring first is what
      stops the model with the largest activations from owning the metric.

  (b) PER-MODEL. run k-means++ separately in each model's own space and take an equal share
      from each. This never mixes incommensurable axes, at the cost of letting the models
      disagree about what is covered.

They are reported together with the overlap between their selections, because if they agree
the choice does not matter and that is the useful answer.

THE COST PROBLEM, and what is done about it. Exact k-means++ is k sequential rounds, each
touching all n candidates: at k=300,000 and n~900,000 that is tens of terabytes of memory
traffic, about six GPU-hours per arm, which is not affordable here. This uses BATCHED D^2
sampling: each round draws `batch` points at once with probability proportional to the
squared distance to the nearest chosen centre, then updates the distances once. With
batch=1 it IS exact k-means++; above 1 it is the oversampling idea behind k-means||. The
approximation is measured rather than asserted -- `--selfcheck` runs exact and batched at a
small k on the same data and prints the overlap -- and the batch size is stamped into the
output.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def _load_embeddings(paths: list[str]) -> dict[str, np.ndarray]:
    out = {}
    for p in paths:
        name = Path(p).stem.replace("emb_", "")
        e = np.load(p)
        e = e["emb"] if hasattr(e, "files") else e
        out[name] = np.ascontiguousarray(np.asarray(e, np.float32))
    n = {v.shape[0] for v in out.values()}
    if len(n) != 1:
        raise SystemExit(
            f"embeddings disagree on candidate count: { {k: v.shape for k, v in out.items()} }"
        )
    return out


def kmeanspp_batched(
    X,
    k: int,
    seed: int,
    batch: int = 1,
    device: str = "cuda",
    log_every: int = 50,
    rule: str = "farthest",
):
    """Greedy coverage selection in one embedding space.

    rule="farthest" is greedy farthest-point (LCMD): take the points furthest from everything
    already chosen. That is what the registered `diversity_kmeans` actually does despite its
    name, and it is the diversity-ONLY rule this arm needs -- no uncertainty term and no
    fusion of any kind. rule="d2" samples proportional to squared distance instead, which is
    k-means++ seeding; it is kept as the standard the batching below is checked against.

    batch=1 is the exact sequential algorithm either way; batch>1 takes that many points per
    round, which is what makes k=300,000 over tens of millions of candidates affordable.
    """
    import torch

    g = torch.Generator(device=device).manual_seed(int(seed))
    X = torch.as_tensor(X, dtype=torch.float32, device=device)
    n = X.shape[0]
    if k > n:
        raise ValueError(f"cannot select {k} from {n} candidates")
    first = int(torch.randint(n, (1,), generator=g, device=device).item())
    chosen = [torch.tensor([first], device=device)]
    n_chosen = 1
    min_d = ((X - X[first]) ** 2).sum(1)
    t0, rounds = time.time(), 0
    while n_chosen < k:
        b = min(batch, k - n_chosen)
        probs = min_d.clamp_min(0).clone()
        probs[torch.cat(chosen)] = 0.0
        if float(probs.sum()) <= 0:
            # Every remaining point sits on a centre: the space has collapsed. Say so instead
            # of returning a random tail that looks like a diverse batch.
            print(
                f"  WARNING embedding collapsed after {n_chosen}/{k}; remaining picks are random",
                flush=True,
            )
            mask = torch.ones(n, dtype=torch.bool, device=device)
            mask[torch.cat(chosen)] = False
            rest = torch.nonzero(mask).squeeze(1)
            perm = torch.randperm(rest.numel(), generator=g, device=device)[: k - n_chosen]
            chosen.append(rest[perm])
            break
        if rule == "farthest":
            # Deterministic: the b points currently least covered. Greedy LCMD.
            idx = torch.topk(probs, b).indices
        else:
            idx = torch.multinomial(probs, b, replacement=False, generator=g)
        chosen.append(idx)
        n_chosen += int(idx.numel())
        # One distance update per ROUND rather than per centre: that is the whole saving.
        # Chunked over candidates so the (chunk, batch) distance block stays near 0.5 GB
        # however large n and batch get.
        C = X[idx]
        step = max(1, 2**27 // max(int(idx.numel()), 1))
        for s in range(0, n, step):
            e = min(s + step, n)
            min_d[s:e] = torch.minimum(min_d[s:e], torch.cdist(X[s:e], C).pow_(2).amin(1))
        rounds += 1
        if log_every and rounds % log_every == 0:
            print(f"  k-means++ {n_chosen}/{k} ({time.time() - t0:.0f}s)", flush=True)
    return torch.cat(chosen)[:k].cpu().numpy()


def pca(X: np.ndarray, dim: int, seed: int = 0) -> np.ndarray:
    """Randomised PCA via the covariance eigenvectors; dim is capped at the rank available."""
    import torch

    Xc = torch.as_tensor(X, dtype=torch.float32)
    Xc = Xc - Xc.mean(0, keepdim=True)
    dim = min(dim, Xc.shape[1])
    q = min(Xc.shape[1], dim + 16)
    _, _, V = torch.pca_lowrank(Xc, q=q, center=False, niter=4)
    return (Xc @ V[:, :dim]).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", nargs="+", required=True, help="one emb_<model>.npy per member")
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--variant", required=True, choices=("a", "b", "both"))
    ap.add_argument("--pca_dim", type=int, default=64)
    ap.add_argument("--batch", type=int, default=256, help="points per round; 1 is exact")
    ap.add_argument(
        "--rule",
        default="farthest",
        choices=("farthest", "d2"),
        help="farthest = greedy farthest-point (LCMD), which is what diversity_kmeans does "
        "and the diversity-only rule this arm needs; d2 = k-means++ seeding",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="npz of selected indices")
    ap.add_argument(
        "--selfcheck",
        type=int,
        default=0,
        help="if set, also run EXACT k-means++ at this k and report the overlap with batched",
    )
    a = ap.parse_args()

    E = _load_embeddings(a.emb)
    n = next(iter(E.values())).shape[0]
    print(
        f"{len(E)} members, {n:,} candidates: "
        + ", ".join(f"{k} d={v.shape[1]}" for k, v in E.items())
    )
    if a.k > n:
        raise SystemExit(f"budget {a.k:,} exceeds the {n:,} candidates")

    report: dict = {
        "n_candidates": n,
        "k": a.k,
        "members": {k: int(v.shape[1]) for k, v in E.items()},
        "batch": a.batch,
        "rule": a.rule,
        "pca_dim": a.pca_dim,
        "seed": a.seed,
    }
    picks: dict[str, np.ndarray] = {}

    if a.variant in ("a", "both"):
        t0 = time.time()
        # z-score WITHIN each model first: without it the member with the largest activation
        # scale sets the metric and the others are decoration.
        Z = []
        for name, e in sorted(E.items()):
            sd = e.std(0, keepdims=True)
            sd[sd == 0] = 1.0
            Z.append((e - e.mean(0, keepdims=True)) / sd)
        J = pca(np.concatenate(Z, 1), a.pca_dim)
        print(f"variant a: joint space {J.shape}, PCA {time.time() - t0:.0f}s", flush=True)
        picks["a"] = np.sort(kmeanspp_batched(J, a.k, a.seed, a.batch, rule=a.rule))
        report["seconds_a"] = time.time() - t0

    if a.variant in ("b", "both"):
        t0 = time.time()
        names = sorted(E)
        # Equal share per model, largest-remainder so the shares sum to exactly k.
        base, rem = divmod(a.k, len(names))
        want = {nm: base + (1 if i < rem else 0) for i, nm in enumerate(names)}
        got: list[int] = []
        seen: set[int] = set()
        for i, nm in enumerate(names):
            P = pca(E[nm], a.pca_dim)
            # Over-ask by what has already been taken, because a point this member would
            # have chosen may already be in the batch from an earlier member; without the
            # slack the member silently contributes less than its share.
            sel = kmeanspp_batched(
                P, min(want[nm] + len(seen), n), a.seed + i, a.batch, log_every=0, rule=a.rule
            )
            take = [int(x) for x in sel if int(x) not in seen][: want[nm]]
            seen.update(take)
            got.extend(take)
            report[f"b_share_{nm}"] = len(take)
            print(f"variant b: {nm} contributed {len(take):,} of {want[nm]:,}", flush=True)
        if len(got) < a.k:
            # Members overlapped more than the slack allowed. Top up at random rather than
            # returning a short batch, and record how many rows that was.
            pool = np.setdiff1d(np.arange(n), np.asarray(got, dtype=np.int64))
            rng = np.random.default_rng(a.seed)
            top_up = a.k - len(got)
            got.extend(rng.choice(pool, top_up, replace=False).tolist())
            report["b_topped_up"] = int(top_up)
            print(f"variant b: topped up {top_up:,} rows at random", flush=True)
        picks["b"] = np.sort(np.asarray(got[: a.k], dtype=np.int64))
        report["seconds_b"] = time.time() - t0

    if "a" in picks and "b" in picks:
        inter = len(set(picks["a"].tolist()) & set(picks["b"].tolist()))
        report["overlap_a_b"] = inter
        report["jaccard_a_b"] = inter / (2 * a.k - inter)
        # The expected overlap if the two were independent uniform draws of the same size,
        # which is the only thing that says whether an observed overlap is interesting.
        report["overlap_if_independent"] = a.k * a.k / n
        print(
            f"\nvariant a vs b: {inter:,} of {a.k:,} shared "
            f"(Jaccard {report['jaccard_a_b']:.3f}); two independent draws this size would "
            f"share about {report['overlap_if_independent']:,.0f}"
        )

    if a.selfcheck:
        kk = min(a.selfcheck, n // 4)
        name = sorted(E)[0]
        P = pca(E[name], a.pca_dim)
        t0 = time.time()
        exact = set(kmeanspp_batched(P, kk, a.seed, 1, log_every=0, rule=a.rule).tolist())
        t_exact = time.time() - t0
        t0 = time.time()
        appr = set(kmeanspp_batched(P, kk, a.seed, a.batch, log_every=0, rule=a.rule).tolist())
        t_appr = time.time() - t0
        ov = len(exact & appr)
        report["selfcheck"] = {
            "k": kk,
            "overlap": ov,
            "frac": ov / kk,
            "exact_seconds": t_exact,
            "batched_seconds": t_appr,
            "expected_if_independent": kk * kk / n,
        }
        print(
            f"\nselfcheck at k={kk:,} on {name}: batched and exact share {ov:,} ({ov / kk:.1%}); "
            f"independent draws would share {kk * kk / n:,.0f}. "
            f"exact {t_exact:.0f}s vs batched {t_appr:.0f}s"
        )

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **{f"idx_{k}": v for k, v in picks.items()}, report=json.dumps(report))
    json.dump(report, open(a.out.replace(".npz", "") + "_meta.json", "w"), indent=1)
    print(f"\nwrote {a.out}")
    print("DONE_RX191_DIVERSITY")


if __name__ == "__main__":
    main()
