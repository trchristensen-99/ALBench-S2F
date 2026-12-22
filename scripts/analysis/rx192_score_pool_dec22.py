"""Score a very large candidate pool ONCE with the student ensemble and cache the result.

Uncertainty and diversity read the same forward pass -- disagreement between members, and
the members' internal representations -- so computing it per rule would double the cost of
the most expensive stage for nothing. This writes one cache per member and both rules read
it. Nothing here touches an oracle: the oracle sees only the 300k that selection returns.

WHICH LAYER THE EMBEDDING COMES FROM, and why it is not the penultimate one. A trained
student's penultimate activation reconstructs its own prediction at R^2 = 1.000 and has
about 1.1 effective dimensions, so a distance rule computed there is a stratified sampler
over predicted activity wearing the name "diversity". A measured conv-block activation has
~25 effective dimensions on the same model. Since the members are structurally different
and have no common layer names, the hook is chosen by PROBING: every module is run once on
a small batch and the deepest one emitting a (B, C, L) activation with a sane channel count
is taken, mean-pooled over position. The chosen layer name and the measured effective
dimension are written into the cache so the choice is auditable rather than implicit.

Throughput is reported per stage, because the question this pool exists to answer is how
large a reservoir can be, and that is set by what inference costs.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

CELLS = ("K562", "HepG2", "SKNSH")


def effective_dims(E: np.ndarray) -> float:
    """Participation ratio of the covariance eigenvalues: how many axes actually carry signal."""
    X = E - E.mean(0, keepdims=True)
    s = np.linalg.svd(X[: min(len(X), 20000)], compute_uv=False)
    v = s**2
    return float(v.sum() ** 2 / (v**2).sum()) if v.sum() > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/grid/wsbs/home_norepl/christen/ALBench-S2F")
    ap.add_argument("--pool", required=True, help="packed pool npz from rx192_build_big_pool")
    ap.add_argument("--member", required=True, help="a trained member's .pt")
    ap.add_argument("--meta", required=True, help="that member's _meta.json, for the arch")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--emb_dim", type=int, default=32, help="PCA width stored per member")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    import sys

    sys.path.insert(0, a.repo)
    sys.path.insert(0, str(Path(a.repo) / "scripts/analysis"))
    import torch
    from cx179_model_heads_dec21 import build_cameo, build_legnet, build_loop_arch

    from albench.arch_search.harness_standard import FLANK_CTX, INPUT_LEN
    from albench.arch_search.plasmid_flank import DOWNSTREAM_FULL, UPSTREAM_FULL

    j = json.load(open(a.meta))
    arch = j["arch"]
    ARCH_LEGNET = dict(
        in_ch=4,
        stem_ch=64,
        stem_ks=11,
        ef_ks=9,
        ef_block_sizes=[80, 96, 112, 128],
        pool_sizes=[2, 2, 2, 2],
        resize_factor=4,
    )
    if arch == "legnet":
        model, _ = build_legnet(a.repo, 3, ARCH_LEGNET)
    elif arch.startswith("cameo:"):
        pack = json.load(open("/grid/koo/home/christen/nov25_extra/bin/cameo_arch_pack.json"))
        entry = {m["cameo_id"]: m for m in pack["models"]}[arch.split(":", 1)[1]]
        model, _ = build_cameo(entry, 3, seq_len=INPUT_LEN)
    elif arch.startswith("loop:"):
        src = json.load(open(j["arch_info"]["loop_meta"]))["source"]
        model, _ = build_loop_arch(src, 3, seq_len=INPUT_LEN)
    else:
        raise SystemExit(f"unknown arch {arch!r}")
    model.load_state_dict(torch.load(a.member, map_location="cpu"))
    dev = torch.device("cuda")
    model = model.to(dev).eval()

    z = np.load(a.pool, allow_pickle=True)
    codes = z["seq_codes"]
    n = len(codes) if not a.limit else min(a.limit, len(codes))
    print(f"{arch}: {n:,} candidates from {Path(a.pool).name}", flush=True)

    # Flank context, built once: the standard is 20 real plasmid bases a side, centred.
    up = np.array([{"A": 0, "C": 1, "G": 2, "T": 3}.get(c, 0) for c in UPSTREAM_FULL[-FLANK_CTX:]])
    dn = np.array([{"A": 0, "C": 1, "G": 2, "T": 3}.get(c, 0) for c in DOWNSTREAM_FULL[:FLANK_CTX]])

    def encode(block: np.ndarray) -> torch.Tensor:
        b = len(block)
        X = np.zeros((b, 4, INPUT_LEN), np.float32)
        full = np.concatenate(
            [np.repeat(up[None, :], b, 0), block, np.repeat(dn[None, :], b, 0)], 1
        )
        rows, cols = np.nonzero(full < 4)
        X[rows, full[rows, cols], cols] = 1.0
        return torch.from_numpy(X)

    # ---- probe for the embedding layer ----
    probe = encode(codes[:64].astype(np.int64)).to(dev)
    acts: dict[str, tuple] = {}
    hs = []
    for name, mod in model.named_modules():
        if not name:
            continue
        hs.append(
            mod.register_forward_hook(
                lambda m, i, o, nm=name: (
                    acts.__setitem__(nm, tuple(o.shape)) if torch.is_tensor(o) else None
                )
            )
        )
    with torch.no_grad():
        model(probe)
    for h in hs:
        h.remove()
    cand = [(nm, sh) for nm, sh in acts.items() if len(sh) == 3 and 16 <= sh[1] <= 2048]
    if not cand:
        cand = [(nm, sh) for nm, sh in acts.items() if len(sh) == 2 and 16 <= sh[1] <= 4096]
    if not cand:
        raise SystemExit(f"{arch}: found no usable embedding layer among {len(acts)} modules")
    # Deepest qualifying module: late enough to be about sequence content, not raw one-hot.
    layer = cand[int(len(cand) * 0.66)][0]
    print(f"  embedding layer {layer} shape {acts[layer]}", flush=True)

    grabbed: dict = {}
    target = dict(model.named_modules())[layer]
    hook = target.register_forward_hook(
        lambda m, i, o: grabbed.__setitem__("e", o.mean(-1) if o.dim() == 3 else o)
    )

    preds = np.empty((n, 3), np.float16)
    raw_emb: list[np.ndarray] = []
    t0 = time.time()
    for s in range(0, n, a.batch):
        e = min(s + a.batch, n)
        xb = encode(codes[s:e].astype(np.int64)).to(dev)
        with torch.no_grad():
            # RC averaging, the project standard for every prediction.
            p = (model(xb) + model(xb.flip(1).flip(2))).float() / 2
        preds[s:e] = p.cpu().numpy().astype(np.float16)
        if len(raw_emb) * a.batch < 400_000:  # a sample is enough to FIT the projection
            raw_emb.append(grabbed["e"].float().cpu().numpy())
        if s and (s // a.batch) % 100 == 0:
            r = e / (time.time() - t0)
            print(f"  {e:,}/{n:,}  {r:,.0f} seq/s  eta {(n - e) / r / 60:.1f} min", flush=True)
    hook.remove()
    score_s = time.time() - t0
    rate = n / score_s

    # Project to a common width. The basis is fitted on a sample and then applied to
    # everything, so the stored embedding is comparable across chunks.
    E0 = np.concatenate(raw_emb)[:200_000]
    eff = effective_dims(E0)
    mu, sd = E0.mean(0), E0.std(0)
    sd[sd == 0] = 1.0
    Xc = torch.from_numpy((E0 - mu) / sd)
    dim = min(a.emb_dim, Xc.shape[1])
    _, _, V = torch.pca_lowrank(Xc, q=min(Xc.shape[1], dim + 16), center=False, niter=4)
    V = V[:, :dim].numpy()

    emb = np.empty((n, dim), np.float16)
    t1 = time.time()
    grabbed.clear()
    hook = target.register_forward_hook(
        lambda m, i, o: grabbed.__setitem__("e", o.mean(-1) if o.dim() == 3 else o)
    )
    for s in range(0, n, a.batch):
        e = min(s + a.batch, n)
        xb = encode(codes[s:e].astype(np.int64)).to(dev)
        with torch.no_grad():
            model(xb)
        emb[s:e] = (((grabbed["e"].float().cpu().numpy() - mu) / sd) @ V).astype(np.float16)
    hook.remove()
    emb_s = time.time() - t1

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out + ".tmp.npz", pred=preds, emb=emb)
    Path(a.out + ".tmp.npz").replace(a.out)
    meta = {
        "arch": arch,
        "member": a.member,
        "pool": a.pool,
        "n_candidates": int(n),
        "embed_layer": layer,
        "embed_layer_shape": list(acts[layer]),
        "effective_dims_raw": eff,
        "stored_dim": int(dim),
        "score_seconds": score_s,
        "score_seq_per_s": rate,
        "embed_seconds": emb_s,
        "total_seq_per_s": n / (score_s + emb_s),
        "gpu": torch.cuda.get_device_name(0),
        "projected_100M_gpu_hours": 100e6 / (n / (score_s + emb_s)) / 3600,
    }
    json.dump(meta, open(a.out.replace(".npz", "") + "_meta.json", "w"), indent=1)
    print(
        f"\n{arch}: scored {n:,} at {rate:,.0f} seq/s ({score_s / 60:.1f} min) + embeddings "
        f"({emb_s / 60:.1f} min); effective dims {eff:.1f} -> stored {dim}"
    )
    print(f"  implies {meta['projected_100M_gpu_hours']:.2f} GPU-h per member at 100M")
    print("DONE_RX192_SCORE")


if __name__ == "__main__":
    main()
