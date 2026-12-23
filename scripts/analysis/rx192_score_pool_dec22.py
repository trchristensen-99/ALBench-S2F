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
    ap.add_argument("--shard", type=int, default=0, help="this shard's index")
    ap.add_argument(
        "--n_shards",
        type=int,
        default=1,
        help="scoring is embarrassingly parallel over candidates, and members are "
        "independent of each other, so member x shard is the grid that turns a 20-hour "
        "serial pass over 100M into about half an hour across the free GPUs",
    )
    ap.add_argument(
        "--fit_basis_only",
        action="store_true",
        help="score a subsample, fit the shared PCA basis, write it and stop",
    )
    ap.add_argument(
        "--basis",
        default="",
        help="a .npz holding a PCA basis fitted elsewhere. Shards MUST share one basis or "
        "their embeddings are in different coordinate systems and a distance between two "
        "shards is meaningless; shard 0 writes it and the rest read it",
    )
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

    z = np.load(a.pool, allow_pickle=True, mmap_mode="r")
    codes = z["seq_codes"]
    n_total = len(codes) if not a.limit else min(a.limit, len(codes))
    # A shard index outside the grid addresses rows past the end of the pool, and `n` below
    # is arithmetic, not len(codes), so the mismatch surfaces as a confusing shape error deep
    # in the scoring loop rather than here. The launcher derives SH from SLURM_ARRAY_TASK_ID
    # with no bound of its own, so an array sized to anything other than members x shards
    # produces exactly this.
    if not 0 <= a.shard < a.n_shards:
        raise SystemExit(f"--shard {a.shard} is outside 0..{a.n_shards - 1}")
    lo = n_total * a.shard // a.n_shards
    hi = n_total * (a.shard + 1) // a.n_shards
    codes = codes[lo:hi]
    n = hi - lo
    if len(codes) != n:
        raise SystemExit(f"shard {a.shard} wanted rows [{lo:,}, {hi:,}) but got {len(codes):,}")
    if a.fit_basis_only and n > 200_000:
        # The basis has to describe the WHOLE pool, and run_pass reads a contiguous prefix.
        # rx192_build_big_pool concatenates its inputs and never shuffles, so the first
        # 200,000 rows are one reservoir's draw: a basis fitted there is a basis for that
        # reservoir, applied to all six. Stride instead, which costs nothing and spans
        # every source.
        step = n // 200_000
        codes = np.ascontiguousarray(codes[::step][:200_000])
        n = len(codes)
        print(f"basis sample: every {step}th row, {n:,} rows spanning the whole shard")
    print(
        f"{arch}: shard {a.shard + 1}/{a.n_shards} = rows [{lo:,}, {hi:,}) "
        f"of {n_total:,} in {Path(a.pool).name}",
        flush=True,
    )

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

    # ---- the shared basis, and the layer it was fitted on ----
    # A basis that was ASKED FOR and is not there is a missing dependency, not a licence to
    # fit a private one. Silently falling back meant every shard built its own PCA from its
    # own rows, so a distance between two shards was a distance between two different
    # coordinate systems -- the exact failure the --basis help says must not happen -- and
    # the only trace was `passes_over_pool: 2` in a meta nobody reads.
    basis = None
    basis_layer = ""
    if a.basis and not a.fit_basis_only:
        if not Path(a.basis).exists():
            raise SystemExit(
                f"--basis {a.basis} does not exist. Run the --fit_basis_only pass for this "
                "member first; shards MUST share one basis or their embeddings are in "
                "different coordinate systems."
            )
        b = np.load(a.basis)
        mu, sd, V, eff = b["mu"], b["sd"], b["V"], float(b["eff"])
        basis_layer = str(b["layer"]) if "layer" in b.files else ""
        basis = "loaded"
        print(f"  basis from {a.basis}: {V.shape[0]} -> {V.shape[1]} at layer {basis_layer!r}")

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

    # Choosing by DEPTH alone picks collapsed layers. Measured on this pool, taking the
    # module two thirds of the way down gave 55.5 effective dimensions on one member and
    # 2.8 on another -- and a 2.8-dimensional space is the degenerate case the whole
    # exercise exists to avoid, because a distance rule computed there is a one-dimensional
    # sampler wearing the name diversity. So the layer is chosen by MEASURING what the
    # diversity rule actually needs: the participation ratio of the activation covariance,
    # on a sample, over a spread of depths. The runners-up are recorded so the margin of
    # the choice is visible rather than implied.
    probe_rows = encode(codes[: min(4096, n)].astype(np.int64)).to(dev)
    tried = []
    span = sorted({int(len(cand) * f) for f in (0.3, 0.45, 0.6, 0.75, 0.9, 1.0)} - {len(cand)})
    for i in span:
        nm = cand[i][0]
        grab: dict = {}
        h = dict(model.named_modules())[nm].register_forward_hook(
            lambda m, inp, o, g=grab: g.__setitem__("e", o.mean(-1) if o.dim() == 3 else o)
        )
        with torch.no_grad():
            model(probe_rows)
        h.remove()
        E = grab["e"].float().cpu().numpy()
        if E.ndim != 2 or E.shape[1] < 8:
            continue
        tried.append((effective_dims(E), nm, tuple(acts[nm])))
    if not tried:
        raise SystemExit(f"{arch}: no probed layer produced a usable 2-D activation")
    # Sort on the MEASUREMENT, breaking ties on depth. `tried.sort(reverse=True)` compared
    # the whole tuple, so an exact tie -- routine, because a Conv1d, its BatchNorm and its
    # activation all emit the same tensor shape and near-identical participation ratios --
    # was broken by the layer NAME, descending. That is not a measurement.
    order = {nm: i for i, (nm, _) in enumerate(cand)}
    tried.sort(key=lambda t: (-t[0], order[t[1]]))
    eff_probe, layer, _ = tried[0]
    # The probe runs on this SHARD's first rows. The pool is built by concatenating
    # reservoirs and is never shuffled, so shard k's rows are not shard 0's, and two shards
    # measuring near-tied layers can pick different modules. Those modules routinely share a
    # channel count, so projecting one through the other's basis succeeds and returns
    # coordinates that are quietly wrong. When a basis is supplied it names the layer it was
    # fitted on, and that layer is what this shard must use.
    layer_source = "probe"
    if basis_layer:
        if basis_layer != layer:
            print(
                f"  NOTE probe picked {layer} ({eff_probe:.1f} eff dims) but the shared basis "
                f"was fitted at {basis_layer}; using the basis layer so every shard lands in "
                f"one coordinate system",
                flush=True,
            )
        if basis_layer not in dict(model.named_modules()):
            raise SystemExit(f"{arch}: basis layer {basis_layer!r} is not a module of this model")
        layer, layer_source = basis_layer, "basis"
        # `effective_dims_probe` must describe the layer actually hooked, or the meta's
        # headline number belongs to a layer the run did not use.
        # (falling back to the basis's own measurement when this shard's span did not
        # happen to probe that layer, rather than to NaN, which would read as unusable)
        eff_probe = next((d for d, nm, _ in tried if nm == layer), eff)
    del probe_rows
    print(
        f"  embedding layer {layer} ({layer_source}) shape {acts.get(layer)} with "
        f"{eff_probe:.1f} effective dims; " + ", ".join(f"{nm}={d:.1f}" for d, nm, _ in tried[1:4]),
        flush=True,
    )
    if eff_probe < 8:
        print(
            f"  WARNING {arch}: best layer still only {eff_probe:.1f} effective dims. A "
            f"distance rule here is close to one-dimensional; treat this member's "
            f"contribution to the diversity space as unreliable.",
            flush=True,
        )

    grabbed: dict = {}
    target = dict(model.named_modules())[layer]
    hook = target.register_forward_hook(
        lambda m, i, o: grabbed.__setitem__("e", o.mean(-1) if o.dim() == 3 else o)
    )

    # A shared basis turns this into ONE pass (it was loaded above, before the probe, because
    # the layer it names is the layer this shard must hook). Without one the old two-pass
    # path still works for a self-contained, single-shard run.

    def run_pass(project, want_raw, limit=0):
        """One sweep. Returns (preds, projected|None, raw_sample|None, seconds)."""
        m = limit or n
        P = np.empty((m, 3), np.float16)
        E = np.empty((m, V.shape[1]), np.float16) if project else None
        raw: list[np.ndarray] = []
        t = time.time()
        for s0 in range(0, m, a.batch):
            e0 = min(s0 + a.batch, m)
            xb = encode(codes[s0:e0].astype(np.int64)).to(dev)
            with torch.no_grad():
                # RC averaging, the project standard for every prediction.
                pr = (model(xb) + model(xb.flip(1).flip(2))).float() / 2
            P[s0:e0] = pr.cpu().numpy().astype(np.float16)
            g = grabbed["e"].float().cpu().numpy()
            if project:
                E[s0:e0] = (((g - mu) / sd) @ V).astype(np.float16)
            if want_raw and len(raw) * a.batch < 400_000:
                raw.append(g)
            if s0 and (s0 // a.batch) % 100 == 0:
                r = e0 / (time.time() - t)
                print(
                    f"  {e0:,}/{m:,}  {r:,.0f} seq/s  eta {(m - e0) / r / 60:.1f} min", flush=True
                )
        return P, E, (np.concatenate(raw)[:200_000] if raw else None), time.time() - t

    if a.fit_basis_only:
        _, _, E0, t_fit = run_pass(False, True, limit=min(n, 200_000))
        eff = effective_dims(E0)
        mu, sd = E0.mean(0), E0.std(0)
        sd[sd == 0] = 1.0
        Xc = torch.from_numpy((E0 - mu) / sd)
        dim = min(a.emb_dim, Xc.shape[1])
        _, _, Vt = torch.pca_lowrank(Xc, q=min(Xc.shape[1], dim + 16), center=False, niter=4)
        Path(a.basis).parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.basis, mu=mu, sd=sd, V=Vt[:, :dim].numpy(), eff=eff, layer=layer)
        hook.remove()
        print(f"wrote basis {a.basis}: raw {E0.shape[1]} -> {dim}, effective dims {eff:.1f}")
        print("DONE_RX192_BASIS")
        return

    if basis:
        preds, emb, _, score_s = run_pass(True, False)
        emb_s, dim = 0.0, V.shape[1]
        n_passes = 1
    else:
        preds, _, E0, score_s = run_pass(False, True)
        eff = effective_dims(E0)
        mu, sd = E0.mean(0), E0.std(0)
        sd[sd == 0] = 1.0
        Xc = torch.from_numpy((E0 - mu) / sd)
        dim = min(a.emb_dim, Xc.shape[1])
        _, _, Vt = torch.pca_lowrank(Xc, q=min(Xc.shape[1], dim + 16), center=False, niter=4)
        V = Vt[:, :dim].numpy()
        _, emb, _, emb_s = run_pass(True, False)
        n_passes = 2
    hook.remove()
    rate = n / score_s

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out + ".tmp.npz", pred=preds, emb=emb)
    Path(a.out + ".tmp.npz").replace(a.out)
    meta = {
        "arch": arch,
        "member": a.member,
        "pool": a.pool,
        "n_candidates": int(n),
        "embed_layer": layer,
        "embed_layer_source": layer_source,
        "basis": a.basis or None,
        "embed_layer_shape": list(acts.get(layer, ())),
        "effective_dims_raw": eff,
        "effective_dims_probe": eff_probe,
        "probed_layers": [{"layer": nm, "effective_dims": d} for d, nm, _ in tried],
        "embedding_usable": bool(eff_probe >= 8),
        "stored_dim": int(dim),
        "shard": a.shard,
        "n_shards": a.n_shards,
        "row_range": [int(lo), int(hi)],
        "passes_over_pool": n_passes,
        "score_seconds": score_s,
        "score_seq_per_s": rate,
        "embed_seconds": emb_s,
        "total_seq_per_s": n / (score_s + emb_s),
        "gpu": torch.cuda.get_device_name(0),
        "projected_100M_gpu_hours_one_gpu": 100e6 / (n / (score_s + emb_s)) / 3600,
        "projected_1B_gpu_hours_one_gpu": 1e9 / (n / (score_s + emb_s)) / 3600,
    }
    json.dump(meta, open(a.out.replace(".npz", "") + "_meta.json", "w"), indent=1)
    print(
        f"\n{arch}: scored {n:,} at {rate:,.0f} seq/s ({score_s / 60:.1f} min) + embeddings "
        f"({emb_s / 60:.1f} min); effective dims {eff:.1f} -> stored {dim}"
    )
    print(
        f"  {n_passes} pass(es); implies {meta['projected_100M_gpu_hours_one_gpu']:.2f} GPU-h "
        f"per member at 100M and {meta['projected_1B_gpu_hours_one_gpu']:.1f} at 1B, on ONE gpu"
    )
    print("DONE_RX192_SCORE")


if __name__ == "__main__":
    main()
