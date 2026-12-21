"""Is a CAMEO deposit an ensemble, or one design wearing many names?

We want to reuse deposited models as ensemble members, and an ensemble only pays
if its members make *decorrelated* errors. Performance tables cannot answer that:
twenty variants of one trunk can all sit at 0.90 test Pearson and still fail
together. So this script measures the deposit's architectural spread three ways
that do not trust the names -- lineage (who was edited from whom), declared
`family`/top-level class, and a structural feature vector read out of the
`layers` tree and the `flow` graph -- and says plainly what it cannot measure
(error correlation, absent per-sequence predictions in the deposit).

Usage:
    python scripts/analysis/cameo_deposit_diversity.py STUDY.json [--bar 0.88]

Studies are kept separate on purpose: merging two CAMEO experiments would mix
label scales and output contracts and invent diversity that is not there.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform

# Structural motifs we care about for decorrelation: a model that reads the
# sequence through attention makes different mistakes from one that reads it
# through dilated convolutions, whatever either is called.
MOTIFS: dict[str, tuple[str, ...]] = {
    "attention": ("MultiheadAttention", "OutAttnPool", "Attn", "Attention"),
    "recurrent": ("LSTM", "GRU", "BiLSTM", "BiGRU"),
    "se_gate": ("SELayer", "SEGate", "ZeroSE"),
    "film": ("FiLM", "CellFiLM", "OutFiLM"),
    "multires_exchange": ("Exchange", "HRNet"),
    "pairpool": ("PairPool", "PairBN"),
    "gated": ("GatedUnit", "GatedLayer", "Gated"),
    "dense": ("DenseLayer", "Transition", "DenseNet"),
    "embedding": ("Embedding",),
    "rc_equivariant": ("RCConv", "RCBN", "RCLegNet"),
    "dynamic_conv": ("DynConv", "DynConvBNAct"),
    "ssm_longconv": ("S4", "Hyena", "SSM", "LongConv"),
    "inception": ("Inception",),
    "unet": ("UNet", "Up", "Down"),
    "transformer": ("TransformerEncoder", "ConvTransformer"),
    "layernorm": ("LayerNorm", "RMSBatchNorm"),
    "cell_branch": ("CellBranch", "Branch"),
}


def walk(node: dict[str, Any], depth: int = 0):
    yield node, depth
    for child in node.get("children") or []:
        yield from walk(child, depth + 1)


def model_features(model: dict[str, Any]) -> tuple[dict[str, float], Counter]:
    """Structural descriptor read from the layer tree and the flow graph."""
    tree = model.get("layers") or {}
    cls_counts: Counter = Counter()
    max_depth = 0
    n_weight_leaves = 0
    kernels: list[int] = []
    dilations: list[int] = []
    grouped = 0
    for node, depth in walk(tree):
        cls_counts[node.get("cls")] += 1
        max_depth = max(max_depth, depth)
        if node.get("kind") == "weights":
            n_weight_leaves += 1
        detail = node.get("detail") or ""
        if m := re.search(r"\bk(\d+)\b", detail):
            kernels.append(int(m.group(1)))
        dil = re.search(r"dilation (\d+)", detail)
        dilations.append(int(dil.group(1)) if dil else 1)
        if "groups" in detail:
            grouped += 1

    flow = model.get("flow") or {}
    nodes = flow.get("nodes") or []
    edges = flow.get("edges") or []
    widths = [n["out"][0] for n in nodes if n.get("out")]
    lengths = [n["out"][1] for n in nodes if n.get("out") and len(n["out"]) > 1]
    indeg: Counter = Counter()
    outdeg: Counter = Counter()
    for a, b in edges:
        indeg[b] += 1
        outdeg[a] += 1

    f: dict[str, float] = {
        "log_params": math.log10(max(model.get("parameters") or 1, 1)),
        "tree_depth": max_depth,
        "n_weight_leaves": n_weight_leaves,
        "n_flow_nodes": len(nodes),
        # >1 means the graph branches and re-joins: skips, multi-resolution arms.
        "edge_node_ratio": len(edges) / max(len(nodes), 1),
        "frac_multi_input": sum(1 for v in indeg.values() if v > 1) / max(len(nodes), 1),
        "max_indeg": max(indeg.values()) if indeg else 0,
        "mean_kernel": float(np.mean(kernels)) if kernels else 0.0,
        "max_kernel": max(kernels) if kernels else 0,
        "frac_dilated": sum(1 for d in dilations if d > 1) / max(len(dilations), 1),
        "max_dilation": max(dilations) if dilations else 1,
        "frac_grouped": grouped / max(n_weight_leaves, 1),
        "max_width": max(widths) if widths else 0,
        "mean_width": float(np.mean(widths)) if widths else 0.0,
        # <1 means the model downsamples the 240-bp axis somewhere.
        "len_ratio": (min(lengths) / max(lengths)) if lengths else 1.0,
        "n_distinct_cls": len(cls_counts),
    }
    for name, keys in MOTIFS.items():
        f[f"has_{name}"] = float(any(any(k in (c or "") for k in keys) for c in cls_counts))
    return f, cls_counts


def best_runs(study: dict[str, Any], data: str | None = None) -> dict[str, dict[str, Any]]:
    """Best scoring run per model id, by test Pearson (mean over the 3 cells).

    `data` restricts to runs on one training set ("full" = the cohort the
    depositor actually retrained on 100% of the rows and would hand over).
    """
    best: dict[str, dict[str, Any]] = {}
    for run in study.get("runs", []):
        if data is not None and run.get("data") != data:
            continue
        perf = run.get("performance") or {}
        test = perf.get("test") or {}
        p = test.get("pearson_mean")
        if p is None:
            continue
        mid = run["model"]
        if mid not in best or p > best[mid]["pearson"]:
            best[mid] = {
                "pearson": p,
                "r2": (test or {}).get("r2_mean"),
                "run": run["id"],
                "kind": run.get("kind"),
                "data": run.get("data", "40%"),
                "params": perf.get("parameters"),
            }
    return best


def lineage(models: list[dict[str, Any]]) -> tuple[dict[str, str], dict[str, int]]:
    by_id = {m["id"]: m for m in models}
    name_to_id = {m["name"]: m["id"] for m in models}
    root: dict[str, str] = {}
    depth: dict[str, int] = {}

    def resolve(mid: str, seen: frozenset = frozenset()) -> tuple[str, int]:
        if mid in root:
            return root[mid], depth[mid]
        parent = by_id[mid].get("parent")
        pid = parent if parent in by_id else name_to_id.get(parent)
        if not pid or pid in seen or pid == mid:
            root[mid], depth[mid] = mid, 0
        else:
            r, d = resolve(pid, seen | {mid})
            root[mid], depth[mid] = r, d + 1
        return root[mid], depth[mid]

    for m in models:
        resolve(m["id"])
    return root, depth


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("study")
    ap.add_argument("--bar", type=float, default=0.88, help="test pearson_mean bar")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument(
        "--data", default=None, help='restrict to runs on this training set, e.g. "full"'
    )
    args = ap.parse_args()

    study = json.load(open(args.study))
    models = study["models"]
    by_id = {m["id"]: m for m in models}
    best = best_runs(study, args.data)
    root, depth = lineage(models)

    print(f"=== {study['experiment']['id']} ===")
    print(f"{len(models)} models, {len(study['runs'])} runs, {len(best)} scored")

    scored = sorted(best.items(), key=lambda kv: -kv[1]["pearson"])
    top = scored[: args.top]
    strong = [(k, v) for k, v in scored if v["pearson"] >= args.bar]
    print(f"\n{len(strong)} models at test pearson_mean >= {args.bar}")

    # --- 1. lineage ------------------------------------------------------
    print(f"\n--- 1. LINEAGE (top {len(top)} by test pearson) ---")
    roots = Counter(root[k] for k, _ in top)
    print(f"distinct roots among top {len(top)}: {len(roots)}")
    for r, n in roots.most_common():
        print(f"   root {r} ({by_id[r]['name'][:46]}): {n}")
    print("depth distribution (top): ", dict(sorted(Counter(depth[k] for k, _ in top).items())))
    print("depth distribution (all): ", dict(sorted(Counter(depth[k] for k in by_id).items())))
    sroots = Counter(root[k] for k, _ in strong)
    print(f"distinct roots among the {len(strong)} strong models: {len(sroots)}")
    for r, n in sroots.most_common():
        print(f"   root {r} ({by_id[r]['name'][:46]}): {n}")

    # --- 2. labels -------------------------------------------------------
    print("\n--- 2. DECLARED LABELS ---")
    fam = Counter(by_id[k]["family"] for k, _ in strong)
    print(f"families among strong (n={len(strong)}): {len(fam)} distinct")
    for f, n in fam.most_common():
        print(f"   {f:38s} {n}")
    cls = Counter((by_id[k].get("layers") or {}).get("cls") for k, _ in strong)
    print(f"top-level classes among strong: {len(cls)} distinct")
    for c, n in cls.most_common():
        print(f"   {c:38s} {n}")

    # --- 3. structural clustering ---------------------------------------
    print("\n--- 3. STRUCTURE (not names) ---")
    ids = [k for k, _ in strong]
    feats, cls_counts = zip(*(model_features(by_id[k]) for k in ids))
    keys = list(feats[0])
    X = np.array([[f[k] for k in keys] for f in feats], dtype=float)
    sd = X.std(axis=0)
    keep = sd > 0
    Z = (X[:, keep] - X[:, keep].mean(axis=0)) / sd[keep]
    D = squareform(pdist(Z, metric="cosine"))
    link = linkage(pdist(Z, metric="cosine"), method="average")
    for t in (0.15, 0.25, 0.4, 0.6):
        lab = fcluster(link, t=t, criterion="distance")
        sizes = Counter(lab)
        print(
            f"  cosine cut {t}: {len(sizes)} clusters, sizes {sorted(sizes.values(), reverse=True)}"
        )
    lab = fcluster(link, t=0.4, criterion="distance")
    groups = defaultdict(list)
    for i, cl in enumerate(lab):
        groups[cl].append(i)
    print("\n  clusters at cut 0.40 (members, best test pearson):")
    for cl, idx in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        within = [D[i, j] for a, i in enumerate(idx) for j in idx[a + 1 :]]
        print(
            f"   cluster {cl}: n={len(idx)} mean_within_d={np.mean(within) if within else 0:.3f} "
            f"best={max(best[ids[i]]['pearson'] for i in idx):.4f}"
        )
        for i in idx:
            m = by_id[ids[i]]
            mot = [k[4:] for k in keys if k.startswith("has_") and feats[i][k]]
            print(
                f"      {best[ids[i]]['pearson']:.4f} {m['parameters'] / 1e6:6.2f}M "
                f"{(m.get('layers') or {}).get('cls', '?'):30s} {m['name'][:48]}"
            )
            print(f"             motifs: {','.join(mot) if mot else '(plain conv)'}")
    # nearest-neighbour distance: how close is each strong model to its nearest peer?
    nn = np.array([np.min(np.delete(D[i], i)) for i in range(len(ids))])
    print(
        f"\n  nearest-neighbour cosine distance: median {np.median(nn):.3f}, "
        f"min {nn.min():.3f}, max {nn.max():.3f}"
    )
    print(
        f"  pairs below 0.05 (near-identical structure): "
        f"{int((squareform(D) < 0.05).sum())} of {len(squareform(D))}"
    )

    # motif coverage
    print("\n  motif coverage among strong models:")
    for name in MOTIFS:
        n = sum(1 for f in feats if f[f"has_{name}"])
        if n:
            print(f"   {name:20s} {n}/{len(ids)}")

    # --- 4. predictions --------------------------------------------------
    print("\n--- 4. PREDICTION CORRELATION ---")
    blob = json.dumps(study)
    has_preds = any(
        tok in blob for tok in ('"predictions"', '"per_sequence"', '"y_pred"', '"preds":')
    )
    print(
        "deposited per-sequence predictions: "
        + ("FOUND -- compute error correlation" if has_preds else "NONE")
    )
    print("deposited weights: " + str([r["id"] for r in study["runs"] if "weights" in r] or "none"))
    if not has_preds:
        print(
            "=> error decorrelation CANNOT be measured from this deposit; structural\n"
            "   distance above is a proxy and is not a substitute."
        )

    # --- input/output contract ------------------------------------------
    print("\n--- I/O CONTRACT (strong models) ---")
    print(Counter(json.dumps(by_id[k]["inputs"]) for k, _ in strong).most_common(3))
    print(Counter(json.dumps(by_id[k]["outputs"]) for k, _ in strong).most_common(3))


if __name__ == "__main__":
    main()
