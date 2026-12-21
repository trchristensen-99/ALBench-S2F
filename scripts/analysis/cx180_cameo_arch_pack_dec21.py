"""Cut the CAMEO deposit down to the few architectures we actually want to retrain (arm cx181).

WHY a pack and not the study file: the agentic-search deposit is 24 MB of 229 models, almost
all of them edits of two trunks (see scripts/analysis/cameo_deposit_diversity.py -- 16 of the
20 models CAMEO retrained on 100% of the rows descend from one HRNet root). Shipping all of it
to the cluster to build four networks would also make it impossible to say later which four we
meant. The pack is small, is stamped with the deposit's own id, parameter count and reported
score, and carries the source verbatim.

Two hazards are handled here rather than at training time, because both are silent:

  * CAMEO's forward() runs manifold mixup whenever the module is in training mode and hands the
    mixing coefficients to its own loss through `torch._evoloop_mix`. Train one of these under
    a plain MSE against unmixed targets and half of every batch is regressed onto the wrong
    label, at no visible cost in the loss curve. The pack records the constructor arguments
    that switch it off; cx181 asserts the switch worked.
  * the deposit has no competitive small model of its own. Its best non-LegNet design under
    2.2M parameters is 2.26M (densenet1d_dilated, 0.8824); everything at ~1.1M is a re-skin of
    MPRA-LegNet, which we already have as a reference. The ~1M member therefore comes from the
    sibling DISTILLATION study, where a 0.92M DilatedResNet reached 0.8915 -- an architecture
    we retrain from scratch, not a distilled model we inherit.

Usage:
    python scripts/analysis/cx180_cameo_arch_pack_dec21.py \
        --search gosai40.json --distill gosai100.json --out cameo_arch_pack.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

# Picked by the diversity analysis, not by test score: C290 and C260 are the only two
# structurally independent designs in the deposit's strong end (cosine distance 0.69, the
# largest in the cohort), C187 is the best mid-size, and d1-C48 is the small rung the search
# never produced. `kw` is what the constructor needs to make the model trainable under MSE.
PICKS = [
    {
        "key": "hrnet_10m",
        "study": "search",
        "id": "arch-C290",
        "kw": {"n_outputs": None, "mix_alpha": 0.0, "mix_prob": 0.0},
        "why": "the deposit's headline model; HRNet1D multi-resolution root arch-C217",
    },
    {
        "key": "pairpool_bilstm_10m",
        "study": "search",
        "id": "arch-C260",
        "kw": {"n_outputs": None, "mix_alpha": 0.0, "mix_prob": 0.0},
        "why": "the only strong design independent of the HRNet root (root arch-C170)",
    },
    {
        "key": "densenet_2m",
        "study": "search",
        "id": "arch-C187",
        "kw": {"n_outputs": None, "mix_alpha": 0.0, "mix_prob": 0.0},
        "why": "best non-LegNet design under 2.5M in the search",
    },
    {
        "key": "dilresnet_1m",
        "study": "distill",
        "id": "d1-C48",
        "kw": {},
        "why": "the ~1M rung; the search produced no competitive model this small",
    },
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", required=True, help="gosai40 study.json (agentic search)")
    ap.add_argument("--distill", required=True, help="gosai100 study.json (distillation)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    studies = {"search": json.load(open(args.search)), "distill": json.load(open(args.distill))}
    best: dict[str, dict] = {}
    for sk, st in studies.items():
        for run in st["runs"]:
            t = (run.get("performance") or {}).get("test") or {}
            if (p := t.get("pearson_mean")) is None:
                continue
            k = (sk, run["model"])
            if k not in best or p > best[k]["pearson"]:
                best[k] = {"pearson": p, "run": run["id"], "data": run.get("data", "40pct")}

    pack = {"source_studies": {k: v["experiment"]["id"] for k, v in studies.items()}, "models": []}
    for pick in PICKS:
        st = studies[pick["study"]]
        m = next(x for x in st["models"] if x["id"] == pick["id"])
        rep = best.get((pick["study"], pick["id"]), {})
        pack["models"].append(
            {
                "key": pick["key"],
                "why": pick["why"],
                "study": st["experiment"]["id"],
                "cameo_id": m["id"],
                "cameo_name": m["name"],
                "cameo_family": m["family"],
                "cameo_class": (m.get("layers") or {}).get("cls"),
                "cameo_params_3out": m["parameters"],
                "cameo_inputs": m["inputs"],
                "cameo_outputs": m["outputs"],
                "cameo_test_pearson_mean": rep.get("pearson"),
                "cameo_test_run": rep.get("run"),
                "cameo_train_rows": rep.get("data"),
                "build_kwargs": pick["kw"],
                "source_sha1_12": hashlib.sha1(m["code"].strip().encode()).hexdigest()[:12],
                "source": m["code"],
            }
        )
    Path(args.out).write_text(json.dumps(pack, indent=2))
    print(f"wrote {args.out} with {len(pack['models'])} architectures")
    for m in pack["models"]:
        print(
            f"  {m['key']:20s} {m['cameo_id']:10s} {m['cameo_class']:16s} "
            f"{m['cameo_params_3out'] / 1e6:6.2f}M  CAMEO r={m['cameo_test_pearson_mean']} "
            f"({m['cameo_train_rows']})  sha {m['source_sha1_12']}"
        )


if __name__ == "__main__":
    main()
