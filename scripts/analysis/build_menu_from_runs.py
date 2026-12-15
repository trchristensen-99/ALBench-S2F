# ruff: noqa
#!/usr/bin/env python
"""Build a menu json from explicitly named AutoResearch run directories.

``build_menu_perD.py`` does the same selection but only from one hardcoded layout
(``outputs/archsearch_reps_oct22/<corpus>_<D>/rep*``). Every question now being asked needs
menus assembled from runs that do not live there:

  * the TRANSFER MATRIX -- one menu per search corpus, so architectures found on corpus A can
    be trained on corpus B and the home-field advantage measured;
  * the RELIABILITY test -- one menu per independent repeat of the same search, so the spread
    of the resulting ENSEMBLE can be measured rather than the spread of single models;
  * a replacement frozen menu -- one menu drawn across several corpora at once, so the final
    recommendation is not specific to the corpus its architectures were discovered on.

Selection follows menu v1: the best configuration by search validation r from every run
first, so no single run can fill the menu, then the best remaining candidates until --total.
``--per-run-extra`` caps how many extra a single run may contribute.

    python scripts/analysis/build_menu_from_runs.py --runs 'outputs/ar129/ctx1_ep1_rep*' \
        --total 20 --out menus/transfer_genomic.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os


def candidates(run_dir: str) -> list[dict]:
    """Every proposal in one run that trained and recorded a validation r."""
    out = []
    for meta in sorted(glob.glob(os.path.join(run_dir, "*_meta.json"))):
        try:
            j = json.load(open(meta))
        except Exception:
            continue
        vr = j.get("val_r", j.get("val_pearson"))
        src = j.get("source") or j.get("code")
        if vr is None or not src:
            continue
        out.append(
            {
                "id": j.get("model_id") or os.path.basename(meta).replace("_meta.json", ""),
                "val_r": float(vr),
                "source": src,
                "train_config": j.get("train_config") or {},
                "n_params": j.get("n_params"),
                "run": os.path.basename(run_dir.rstrip("/")),
            }
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="glob over run directories")
    ap.add_argument("--total", type=int, default=20)
    ap.add_argument("--per-run-extra", type=int, default=2)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    runs = sorted(d for d in glob.glob(a.runs) if os.path.isdir(d))
    if not runs:
        raise SystemExit(f"no run directories matched {a.runs!r}")
    per_run = {d: sorted(candidates(d), key=lambda c: -c["val_r"]) for d in runs}
    per_run = {k: v for k, v in per_run.items() if v}
    if not per_run:
        raise SystemExit(f"{len(runs)} directories matched but none held a trained proposal")

    chosen, extra = [], {d: 0 for d in per_run}
    # One from each run first: a menu that is mostly one lucky run is a menu of that run.
    for d, cs in per_run.items():
        chosen.append(cs[0])
    pool = [c for d, cs in per_run.items() for c in cs[1:]]
    for c in sorted(pool, key=lambda c: -c["val_r"]):
        if len(chosen) >= a.total:
            break
        d = next(k for k in per_run if os.path.basename(k.rstrip("/")) == c["run"])
        if extra[d] >= a.per_run_extra:
            continue
        chosen.append(c)
        extra[d] += 1
    chosen = sorted(chosen, key=lambda c: -c["val_r"])[: a.total]

    # A menu file is a BARE LIST of entries with these field names -- load_menu passes the
    # parsed JSON straight to Menu.from_json, which iterates it. A dict wrapper is iterated
    # over its keys and fails with "string indices must be integers".
    entries = [
        {
            # Qualified by the run: every run numbers its proposals from r00_arch_00, so
            # bare ids collide the moment a menu draws from more than one -- which is the
            # whole point of drawing across corpora. Menu refuses duplicate ids.
            "id": f"{c['run']}__{c['id']}",
            "cell": c["run"],
            "idea": c.get("idea", ""),
            "orig_val": c["val_r"],
            "n_params": c.get("n_params"),
            "source": c["source"],
            "train_config": c["train_config"],
        }
        for c in chosen
    ]
    # Provenance goes beside the menu rather than inside it, since the format has no room
    # for it, and it is what makes a transfer result interpretable.
    side = {
        "name": a.name or os.path.splitext(os.path.basename(a.out))[0],
        "runs": [os.path.basename(d.rstrip("/")) for d in per_run],
        "candidates_per_run": {os.path.basename(d.rstrip("/")): len(v) for d, v in per_run.items()},
        "contributed": {
            os.path.basename(d.rstrip("/")): sum(
                1 for c in chosen if c["run"] == os.path.basename(d.rstrip("/"))
            )
            for d in per_run
        },
        "selection": "best per run, then best remaining, capped by --per-run-extra",
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(entries, fh, indent=1)
    with open(a.out.replace(".json", "_provenance.json"), "w") as fh:
        json.dump(side, fh, indent=1)
    print(f"{len(chosen)} configurations from {len(per_run)} runs -> {a.out}")
    for d, n in side["candidates_per_run"].items():
        print(f"  {d:<34} offered {n:>3}, contributed {side['contributed'][d]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
