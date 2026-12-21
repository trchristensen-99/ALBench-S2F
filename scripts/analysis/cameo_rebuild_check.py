"""Can a CAMEO deposit's `code` actually be re-instantiated, or is it a listing?

Before planning any reuse of deposited architectures at our +100k / +300k
settings we need to know whether the deposited source stands on its own: no
missing helper imports, a usable constructor, a forward pass that runs, a
parameter count that matches what the deposit claims, and an output width we
can repoint at our number of cells. This script answers that by writing each
model's `code` to a scratch module, importing it, building it and pushing one
small CPU batch through -- it trains nothing.

Usage:
    python scripts/analysis/cameo_rebuild_check.py STUDY.json [--n 5] [--names A B]

The deposited code is third-party source: it is written to an isolated scratch
directory and imported from there, never executed in place.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import tempfile
import traceback
from pathlib import Path

import torch


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check(model: dict, score: float | None, outdir: Path) -> dict:
    res: dict = {"name": model["name"], "id": model["id"], "score": score}
    code = model["code"]
    res["has_build_model"] = bool(re.search(r"^def build_model", code, re.M))
    # An evoloop side-channel: the loss reads these globals after forward().
    res["evoloop_globals"] = sorted(set(re.findall(r"torch\._evoloop_\w+", code)))
    shape = list((model.get("inputs") or {}).values())[0].get("shape")
    res["in_shape"] = shape
    res["out_shape"] = list((model.get("outputs") or {}).values())[0].get("shape")

    safe = re.sub(r"\W", "_", model["id"])
    path = outdir / f"cameo_{safe}.py"
    path.write_text(code)
    try:
        mod = load_module(path, f"cameo_{safe}")
    except Exception:
        res["status"] = "IMPORT FAILED"
        res["error"] = traceback.format_exc(limit=2)
        return res

    builder = getattr(mod, "build_model", None)
    if builder is None:
        res["status"] = "NO build_model"
        return res
    try:
        net = builder()
        net.eval()
    except Exception:
        res["status"] = "BUILD FAILED"
        res["error"] = traceback.format_exc(limit=2)
        return res

    res["params"] = sum(p.numel() for p in net.parameters())
    res["params_declared"] = model.get("parameters")
    res["params_match"] = res["params"] == res["params_declared"]
    try:
        x = torch.zeros(2, *shape)
        x[:, 0] = 1.0  # a poly-A batch; we only need the shapes to line up
        with torch.no_grad():
            y = net(x)
        res["fwd_out"] = list(y.shape) if torch.is_tensor(y) else type(y).__name__
        res["status"] = "OK"
    except Exception:
        res["status"] = "FORWARD FAILED"
        res["error"] = traceback.format_exc(limit=2)
        return res

    # Can the head be repointed at a different number of cells?
    for k in ("n_outputs", "n_out", "num_outputs", "n_cells"):
        if f"{k}=" in code.split("def build_model")[-1] or f"{k}=" in code:
            try:
                alt = builder(**{k: 2})
                with torch.no_grad():
                    ya = alt(torch.zeros(2, *shape))
                res["retarget_kw"] = k
                res["retarget_out"] = list(ya.shape)
            except Exception:
                continue
            break
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("study")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--names", nargs="*", default=None)
    args = ap.parse_args()

    study = json.load(open(args.study))
    best: dict[str, float] = {}
    for run in study["runs"]:
        t = (run.get("performance") or {}).get("test") or {}
        if (p := t.get("pearson_mean")) is not None:
            best[run["model"]] = max(best.get(run["model"], -9), p)

    models = study["models"]
    if args.names:
        chosen = [m for m in models if m["name"] in args.names]
    else:
        chosen = sorted(
            (m for m in models if m["id"] in best),
            key=lambda m: -best[m["id"]],
        )[: args.n]

    outdir = Path(tempfile.mkdtemp(prefix="cameo_rebuild_"))
    print(f"scratch: {outdir}\n")
    ok = 0
    for m in chosen:
        r = check(m, best.get(m["id"]), outdir)
        print(f"--- {r['name']}  ({r['id']})  test_r={r['score']}")
        print(f"    status            : {r['status']}")
        print(f"    build_model()     : {r['has_build_model']}")
        print(f"    in / declared out : {r['in_shape']} -> {r['out_shape']}")
        if "params" in r:
            print(
                f"    params rebuilt    : {r['params']:,} "
                f"(declared {r['params_declared']:,}, match={r['params_match']})"
            )
        if "fwd_out" in r:
            print(f"    forward(2,{r['in_shape'][0]},{r['in_shape'][1]}) -> {r['fwd_out']}")
        if "retarget_kw" in r:
            print(
                f"    retarget head     : build_model({r['retarget_kw']}=2) -> {r['retarget_out']}"
            )
        else:
            print("    retarget head     : NO constructor kwarg found for output count")
        if r["evoloop_globals"]:
            print(f"    harness coupling  : writes {', '.join(r['evoloop_globals'])}")
        if "error" in r:
            print("    error:", r["error"].strip().splitlines()[-1])
        ok += r["status"] == "OK"
        print()
    print(f"{ok}/{len(chosen)} rebuilt and ran a forward pass.")


if __name__ == "__main__":
    main()
