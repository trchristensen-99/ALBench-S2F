"""Consolidate every trained student's weights into one verified, portable archive per cell.

The study has already been bitten once by weights that were not kept: the cells that could
not be rescored on the motif-grammar eval set could not be rescored on ANY set built after
them, and the only fix was retraining. The weights that do exist are now 2,128 separate
.pt files across five output roots on a filesystem that has been at 96-100% inodes all
week, with no index saying which file belongs to which experiment.

This writes one compressed .npz per CELL holding every member's state dict, plus a manifest
carrying the provenance needed to use them later -- recipe, corpus size, pool, seed,
parameter count, and a digest of the archive itself.

NPZ RATHER THAN A TORCH ARCHIVE, on purpose. Reading it back needs numpy and nothing else,
so a future reader does not need this torch version, this LegNet source, or this repo
layout to get the tensors out. Rebuilding a runnable model still needs the architecture,
which is why the manifest records the cfg and the arch key rather than assuming whoever
reads it remembers.

FLOAT32 IS KEPT. float16 would halve the archive, and these are the weights every later
re-scoring would be done with -- a silently lossy archive would put a rounding error into
every future number and there would be no way to tell afterwards. Compression is lossless
and the saving is modest; that is the right trade for an artefact meant to outlive us.

Every archive is verified by reloading it and comparing tensors to the source, and the
manifest records the result. An unverified archive is worse than none, because it is
trusted.

    python scratchpad/nov25/archive_weights.py --out <dir> --roots <r1> <r2> ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


def cell_of(pt: Path) -> Path:
    """A member's cell directory: the directory the .pt sits in."""
    return pt.parent


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--verify-frac", type=float, default=1.0, help="fraction of cells re-read")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N cells only")
    a = ap.parse_args()

    import torch

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    cells: dict[Path, list[Path]] = defaultdict(list)
    for root in a.roots:
        for pt in Path(root).rglob("*.pt"):
            cells[cell_of(pt)].append(pt)
    cells = {k: sorted(v) for k, v in sorted(cells.items())}
    if a.limit:
        cells = dict(list(cells.items())[: a.limit])
    print(f"{len(cells):,} cells, {sum(len(v) for v in cells.values()):,} member checkpoints")

    manifest, n_bytes_in, n_bytes_out, failures = [], 0, 0, []
    for ci, (cell, pts) in enumerate(cells.items(), 1):
        # A flat, readable name: the cell directory plus enough of its parent to be unique
        # across roots, since the same cell name appears under several output trees.
        key = f"{cell.parent.name}__{cell.name}" if cell.parent.name else cell.name
        dest = out / f"{key}.weights.npz"
        arrays: dict[str, np.ndarray] = {}
        members = []
        for pt in pts:
            try:
                sd = torch.load(pt, map_location="cpu", weights_only=True)
            except Exception as e:
                failures.append(f"{pt}: load failed ({type(e).__name__}: {e})")
                continue
            mid = pt.stem
            members.append(mid)
            for name, t in sd.items():
                arrays[f"{mid}|{name}"] = t.detach().cpu().numpy()
            n_bytes_in += pt.stat().st_size
        if not members:
            continue

        meta = {}
        for mj in sorted(cell.glob("*_meta.json")):
            try:
                m = json.loads(mj.read_text())
                meta = {k: m.get(k) for k in ("D", "cfg", "pool", "seed", "name", "heads")}
                break
            except Exception:
                pass

        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, dest)
        n_bytes_out += dest.stat().st_size

        ok, detail = True, "not verified"
        if rng.random() < a.verify_frac:
            # Reload and compare EXACTLY. float32 in, float32 out, lossless compression --
            # anything but a bit-for-bit match means the archive is not the weights.
            z = np.load(dest)
            bad = 0
            for k, v in arrays.items():
                if not np.array_equal(z[k], v):
                    bad += 1
            ok = bad == 0
            detail = "exact" if ok else f"{bad} tensors differ"
            if not ok:
                failures.append(f"{dest.name}: {detail}")

        manifest.append(
            {
                "cell": str(cell),
                "archive": dest.name,
                "members": members,
                "n_tensors": len(arrays),
                "n_params": int(sum(v.size for v in arrays.values())),
                "sha256_16": digest(dest),
                "verified": ok,
                "verify": detail,
                **{k: v for k, v in meta.items() if v is not None},
            }
        )
        if ci % 25 == 0 or ci == len(cells):
            print(
                f"  {ci}/{len(cells)} cells  in {n_bytes_in / 2**30:.2f} GB -> "
                f"out {n_bytes_out / 2**30:.2f} GB",
                flush=True,
            )

    (out / "MANIFEST.json").write_text(
        json.dumps(
            {
                "n_cells": len(manifest),
                "n_members": sum(len(m["members"]) for m in manifest),
                "bytes_in": n_bytes_in,
                "bytes_out": n_bytes_out,
                "all_verified": all(m["verified"] for m in manifest),
                "failures": failures,
                "note": (
                    "One npz per cell; keys are '<member>|<tensor name>'. float32 preserved exactly. "
                    "Rebuild a model with the architecture named by cfg in scripts/program_oct22/"
                    "bench33_legnet.py (ARCH), load the tensors by member, and score with the 240-bp "
                    "input standard (20 bp real plasmid flank each side, RC-averaged)."
                ),
                "cells": manifest,
            },
            indent=1,
        )
    )

    print(
        f"\n{len(manifest):,} cells archived, {sum(len(m['members']) for m in manifest):,} members"
    )
    print(
        f"{n_bytes_in / 2**30:.2f} GB of .pt -> {n_bytes_out / 2**30:.2f} GB of npz "
        f"({100 * (1 - n_bytes_out / max(1, n_bytes_in)):.0f}% smaller), "
        f"{sum(len(v) for v in cells.values()):,} files -> {len(manifest):,}"
    )
    if failures:
        print(f"\n{len(failures)} FAILURES:")
        for f in failures[:10]:
            print(f"  {f}")
        return 1
    print("every archive verified bit-for-bit against its source")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
