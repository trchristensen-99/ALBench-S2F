"""as122, yl120 and ly93: the three arms that finished alongside the composition grid."""

from __future__ import annotations

import glob
import json
import os

import numpy as np

K = "/grid/koo/home/christen/nov25_extra"
HEAD = ("test_genomic", "test_ood", "test_random_32k")


def reps(d: str) -> list[dict]:
    return [json.load(open(m))["report"] for m in sorted(glob.glob(f"{d}/*/r*_meta.json"))]


def show(root: str) -> None:
    print(f"=== {root}")
    dirs = sorted(d for d in glob.glob(f"{K}/outputs/{root}/*") if os.path.isdir(d))
    if not dirs:
        print("  (no output)")
        return
    print(f"  {'cell':<34}" + "".join(f"{e.replace('test_', ''):>12}" for e in HEAD) + f"{'n':>4}")
    for d in dirs:
        r = reps(d)
        if not r:
            continue
        line = f"  {os.path.basename(d):<34}"
        for ep in HEAD:
            v = [x[ep] for x in r if ep in x]
            line += f"{np.mean(v):>12.4f}" if v else f"{'-':>12}"
        print(line + f"{len(r):>4}")
    print()


for root in ("as122", "ly93"):
    show(root)

print("=== yl120 yeast ladder (fixed 50,000 test split at every rung)")
out = []
for f in sorted(glob.glob(f"{K}/outputs/yl120/*.json")) + sorted(glob.glob(f"{K}/yl120*/*.json")):
    try:
        out.append((f, json.load(open(f))))
    except Exception:
        pass
if not out:
    for f in sorted(glob.glob(f"{K}/**/yl120*.json", recursive=True)):
        try:
            out.append((f, json.load(open(f))))
        except Exception:
            pass
if out:
    print(f"  {'n_train':>10}{'r_Gal':>9}{'r_Gly':>9}{'r_diff':>9}{'min':>8}")
    for f, j in sorted(out, key=lambda t: t[1].get("n_train", 0)):
        print(
            f"  {j.get('n_train', 0):>10,}{j.get('r_A', float('nan')):>9.4f}"
            f"{j.get('r_B', float('nan')):>9.4f}{j.get('r_diff', float('nan')):>9.4f}"
            f"{j.get('minutes', float('nan')):>8.0f}"
        )
else:
    print("  (no result json found)")
