"""w330: establish the REAL two-condition data ceiling, both organisms, from the files themselves.

Every number printed here is a count of rows that actually exist on disk, not a capacity
quoted from a build script. The question it answers: is the deployment setting the user
described -- several MILLION yeast sequences, each with TWO condition measurements, and
several hundred thousand to ~1M human -- reachable at all, or is the study capped below it?
"""

from __future__ import annotations

import hashlib
import os
import sys
import time

import numpy as np

K = "/grid/koo/home/christen/nov25_extra"
YD = f"{K}/yeast_deboer"
SNAP = f"{K}/w300/repo"


def hv(line: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(line, digest_size=8).digest(), "little")


def seq_hashes(path: str, col: int | None = None, sep: bytes = b"\t"):
    """64-bit hashes of every sequence in a file. col=None -> whole line is the sequence."""
    out = []
    n = 0
    with open(path, "rb") as fh:
        for line in fh:
            line = line.rstrip(b"\n")
            if not line:
                continue
            s = line if col is None else line.split(sep)[col]
            out.append(hv(s))
            n += 1
    return np.array(out, dtype=np.uint64), n


def tsv_stats(path: str):
    """rows, n columns, sequence-length range, and per-column finite/variance summary."""
    rows = 0
    ncol = set()
    lens = set()
    c1 = []
    c2 = []
    with open(path, "rb") as fh:
        for line in fh:
            line = line.rstrip(b"\n")
            if not line:
                continue
            p = line.split(b"\t")
            rows += 1
            ncol.add(len(p))
            lens.add(len(p[0]))
            if rows <= 200000 and len(p) >= 3:
                try:
                    c1.append(float(p[1]))
                    c2.append(float(p[2]))
                except ValueError:
                    pass
    a, b = np.array(c1), np.array(c2)
    return rows, sorted(ncol), (min(lens), max(lens), len(lens)), a, b


def main() -> None:
    t0 = time.time()
    print("=" * 78)
    print("PART 1  YEAST: how many sequences carry measurements in BOTH conditions")
    print("=" * 78)

    pairs = ["pair_GluGly.tsv", "pair_GluGal.tsv", "pair_GalGly.tsv", "pair_GalGly_full.tsv"]
    pair_rows = {}
    for p in pairs:
        f = f"{YD}/{p}"
        if not os.path.exists(f):
            print(f"  {p:28s} MISSING")
            continue
        rows, ncol, lens, a, b = tsv_stats(f)
        pair_rows[p] = rows
        print(
            f"  {p:28s} rows={rows:>10,}  cols={ncol}  seqlen {lens[0]}-{lens[1]} "
            f"({lens[2]} distinct)"
        )
        if a.size:
            print(
                f"      first 200k rows: col1 mean={a.mean():.3f} sd={a.std():.3f} "
                f"min={a.min():.3f} max={a.max():.3f} | "
                f"col2 mean={b.mean():.3f} sd={b.std():.3f} min={b.min():.3f} max={b.max():.3f} "
                f"| r(col1,col2)={np.corrcoef(a, b)[0, 1]:.4f}  var(diff)={np.var(a - b):.3f}"
            )
        sys.stdout.flush()

    print()
    print("  -- raw per-condition read files, and the TRUE intersections --")
    cond = {}
    for c in ["Glu", "Gly", "Gal"]:
        f = f"{YD}/{c}.seq"
        if not os.path.exists(f):
            print(f"  {c}.seq MISSING")
            continue
        h, n = seq_hashes(f)
        u = np.unique(h)
        cond[c] = u
        print(
            f"  {c}.seq  lines={n:>12,}  unique sequences={u.size:>12,}  ({time.time() - t0:.0f}s)"
        )
        sys.stdout.flush()

    def inter(x, y):
        return np.intersect1d(cond[x], cond[y], assume_unique=True).size

    if len(cond) == 3:
        gg = np.intersect1d(cond["Glu"], cond["Gly"], assume_unique=True)
        ga = np.intersect1d(cond["Gal"], cond["Gly"], assume_unique=True)
        gl = np.intersect1d(cond["Glu"], cond["Gal"], assume_unique=True)
        tri = np.intersect1d(gg, cond["Gal"], assume_unique=True)
        print()
        print(f"  TRUE ceiling Glu & Gly      = {gg.size:>12,}")
        print(f"  TRUE ceiling Gal & Gly      = {ga.size:>12,}")
        print(f"  TRUE ceiling Glu & Gal      = {gl.size:>12,}")
        print(f"  TRUE ceiling all THREE      = {tri.size:>12,}")
        print("  (a pair tsv smaller than its intersection means the tsv was CAPPED or FILTERED)")

    print()
    print("=" * 78)
    print("PART 2  the yeast corpora the live wave can actually point at")
    print("=" * 78)
    yc = f"{SNAP}/outputs/yeast_corpus"
    caches = {}
    for f in sorted(os.listdir(yc)):
        if not f.endswith(".npz"):
            continue
        z = np.load(f"{yc}/{f}", allow_pickle=True)
        desc = []
        for k in z.files:
            try:
                arr = z[k]
            except Exception as e:  # noqa: BLE001
                desc.append(f"{k}=<{type(e).__name__}>")
                continue
            desc.append(f"{k}{arr.shape}{arr.dtype.kind}")
        print(f"  {f:34s} {'  '.join(desc)}")
        for k in ("sequences", "seqs", "x", "X"):
            if k in z.files:
                caches[f] = (z, k)
                break
        sys.stdout.flush()

    # nestedness + validation disjointness, measured
    print()
    hashed = {}
    for f, (z, k) in caches.items():
        arr = z[k]
        flat = [bytes(str(s), "utf8") if not isinstance(s, bytes) else s for s in arr.ravel()[:]]
        hashed[f] = np.array([hv(s) for s in flat], dtype=np.uint64)
    val = [f for f in hashed if f.startswith("val_")]
    pool = [f for f in hashed if f.startswith("pair_")]
    for i in range(len(pool)):
        for j in range(len(pool)):
            a, b = pool[i], pool[j]
            if hashed[a].size >= hashed[b].size:
                continue
            na = hashed[a].size
            pref = int((hashed[a] == hashed[b][:na]).sum()) if hashed[b].size >= na else -1
            print(f"  nested? {a} is a prefix of {b}: {pref}/{na} rows match in order")
    for v in val:
        for p in pool:
            ov = np.intersect1d(np.unique(hashed[v]), np.unique(hashed[p])).size
            print(f"  val overlap: {v} vs {p}: {ov} of {hashed[v].size} val rows also in the pool")
    for f in sorted(hashed):
        u = np.unique(hashed[f]).size
        print(f"  duplicates: {f}: {hashed[f].size - u} duplicate rows of {hashed[f].size}")

    print()
    print("=" * 78)
    print("PART 3  HUMAN: which pools are genuinely TWO-condition (K562 + HepG2)")
    print("=" * 78)
    pm = f"{K}/pools_multicell"
    for f in sorted(os.listdir(pm)):
        full = f"{pm}/{f}"
        if os.path.isdir(full):
            inner = [x for x in sorted(os.listdir(full)) if x.endswith(".npz")]
            print(f"  [dir] {f}: {len(inner)} npz -> {inner[:4]}")
            continue
        if not f.endswith(".npz"):
            continue
        z = np.load(full, allow_pickle=True)
        parts = []
        for k in z.files:
            arr = z[k]
            if arr.dtype.kind in "fiu" and arr.size > 10:
                finite = np.isfinite(arr.astype("float64")).mean() if arr.dtype.kind == "f" else 1.0
                parts.append(f"{k}{arr.shape} finite={finite:.3f}")
            else:
                parts.append(f"{k}{arr.shape}{arr.dtype.kind}")
        lab = [k for k in z.files if "label" in k.lower()]
        two = len(lab) >= 2
        print(f"  {f:46s} TWO-CONDITION={two}  labels={lab}")
        print(f"      {'  '.join(parts)}")
        sys.stdout.flush()

    print()
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
