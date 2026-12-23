"""Merge the big10M draws into one very large, deduplicated, UNLABELLED candidate pool.

WHY UNLABELLED, and why that is the whole point. Selection never reads an oracle label: the
uncertainty rule reads disagreement between students and the diversity rule reads their
embeddings. Students run at ~11,000 seq/s on an H100 and the oracle at ~300, so labelling a
100M pool would cost ~93 GPU-hours to produce labels that 99.7% of the rows would never use,
while scoring it with a four-member ensemble costs ~10. Only the selected 300k is ever sent
to the oracle, which is ~17 minutes. Sizing the reservoir by what INFERENCE costs rather
than by what LABELLING costs is what makes 100M+ reachable at all.

WHY DEDUPLICATE HERE. A duplicate is inference spent to select a row we already have, and
this project has shipped pools that were 15.4% exact duplicates without noticing. The six
draws are independent samples of the same six reservoirs, so they overlap by construction;
dedup happens once at build time rather than being rediscovered per arm.

STORAGE. 60M python strings is tens of gigabytes of object array and is not writable in one
piece. Sequences are packed to a (N, 200) uint8 matrix of 0-3 codes, which is both the form
the models want and small enough to memory-map, and the reservoir of origin is kept as a
uint8 code column so the realised composition of any selection can be read back.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

LUT = np.full(256, 255, np.uint8)
for _i, _c in enumerate("ACGT"):
    LUT[ord(_c)] = _i
    LUT[ord(_c.lower())] = _i


def pack(seqs, width: int = 200) -> np.ndarray:
    """(N, width) uint8 of 0-3; anything not ACGT becomes 255 and is dropped by the caller.

    A sequence of the WRONG LENGTH is refused rather than silently reshaped. ``[:width]``
    truncated a longer insert and kept it -- 240 bp of plasmid-context sequence would have
    entered the pool as its first 200 bases, scored normally and selected normally, with
    nothing in the artefact saying the row was cut. A short one is padded to N and then
    dropped by the caller's ACGT filter, which is a loud enough answer for that direction,
    but silence in both directions is what this project keeps getting burnt by.
    """
    s = [str(x) for x in seqs]
    bad = {len(x) for x in s} - {width}
    if bad:
        raise SystemExit(
            f"pool rows are not {width} bp: found lengths {sorted(bad)}. Truncating them "
            "here would put a cut sequence in the pool with no stamp saying so."
        )
    buf = "".join(s).encode("ascii")
    return LUT[np.frombuffer(buf, np.uint8)].reshape(len(s), width)


def hash_rows(X: np.ndarray) -> np.ndarray:
    """64-bit rolling hash per row. Dedup on hashes, not on 60M python strings."""
    h = np.zeros(len(X), np.uint64)
    mul = np.uint64(1099511628211)
    for c in range(X.shape[1]):
        h = (h ^ X[:, c].astype(np.uint64)) * mul
    return h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--skip_prefix",
        type=int,
        default=300_000,
        help="labelled seed rows at the head of each big pool, which are not candidates",
    )
    ap.add_argument("--max_rows", type=int, default=0, help="0 = take everything")
    ap.add_argument("--chunk", type=int, default=2_000_000)
    a = ap.parse_args()

    t0 = time.time()
    parts, srcs, seen = [], [], set()
    code_map: dict[str, int] = {}
    stats = []
    total_in = dup_in = bad = 0

    for path in a.inputs:
        z = np.load(path, allow_pickle=True)
        n = len(z["sequences"])
        src_col = z["source"] if "source" in z.files else None
        kept_here = 0
        for s in range(a.skip_prefix, n, a.chunk):
            e = min(s + a.chunk, n)
            raw = z["sequences"][s:e]
            X = pack(raw)
            ok = (X != 255).all(1)
            bad += int((~ok).sum())
            X = X[ok]
            h = hash_rows(X)
            # Dedup against everything already taken, in one pass per chunk.
            fresh = np.fromiter((x not in seen for x in h.tolist()), bool, len(h))
            dup_in += int((~fresh).sum())
            seen.update(h[fresh].tolist())
            X = X[fresh]
            if src_col is not None:
                sc = np.asarray(src_col[s:e], dtype=object)[ok][fresh]
                codes = np.empty(len(sc), np.uint8)
                for i, v in enumerate(sc):
                    v = str(v)
                    if v not in code_map:
                        code_map[v] = len(code_map)
                    codes[i] = code_map[v]
            else:
                codes = np.zeros(len(X), np.uint8)
            parts.append(X)
            srcs.append(codes)
            kept_here += len(X)
            total_in += e - s
            if a.max_rows and sum(len(p) for p in parts) >= a.max_rows:
                break
        stats.append({"file": Path(path).name, "offered": n - a.skip_prefix, "kept": kept_here})
        print(
            f"{Path(path).name}: offered {n - a.skip_prefix:,}  kept {kept_here:,}  "
            f"running total {sum(len(p) for p in parts):,}  ({time.time() - t0:.0f}s)",
            flush=True,
        )
        if a.max_rows and sum(len(p) for p in parts) >= a.max_rows:
            break

    X = np.concatenate(parts)
    S = np.concatenate(srcs)
    del parts, srcs
    if a.max_rows:
        X, S = X[: a.max_rows], S[: a.max_rows]
    inv = {v: k for k, v in code_map.items()}
    names = [inv[i] for i in range(len(inv))]
    counts = np.bincount(S, minlength=max(len(names), 1))
    print(f"\n{len(X):,} unique candidates from {total_in:,} offered")
    print(f"  {dup_in:,} exact duplicates dropped ({dup_in / max(total_in, 1):.2%})")
    print(f"  {bad:,} rows dropped for non-ACGT characters")
    for i, nm in enumerate(names):
        print(f"  {nm:<24} {counts[i]:>12,}  {counts[i] / len(X):.3%}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "n_candidates": int(len(X)),
        "n_offered": int(total_in),
        "duplicates_dropped": int(dup_in),
        "duplicate_fraction": dup_in / max(total_in, 1),
        "non_acgt_dropped": int(bad),
        "sources": names,
        "source_counts": {nm: int(counts[i]) for i, nm in enumerate(names)},
        "inputs": stats,
        "labelled": False,
        "note": "packed uint8 0-3, (N,200); unlabelled by design -- only the selection is",
        "build_seconds": time.time() - t0,
    }
    np.savez(a.out + ".tmp.npz", seq_codes=X, source_code=S, source_names=np.array(names))
    Path(a.out + ".tmp.npz").replace(a.out)
    json.dump(meta, open(a.out.replace(".npz", "") + "_meta.json", "w"), indent=1)
    print(f"\nwrote {a.out} in {time.time() - t0:.0f}s")
    print("DONE_RX192_BIGPOOL")


if __name__ == "__main__":
    main()
