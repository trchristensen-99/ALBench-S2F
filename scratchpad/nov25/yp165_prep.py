"""Freeze the two candidate yeast condition pairs into one npz each, so every arm reads the
same bytes.

The pairs are stored very differently -- de Boer ships one row per sequence with BOTH
conditions on it, Vaishnav ships two separate experiments that share no training sequence --
and the comparison is only honest if the thing that differs between them is the biology, not
the split. So the split is made once, here, and the training script never touches a raw file.

Three things this is careful about.

*The de Boer test split is the yl151 split.* Same file, same permutation seed, same first
50,000 rows. The scratch-CNN numbers in outputs/yl151 are then a directly readable baseline
for the DREAM-RNN numbers, rather than a different model on a different test set.

*Vaishnav evaluation is an INNER JOIN.* The difference between complex and defined media only
exists for a sequence measured in both, and only the two Native files and the two Random test
files overlap at all. Those intersections are the only place pair (b) can be scored on a
contrast, so they are built explicitly and their size is recorded.

*Evaluation sequences are removed from training.* The Vaishnav training files are large enough
that an eval sequence appearing in one of them would be invisible, and it would inflate
exactly the arm that matters.

Sequences are stored as uint8 codes (0..3 = ACGT, 4 = pad/other) rather than one-hot: 112
bytes a sequence instead of 448 floats, and the one-hot is built on the GPU per batch.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

WIDTH = 112  # yeast_ladder's width; covers 110 bp inserts plus the few longer ones
CODE = np.full(256, 4, np.uint8)
for _i, _c in enumerate("ACGT"):
    CODE[ord(_c)] = _i
    CODE[ord(_c.lower())] = _i


def encode(seqs: list[str], width: int = WIDTH) -> np.ndarray:
    """ACGT -> 0..3, everything else and the right-hand pad -> 4."""
    out = np.full((len(seqs), width), 4, np.uint8)
    for i, s in enumerate(seqs):
        b = np.frombuffer(s[:width].encode("ascii", "replace"), np.uint8)
        out[i, : len(b)] = CODE[b]
    return out


# ---------------------------------------------------------------- de Boer


def prep_deboer(pair_file: Path, n_train: int, n_test: int, seed: int, out: Path) -> dict:
    seqs: list[str] = []
    a: list[float] = []
    b: list[float] = []
    with open(pair_file) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            try:
                va, vb = float(p[1]), float(p[2])
            except ValueError:
                continue
            seqs.append(p[0])
            a.append(va)
            b.append(vb)
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(seqs))
    te = idx[:n_test]
    tr = idx[n_test : n_test + n_train]
    if len(tr) < n_train:
        print(f"prep: only {len(tr):,} training rows available, asked {n_train:,}", flush=True)

    def take(ix):
        return encode([seqs[i] for i in ix]), a[ix], b[ix]

    xtr, atr, btr = take(tr)
    xte, ate, bte = take(te)
    np.savez_compressed(
        out,
        train_seq=xtr,
        train_a=atr,
        train_b=btr,
        test_seq=xte,
        test_a=ate,
        test_b=bte,
        width=np.int32(WIDTH),
    )
    return {
        "source": str(pair_file),
        "rows_in_file": len(seqs),
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "test": contrast_descriptives(ate, bte),
    }


# ---------------------------------------------------------------- Vaishnav


def read_two_col(path: Path) -> dict[str, float]:
    """`sequence<TAB>value`, no header. Later rows win; there are no duplicates in practice."""
    d: dict[str, float] = {}
    with open(path) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 2:
                continue
            try:
                d[p[0]] = float(p[1])
            except ValueError:
                continue
    return d


def read_native_csv(path: Path) -> dict[str, float]:
    """The published scatter-plot files: index, sequence, Measured Expression, Predicted."""
    d: dict[str, float] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            s = row.get("sequence")
            v = row.get("Measured Expression")
            if not s or v in (None, ""):
                continue
            try:
                d[s] = float(v)
            except ValueError:
                continue
    return d


def read_random_defined_csv(path: Path) -> dict[str, float]:
    """The defined-media random test set: a wide table whose first column is the sequence and
    whose measured value is meanEL."""
    d: dict[str, float] = {}
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        header = next(rd)
        # The first column is unnamed in the file; the sequence is also repeated as seq110.
        try:
            col_seq = header.index("seq110")
        except ValueError:
            col_seq = 0
        col_val = header.index("meanEL")
        for row in rd:
            if len(row) <= max(col_seq, col_val):
                continue
            s = row[col_seq] or row[0]
            try:
                d[s] = float(row[col_val])
            except ValueError:
                continue
    return d


def contrast_descriptives(ya: np.ndarray, yb: np.ndarray) -> dict:
    """How much of the contrast is condition-specific rather than a difference of scale.

    Two experiments run on different plates do not share a calibration, so part of A - B is a
    global affine function of the level and is recoverable by any model that predicts the
    level well. Regressing the difference on the mean level and reporting the residual
    variance separates the part a model could get for free from the part that needs the
    biology; the former is not contrast the main study can use.
    """
    lvl = (ya + yb) / 2.0
    d = ya - yb
    out = {
        "var_a": float(np.var(ya)),
        "var_b": float(np.var(yb)),
        "var_diff": float(np.var(d)),
        "r_ab": float(np.corrcoef(ya, yb)[0, 1]),
        "mean_diff": float(np.mean(d)),
        "sd_ratio_b_over_a": float(np.std(yb) / np.std(ya)) if np.std(ya) > 0 else float("nan"),
    }
    if np.var(lvl) > 0:
        slope = float(np.cov(d, lvl, bias=True)[0, 1] / np.var(lvl))
        resid = d - slope * (lvl - lvl.mean()) - d.mean()
        out["diff_on_level_slope"] = slope
        out["var_diff_resid_on_level"] = float(np.var(resid))
        out["frac_diff_var_from_level"] = 1.0 - float(np.var(resid)) / out["var_diff"]
    return out


def join(da: dict[str, float], db: dict[str, float]):
    keys = sorted(set(da) & set(db))
    return (
        keys,
        np.asarray([da[k] for k in keys], np.float32),
        np.asarray([db[k] for k in keys], np.float32),
    )


def reservoir(path: Path, k: int, seed: int, exclude: set[str]):
    """One pass, uniform sample of k rows, skipping sequences held out for evaluation."""
    rng = np.random.default_rng(seed)
    seqs: list[str] = [""] * k
    vals = np.zeros(k, np.float32)
    seen = 0
    dropped = 0
    with open(path) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 2:
                continue
            try:
                v = float(p[1])
            except ValueError:
                continue
            if p[0] in exclude:
                dropped += 1
                continue
            if seen < k:
                seqs[seen] = p[0]
                vals[seen] = v
            else:
                j = int(rng.integers(0, seen + 1))
                if j < k:
                    seqs[j] = p[0]
                    vals[j] = v
            seen += 1
    if seen < k:
        seqs = seqs[:seen]
        vals = vals[:seen]
    return seqs, vals, seen, dropped


def prep_vaishnav(root: Path, n_train: int, n_test: int, seed: int, out: Path) -> dict:
    nat_a = read_native_csv(root / "Native_complex.csv")
    nat_b = read_native_csv(root / "Native_defined.csv")
    nat_keys, nat_ya, nat_yb = join(nat_a, nat_b)

    rnd_a = read_two_col(root / "Random_testdata_complex_media.txt")
    rnd_b = read_random_defined_csv(root / "Random_testdata_defined_media.csv")
    rnd_keys, rnd_ya, rnd_yb = join(rnd_a, rnd_b)

    print(
        f"prep: native complex={len(nat_a):,} defined={len(nat_b):,} shared={len(nat_keys):,}; "
        f"random complex={len(rnd_a):,} defined={len(rnd_b):,} shared={len(rnd_keys):,}",
        flush=True,
    )
    if not nat_keys and not rnd_keys:
        print("prep: the two conditions share no evaluation sequence at all", file=sys.stderr)
        return {"error": "no shared evaluation sequences"}

    exclude = set(nat_keys) | set(rnd_keys) | set(nat_a) | set(nat_b) | set(rnd_a) | set(rnd_b)
    need = n_train + n_test
    sa, va, seen_a, drop_a = reservoir(
        root / "complex_media_training_data_Glu.txt", need, seed, exclude
    )
    sb, vb, seen_b, drop_b = reservoir(
        root / "defined_media_training_data_SC_Ura.txt", need, seed + 1, exclude
    )
    print(
        f"prep: complex rows={seen_a:,} (dropped {drop_a:,} eval); defined rows={seen_b:,} "
        f"(dropped {drop_b:,} eval)",
        flush=True,
    )

    # Overlap between the two TRAINING samples: the brief says there is none, and a joint
    # 2-output model is only impossible if that is true, so it is measured rather than assumed.
    shared_train = len(set(sa) & set(sb))

    xa, xb = encode(sa), encode(sb)
    np.savez_compressed(
        out,
        a_train_seq=xa[:n_train],
        a_train_y=va[:n_train],
        a_test_seq=xa[n_train:],
        a_test_y=va[n_train:],
        b_train_seq=xb[:n_train],
        b_train_y=vb[:n_train],
        b_test_seq=xb[n_train:],
        b_test_y=vb[n_train:],
        nat_seq=encode(nat_keys),
        nat_a=nat_ya,
        nat_b=nat_yb,
        rnd_seq=encode(rnd_keys),
        rnd_a=rnd_ya,
        rnd_b=rnd_yb,
        width=np.int32(WIDTH),
    )
    info = {
        "source": str(root),
        "n_train_per_condition": int(min(n_train, len(sa), len(sb))),
        "rows_complex": seen_a,
        "rows_defined": seen_b,
        "train_sample_overlap": shared_train,
        "n_native_shared": len(nat_keys),
        "n_random_shared": len(rnd_keys),
    }
    for tag, ya, yb in (("native", nat_ya, nat_yb), ("random", rnd_ya, rnd_yb)):
        if len(ya) >= 8:
            info[tag] = contrast_descriptives(ya, yb)
    return info


def prep_vaishnav_paired(root: Path, n_train: int, n_test: int, seed: int, out: Path) -> dict:
    """Join the two Vaishnav training files on sequence and keep the rows measured in both.

    The brief states the two sets share no sequence, so only separate models differenced at
    evaluation are possible. A sample of 320,000 rows from each already contradicts that -- it
    contained 1,501 sequences in common, which at those sampling rates implies millions -- so
    the join is done exactly rather than argued about. If it really is empty this returns
    n_pairs = 0 and the disjoint plan stands unchanged; if it is not, pair (b) gets the same
    paired multi-task arm pair (a) gets, and a contrast test set far larger than the 1,748
    sequences the published evaluation files share.
    """
    nat_a = read_native_csv(root / "Native_complex.csv")
    nat_b = read_native_csv(root / "Native_defined.csv")
    nat_keys, nat_ya, nat_yb = join(nat_a, nat_b)
    rnd_a = read_two_col(root / "Random_testdata_complex_media.txt")
    rnd_b = read_random_defined_csv(root / "Random_testdata_defined_media.csv")
    rnd_keys, rnd_ya, rnd_yb = join(rnd_a, rnd_b)
    held = set(nat_keys) | set(rnd_keys) | set(nat_a) | set(nat_b) | set(rnd_a) | set(rnd_b)

    lut: dict[str, float] = {}
    with open(root / "complex_media_training_data_Glu.txt") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 2:
                continue
            try:
                lut[p[0]] = float(p[1])
            except ValueError:
                continue
    print(f"prep: complex table {len(lut):,} distinct sequences", flush=True)

    seqs: list[str] = []
    va: list[float] = []
    vb: list[float] = []
    seen_b = 0
    dropped = 0
    with open(root / "defined_media_training_data_SC_Ura.txt") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 2:
                continue
            try:
                v = float(p[1])
            except ValueError:
                continue
            seen_b += 1
            x = lut.get(p[0])
            if x is None:
                continue
            if p[0] in held:
                dropped += 1
                continue
            seqs.append(p[0])
            va.append(x)
            vb.append(v)
    print(
        f"prep: defined rows {seen_b:,}; paired {len(seqs):,} (dropped {dropped:,} eval)",
        flush=True,
    )
    info = {
        "source": str(root),
        "distinct_complex": len(lut),
        "rows_defined": seen_b,
        "n_pairs": len(seqs),
        "n_native_shared": len(nat_keys),
        "n_random_shared": len(rnd_keys),
    }
    if len(seqs) < n_test + 1000:
        info["error"] = "too few paired rows to build a paired training set"
        print("prep: " + info["error"], flush=True)
        return info

    a = np.asarray(va, np.float32)
    b = np.asarray(vb, np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(seqs))
    te = idx[:n_test]
    tr = idx[n_test : n_test + n_train]

    def take(ix):
        return encode([seqs[i] for i in ix]), a[ix], b[ix]

    xtr, atr, btr = take(tr)
    xte, ate, bte = take(te)
    np.savez_compressed(
        out,
        train_seq=xtr,
        train_a=atr,
        train_b=btr,
        test_seq=xte,
        test_a=ate,
        test_b=bte,
        nat_seq=encode(nat_keys),
        nat_a=nat_ya,
        nat_b=nat_yb,
        rnd_seq=encode(rnd_keys),
        rnd_a=rnd_ya,
        rnd_b=rnd_yb,
        width=np.int32(WIDTH),
    )
    info["n_train"] = int(len(tr))
    info["n_test"] = int(len(te))
    info["test"] = contrast_descriptives(ate, bte)
    info["native"] = contrast_descriptives(nat_ya, nat_yb)
    info["random"] = contrast_descriptives(rnd_ya, rnd_yb)
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("deboer")
    d.add_argument("--pair-file", required=True)
    d.add_argument("--n-train", type=int, default=300_000)
    d.add_argument("--n-test", type=int, default=50_000)
    v = sub.add_parser("vaishnav")
    v.add_argument("--root", required=True)
    v.add_argument("--n-train", type=int, default=300_000)
    v.add_argument("--n-test", type=int, default=20_000)
    vp = sub.add_parser("vaishnav-paired")
    vp.add_argument("--root", required=True)
    vp.add_argument("--n-train", type=int, default=300_000)
    vp.add_argument("--n-test", type=int, default=50_000)
    for p in (d, v, vp):
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.cmd == "deboer":
        info = prep_deboer(Path(a.pair_file), a.n_train, a.n_test, a.seed, out)
    elif a.cmd == "vaishnav-paired":
        info = prep_vaishnav_paired(Path(a.root), a.n_train, a.n_test, a.seed, out)
    else:
        info = prep_vaishnav(Path(a.root), a.n_train, a.n_test, a.seed, out)
    Path(str(out) + ".json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
