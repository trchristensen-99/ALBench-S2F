"""Build the yeast training corpora and validation set, from measured data, on CPU.

WHY THIS EXISTS. The yeast plan is organised around base corpora of 600k and 6M sequences.
What the repo had was five 30k pools -- a smoke test, not a base -- and the only documented
route to a bigger one was to generate sequences and label them with the DREAM-RNN oracle,
which needs a GPU and, at 600k, a long one. That is the right route for a *generated*
reservoir, whose sequences do not exist until you make them. It is the wrong route for the
`random` reservoir, which is the study's base and its control: 6.7 million random promoters
with real measurements are already on disk. Labelling them with a model that was trained to
predict those very measurements adds a 0.96-correlated approximation where the ground truth
was free.

So this builds the base corpus from the measurements, stamped `dream_measured`, and the
generated reservoirs keep going through scripts/build_pool.py. Two label spaces coexist on
purpose; both are stamped, and albench/yeast/data.py refuses anything that is neither.

WHAT IT GUARANTEES, and asserts rather than assumes:

* **Nested.** Sizes are prefixes of one another, so a size comparison varies only the amount
  of data. The human study did not do this and paid for a re-run.
* **Disjoint from validation and from the eval panel.** Checked by sequence, after the
  150 bp normalisation -- two rows whose random regions differ only outside the 80 bp window
  are the same input to a student, and checking the raw strings would miss that.
* **Deduplicated.** The de Boer and DREAM files contain repeated sequences; a corpus that is
  34% duplicates has been shipped in this repo before and it ran fine.

    python scripts/yeast/build_yeast_corpus.py --what val
    python scripts/yeast/build_yeast_corpus.py --what pool --sizes 30000,100000,600000
    python scripts/yeast/build_yeast_corpus.py --what pair --pair-file .../pair_GluGly.tsv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from albench.paths import resolve  # noqa: E402
from albench.yeast.encoding import dream_window  # noqa: E402

LABEL_ID = "dream_measured"


def read_rows(path: Path, limit: int | None = None, n_vals: int = 1):
    """`sequence<TAB>v1[<TAB>v2...]` rows. Returns (sequences, values (N, n_vals))."""
    seqs, vals = [], []
    with open(path) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 1 + n_vals or not p[0]:
                continue
            try:
                v = [float(x) for x in p[1 : 1 + n_vals]]
            except ValueError:
                continue
            seqs.append(p[0].strip().upper())
            vals.append(v)
            if limit and len(seqs) >= limit:
                break
    return seqs, np.asarray(vals, np.float32)


def normalise(seqs: list[str]) -> list[str]:
    """The 150 bp window. Identity is decided here, not on the raw row."""
    return dream_window(seqs)


def dedup_and_exclude(seqs, vals, exclude: set[str], rng, shuffle: bool):
    """Drop duplicates and anything in ``exclude``; optionally shuffle first."""
    order = rng.permutation(len(seqs)) if shuffle else np.arange(len(seqs))
    seen: set[str] = set()
    keep = []
    for i in order:
        s = seqs[i]
        if s in seen or s in exclude:
            continue
        seen.add(s)
        keep.append(int(i))
    idx = np.asarray(keep, np.int64)
    return [seqs[i] for i in idx], vals[idx]


def write(path: Path, seqs, vals, *, source: str, extra: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    y = vals if vals.shape[1] > 1 else vals[:, 0]
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        sequences=np.array(seqs, dtype=object),
        oracle_labels=y.astype(np.float32),
        label_id=LABEL_ID,
        oracle_id=LABEL_ID,  # the key the human pool reader looks for
        task="yeast",
        source=source,
        schema="yeast_corpus_v1",
        provenance=json.dumps(extra, default=str),
    )
    tmp.replace(path)
    print(
        f"wrote {path}  n={len(seqs):,} cols={y.ndim if y.ndim == 1 else y.shape[1]} "
        f"label mean {float(np.mean(y)):.3f} sd {float(np.std(y)):.3f}"
    )


def held_out_sequences() -> set[str]:
    """Everything a corpus must not contain: the eval panel and the validation rows."""
    out: set[str] = set()
    z = np.load(resolve("yeast_eval_classes"), allow_pickle=True)
    out.update(normalise([str(s) for s in z["sequences"]]))
    vc = resolve("yeast_val_cache", required=False)
    if vc and Path(vc).exists():
        zv = np.load(vc, allow_pickle=True)
        out.update(str(s) for s in zv["sequences"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--what", choices=["val", "pool", "pair"], required=True)
    ap.add_argument("--out-dir", default=str(REPO / "outputs/yeast_corpus"))
    ap.add_argument("--name", default=None, help="corpus name (default: random / pair_GluGly)")
    ap.add_argument("--sizes", default="30000,100000,300000,600000")
    ap.add_argument("--val-size", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pair-file", default=None)
    ap.add_argument(
        "--read-limit",
        type=int,
        default=0,
        help="stop reading the source after this many rows (0 = all). The DREAM and de Boer "
        "files are shuffled, so a prefix is an unbiased sample and this is a time knob, not "
        "a bias knob.",
    )
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out_dir = Path(a.out_dir)
    limit = a.read_limit or None

    if a.what == "val":
        src = Path(resolve("yeast_val_raw"))
        seqs, vals = read_rows(src, limit)
        seqs = normalise(seqs)
        panel = set(
            normalise(
                [
                    str(s)
                    for s in np.load(resolve("yeast_eval_classes"), allow_pickle=True)["sequences"]
                ]
            )
        )
        seqs, vals = dedup_and_exclude(seqs, vals, panel, rng, shuffle=True)
        n = min(a.val_size, len(seqs))
        write(
            out_dir / f"val_dream{n // 1000}k.npz",
            seqs[:n],
            vals[:n],
            source=str(src),
            extra={
                "what": "yeast validation set",
                "from": str(src),
                "seed": a.seed,
                "excluded_eval_panel": len(panel),
                "deduplicated": True,
                "labels": "measured MAUDE/FACS expression, DREAM 2022 val split",
            },
        )
        return 0

    if a.what == "pair":
        pf = Path(a.pair_file or (Path(resolve("yeast_deboer_conditions")) / "pair_GluGly.tsv"))
        seqs, vals = read_rows(pf, limit, n_vals=2)
        seqs = normalise(seqs)
        seqs, vals = dedup_and_exclude(seqs, vals, held_out_sequences(), rng, shuffle=True)
        name = a.name or pf.stem
        sizes = [int(s) for s in a.sizes.split(",") if int(s) <= len(seqs)]
        for D in sizes:
            write(
                out_dir / f"{name}_d{D}.npz",
                seqs[:D],
                vals[:D],
                source=str(pf),
                extra={
                    "what": "two-condition yeast corpus (glucose, glycerol)",
                    "from": str(pf),
                    "accession": "GEO GSE104878 (de Boer et al. 2020), inner join of two carbon sources",
                    "columns": ["condition_A", "condition_B"],
                    "seed": a.seed,
                    "nested": True,
                },
            )
        print(f"largest available: {len(seqs):,} unique rows")
        return 0

    src = Path(resolve("yeast_train"))
    seqs, vals = read_rows(src, limit)
    seqs = normalise(seqs)
    seqs, vals = dedup_and_exclude(seqs, vals, held_out_sequences(), rng, shuffle=True)
    name = a.name or "random"
    sizes = sorted(int(s) for s in a.sizes.split(","))
    too_big = [D for D in sizes if D > len(seqs)]
    if too_big:
        print(f"  skipping {too_big}: only {len(seqs):,} unique usable rows")
    sizes = [D for D in sizes if D <= len(seqs)]
    written = []
    for D in sizes:
        p = out_dir / f"{name}_d{D}.npz"
        write(
            p,
            seqs[:D],
            vals[:D],
            source=str(src),
            extra={
                "what": "yeast base corpus: measured random promoters",
                "from": str(src),
                "accession": "Zenodo 10633252 (DREAM 2022), train.txt",
                "seed": a.seed,
                "nested": True,
                "labels": "measured MAUDE/FACS expression -- no oracle in the loop",
            },
        )
        written.append(p)
    # Nestedness is the property this script exists to guarantee, so measure it rather
    # than trusting that slicing one list cannot go wrong.
    for small, big in zip(written, written[1:]):
        zs = np.load(small, allow_pickle=True)
        zb = np.load(big, allow_pickle=True)
        ns = len(zs["sequences"])
        assert [str(x) for x in zs["sequences"]] == [str(x) for x in zb["sequences"][:ns]], (
            f"{small.name} is not a prefix of {big.name}"
        )
        assert np.allclose(zs["oracle_labels"], zb["oracle_labels"][:ns])
    if written:
        print(f"nestedness verified across {len(written)} sizes")
    print(f"largest available: {len(seqs):,} unique rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
