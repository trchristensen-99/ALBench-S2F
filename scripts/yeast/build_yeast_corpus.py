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

TWO LABEL SPACES, TWO STAMPS. The single-condition corpora come from the DREAM 2022 Zenodo
release and are stamped `dream_measured`; the glucose/glycerol pair comes from de Boer et al.
2020, GEO GSE104878, and is stamped `deboer_measured`. Until 2026-12-24 both carried
`dream_measured`, which named the wrong experiment on the corpus the study is built around.
Stamps are load-bearing here -- they are what a later reader uses to decide whether two
corpora are comparable at all -- so the stamp follows the source file, not the script.

`--what pair` ALSO WRITES ITS OWN VALIDATION SET, and that is not a convenience. There was no
two-condition validation set, so the documented architecture-search command trained on one
label space and selected on another: the search optimised single-condition models and could
not select on the contrast objective at all. The pair validation rows are carved from the
TAIL of the shuffled, deduplicated pool and the corpora from the head, so disjointness is a
property of the construction rather than a thing to hope for -- and it is then measured
anyway, exactly and one substitution out, by scripts/yeast/audit_split.py.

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
from albench.yeast.encoding import dream_window, variable_region  # noqa: E402
from albench.yeast.standard import CONDITIONS  # noqa: E402

#: Measured DREAM 2022 rows (Zenodo 10633252): the single-condition corpora and validation.
DREAM_LABEL_ID = "dream_measured"
#: Measured de Boer 2020 rows (GEO GSE104878): the two-condition glucose/glycerol corpora.
DEBOER_LABEL_ID = "deboer_measured"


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


def write(path: Path, seqs, vals, *, source: str, label_id: str, extra: dict) -> None:
    """Write one corpus or validation file, stamped with the experiment that measured it.

    ``label_id`` is not a formality. ``albench/yeast/data.py`` refuses a file whose stamp is
    not a current yeast label space, and a later reader uses the stamp to decide whether two
    corpora are comparable. A DREAM corpus and a de Boer corpus are different experiments on
    different libraries, so they carry different stamps even though both are measurements.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    y = vals if vals.shape[1] > 1 else vals[:, 0]
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        sequences=np.array(seqs, dtype=object),
        oracle_labels=y.astype(np.float32),
        label_id=label_id,
        oracle_id=label_id,  # the key the human pool reader looks for
        task="yeast",
        source=source,
        schema="yeast_corpus_v1",
        provenance=json.dumps(extra, default=str),
    )
    tmp.replace(path)
    cols = 1 if y.ndim == 1 else y.shape[1]
    desc = (
        f"mean {float(np.mean(y)):.3f} sd {float(np.std(y)):.3f}"
        if cols == 1
        else " ".join(
            f"{CONDITIONS[j]} mean {float(np.mean(y[:, j])):.3f} sd {float(np.std(y[:, j])):.3f}"
            for j in range(cols)
        )
        + f"  var(diff) {float(np.var(y[:, 0] - y[:, 1])):.4f}"
    )
    print(f"wrote {path}  n={len(seqs):,} cols={cols} stamp={label_id} {desc}")


def held_out_sequences(skip: tuple[str, ...] = ()) -> set[str]:
    """Everything a corpus must not contain: the eval panel and every validation set.

    BOTH validation sets, not just the DREAM one. A two-condition run that trains on rows
    the single-condition validation set also holds is still training on its validation data
    if anyone pretrains across the two -- and the pretrain-then-finetune route is exactly
    what the single-condition corpora are kept for.

    ``skip`` names assets to leave out, which is how the pair build stays reproducible: it
    rebuilds its own validation set, so excluding the previous one would change the length
    of the shuffled pool, change the permutation, and silently produce a different split on
    every run.
    """
    out: set[str] = set()
    z = np.load(resolve("yeast_eval_classes"), allow_pickle=True)
    out.update(normalise([str(s) for s in z["sequences"]]))
    for key in ("yeast_val_cache", "yeast_pair_val_cache"):
        if key in skip:
            continue
        vc = resolve(key, required=False)
        if vc and Path(vc).exists():
            zv = np.load(vc, allow_pickle=True)
            out.update(str(s) for s in zv["sequences"])
    return out


def _assert_nested(written: list[Path]) -> None:
    """Every size is a prefix of the next -- measured, not trusted.

    This is the property the script exists to guarantee, and slicing one list is exactly the
    kind of thing that cannot go wrong until it does. The human study did not check it and
    paid for a re-run.
    """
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


def _neighbours(v: str):
    """Every one-substitution neighbour of a variable region."""
    for i, c in enumerate(v):
        for b in "ACGT":
            if b != c:
                yield v[:i] + b + v[i + 1 :]


def drop_near_duplicates(cand_seqs, cand_vals, pool_seqs, want: int):
    """Keep the first ``want`` candidate rows that are not within ONE substitution of the pool.

    Carving the validation rows off the tail of the shuffled pool guarantees they are not IN
    the corpus. It does not guarantee they are not one base from something in it, and in this
    library they sometimes are: of a 20,000-row tail carve, 3 rows had a one-substitution
    neighbour in the remaining 993,124. These are not a random-sequence coincidence -- an
    80-mer has 4^80 neighbours, so chance collisions at this scale are nil -- they are real
    near-duplicates in the de Boer library, the same oligo with a synthesis or sequencing
    difference. A student that has seen one has half memorised the validation row.

    They are dropped from the VALIDATION side, never from the pool, so the corpora stay
    byte-identical prefixes of the same shuffled order and every number measured on them
    stays comparable. The dropped rows end up in neither file.
    """
    pv = set(variable_region(pool_seqs))
    keep_s, keep_v, dropped = [], [], 0
    for i, v in enumerate(variable_region(cand_seqs)):
        if len(keep_s) >= want:
            break
        if any(nb in pv for nb in _neighbours(v)):
            dropped += 1
            continue
        keep_s.append(cand_seqs[i])
        keep_v.append(cand_vals[i])
    print(
        f"  validation carve: kept {len(keep_s):,} of {len(cand_seqs):,} candidates, "
        f"dropped {dropped:,} within one substitution of the training pool"
    )
    if len(keep_s) < want:
        raise SystemExit(
            f"only {len(keep_s):,} clean validation candidates for a requested {want:,}; "
            f"widen the candidate block (--val-margin)."
        )
    return keep_s, np.asarray(keep_v, np.float32)


def assert_disjoint(val_seqs: list[str], corpus_seqs: list[str], label: str) -> None:
    """Zero exact AND zero one-substitution overlap, measured rather than assumed.

    Exact overlap is the easy half and the construction already excludes it. The half the
    construction does not cover is NEAR-duplication, and in this dataset it has a specific
    source: the eval panel's 46,641 SNV rows are ref/alt pairs differing in ONE base, so an
    exact-match test is defeated by exactly the sequences the SNV class exists to measure.
    This enumerates all 240 single-substitution neighbours of every validation row and looks
    each one up. Exact, not approximate, and the only distance that matters for a set built
    by substitution. Two silent overlaps have already cost this project a re-run.
    """
    cv = set(variable_region(corpus_seqs))
    cw = set(dream_window(corpus_seqs))
    vv = variable_region(val_seqs)
    vw = dream_window(val_seqs)
    exact = sum(w in cw for w in vw)
    near = sum(1 for v, w in zip(vv, vw) if w not in cw and any(nb in cv for nb in _neighbours(v)))
    print(
        f"  disjointness vs {label}: exact {exact}, one-substitution {near} "
        f"(of {len(vw):,} validation rows, 240 neighbours each)"
    )
    if exact or near:
        raise SystemExit(
            f"validation set overlaps {label}: {exact} exact and {near} one-substitution. "
            f"A student that has seen a sequence one base from a validation row has half "
            f"memorised the thing the row measures. Rebuild, do not ship."
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--what", choices=["val", "pool", "pair"], required=True)
    ap.add_argument("--out-dir", default=str(REPO / "outputs/yeast_corpus"))
    ap.add_argument("--name", default=None, help="corpus name (default: random / pair_GluGly)")
    ap.add_argument("--sizes", default="30000,100000,300000,600000")
    ap.add_argument("--val-size", type=int, default=20000)
    ap.add_argument(
        "--val-margin",
        type=int,
        default=2000,
        help="extra rows cut into the validation candidate block (--what pair), so rows "
        "within one substitution of the training pool can be dropped and still leave a full "
        "validation set. Measured need on pair_GluGly: 4 dropped from a 22,000-row block.",
    )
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
            label_id=DREAM_LABEL_ID,
            extra={
                "what": "yeast SINGLE-CONDITION validation set (DREAM 2022 glucose)",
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
        seqs, vals = dedup_and_exclude(
            seqs, vals, held_out_sequences(skip=("yeast_pair_val_cache",)), rng, shuffle=True
        )
        name = a.name or pf.stem
        # The validation rows come off the TAIL and the corpora off the head of the same
        # shuffled, deduplicated list, so no corpus can contain a validation row however
        # large it is -- EXACT disjointness is a property of the slicing, not a thing to
        # check afterwards and hope for. Near-duplication is not, so the tail is cut a
        # little wider than the validation set needs and the rows within one substitution of
        # the pool are dropped from it (drop_near_duplicates). Everything is then measured
        # anyway (assert_disjoint): the construction is the argument, the audit is the
        # evidence, and this project has twice shipped a split where only the first existed.
        n_val = min(a.val_size, max(0, len(seqs) // 10))
        n_cand = min(len(seqs), n_val + a.val_margin)
        cut = len(seqs) - n_cand
        pool_s, pool_v = seqs[:cut], vals[:cut]
        val_s, val_v = drop_near_duplicates(seqs[cut:], vals[cut:], pool_s, n_val)
        accession = (
            "GEO GSE104878 (de Boer et al., Nat Biotechnol 38:56-65, 2020); inner join on "
            "sequence of two carbon-source files"
        )
        sizes = sorted(int(s) for s in a.sizes.split(","))
        too_big = [D for D in sizes if D > len(pool_s)]
        if too_big:
            print(f"  skipping {too_big}: only {len(pool_s):,} usable rows after the val carve")
        sizes = [D for D in sizes if D <= len(pool_s)]
        written = []
        for D in sizes:
            p = out_dir / f"{name}_d{D}.npz"
            write(
                p,
                pool_s[:D],
                pool_v[:D],
                source=str(pf),
                label_id=DEBOER_LABEL_ID,
                extra={
                    "what": f"two-condition yeast corpus ({', '.join(CONDITIONS)})",
                    "from": str(pf),
                    "accession": accession,
                    "columns": list(CONDITIONS),
                    "seed": a.seed,
                    "nested": True,
                    "val_rows_reserved": n_cand,
                    "labels": "measured expression -- no oracle in the loop",
                },
            )
            written.append(p)
        _assert_nested(written)
        if n_val:
            # Measured BEFORE the file is written, against the WHOLE remaining pool rather
            # than just the corpora written here: every corpus at every size is a prefix of
            # it, so this is the stronger statement and it stays true for a size nobody has
            # built yet. A split that leaks should not reach disk at all.
            assert_disjoint(val_s, pool_s, "the whole remaining pair pool (every corpus size)")
            vp = out_dir / f"val_{name.replace('pair_', '').lower()}{len(val_s) // 1000}k.npz"
            write(
                vp,
                val_s,
                val_v,
                source=str(pf),
                label_id=DEBOER_LABEL_ID,
                extra={
                    "what": (
                        f"two-condition yeast VALIDATION set ({', '.join(CONDITIONS)}); the "
                        "set the architecture search selects on for the default corpus"
                    ),
                    "from": str(pf),
                    "accession": accession,
                    "columns": list(CONDITIONS),
                    "seed": a.seed,
                    "carved_from": (
                        f"the last {n_cand:,} rows of the shuffled deduplicated pool, with "
                        "rows within one substitution of the pool dropped"
                    ),
                    "disjoint_from": "every pair corpus at every size, the eval panel, "
                    "and the DREAM validation set",
                    "audited": "0 exact and 0 one-substitution overlaps with the pool",
                    "labels": "measured expression -- no oracle in the loop",
                },
            )
        print(
            f"largest available: {len(seqs):,} unique rows "
            f"({n_cand:,} held back, {len(val_s):,} of them the validation set)"
        )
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
            label_id=DREAM_LABEL_ID,
            extra={
                "what": "yeast SINGLE-CONDITION base corpus: measured random promoters",
                "from": str(src),
                "accession": "Zenodo 10633252 (DREAM 2022), train.txt",
                "seed": a.seed,
                "nested": True,
                "labels": "measured MAUDE/FACS expression -- no oracle in the loop",
            },
        )
        written.append(p)
    _assert_nested(written)
    print(f"largest available: {len(seqs):,} unique rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
