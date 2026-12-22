"""What the nested-pool guards actually enforce when a pool is LOADED.

`albench/core/pools.py` nests by construction and `verify_nesting` checks it -- but both act
on index sets at BUILD time. Nothing re-checks the property on the files under
`outputs/grid_pools/`, so the only thing standing between a scaling curve and the legacy
independent-draw pools is `HP_REQUIRE_NESTED`.

Three ways that guard used to be defeated are now pinned green: a legacy file reached
through a symlink parked under a nested-looking name, a bare relative filename run from
inside `k562_cumulative/`, and the spellings `true`/`yes`/`on`/`TRUE`, each of which
silently downgraded the refusal to a warning. It is still a test of the PATH and not of
the data, which is what the remaining xfail records: no loader compares the pool at one
size with the pool at the next, so a non-nested ladder parked under `k562_nested/` loads
at every size with nothing to say so.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from experiments.scaling_hp_search import load_chr_train_pool

SIZES = (1_000, 3_000)


def _write(path, seqs, labels):
    np.savez(
        path,
        sequences=np.asarray(seqs, dtype=object),
        oracle_labels=np.asarray(labels, np.float32),
        oracle_id="oracle_v3",
        strategy="genomic",
        seed=np.int64(42),
    )
    return path


def _ladder(root, name, nested: bool):
    """A `{strategy}_d{D}` ladder that either is, or is not, a set of true prefixes."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    big = [f"{name}{i:07d}" for i in range(max(SIZES))]
    lab = rng.normal(size=max(SIZES))
    for d in SIZES:
        seqs = big[:d] if nested else [f"{name}_{d}_{i:07d}" for i in range(d)]
        _write(root / f"{name}_d{d}.npz", seqs, lab[:d])
    return root


@pytest.fixture
def require_nested(monkeypatch):
    monkeypatch.setenv("HP_REQUIRE_NESTED", "1")


def test_legacy_cumulative_pool_is_refused_by_its_path(tmp_path, require_nested):
    """The guard that does work: the directory name says k562_cumulative."""
    d = tmp_path / "k562_cumulative"
    _ladder(d, "genomic", nested=False)
    with pytest.raises(RuntimeError, match="legacy per-size pool"):
        load_chr_train_pool(D=None, reservoir_cache=d / "genomic_d1000.npz")


def test_legacy_pool_behind_a_nested_looking_symlink_is_refused(tmp_path, require_nested):
    legacy = _ladder(tmp_path / "k562_cumulative", "genomic", nested=False)
    nested = tmp_path / "k562_nested"
    nested.mkdir()
    link = nested / "genomic_d1000.npz"
    link.symlink_to(legacy / "genomic_d1000.npz")
    with pytest.raises(RuntimeError, match="legacy per-size pool"):
        load_chr_train_pool(D=None, reservoir_cache=link)


def test_legacy_pool_named_relatively_is_refused(tmp_path, monkeypatch, require_nested):
    legacy = _ladder(tmp_path / "k562_cumulative", "genomic", nested=False)
    monkeypatch.chdir(legacy)
    with pytest.raises(RuntimeError, match="legacy per-size pool"):
        load_chr_train_pool(D=None, reservoir_cache="genomic_d1000.npz")


@pytest.mark.parametrize("value", ["true", "yes", "TRUE", "on"])
def test_require_nested_accepts_the_usual_spellings_of_true(tmp_path, monkeypatch, value):
    monkeypatch.setenv("HP_REQUIRE_NESTED", value)
    d = _ladder(tmp_path / "k562_cumulative", "genomic", nested=False)
    with pytest.raises(RuntimeError, match="legacy per-size pool"):
        load_chr_train_pool(D=None, reservoir_cache=d / "genomic_d1000.npz")


@pytest.mark.xfail(
    strict=True,
    reason="nesting is inferred from the directory name and never measured: no loader compares "
    "the pool at one size with the pool at the next",
)
def test_a_non_nested_ladder_under_k562_nested_is_refused(tmp_path, require_nested):
    d = _ladder(tmp_path / "k562_nested", "genomic", nested=False)
    small, _, _, _ = load_chr_train_pool(D=None, reservoir_cache=d / "genomic_d1000.npz")
    large, _, _, _ = load_chr_train_pool(D=None, reservoir_cache=d / "genomic_d3000.npz")
    assert set(small) <= set(large), "d1000 is not contained in d3000 and nothing said so"


def test_the_env_var_is_read_in_exactly_one_module():
    """If a second reader appears, the xfails above stop describing every loader."""
    import pathlib
    import subprocess

    root = pathlib.Path(__file__).resolve().parents[1]
    out = subprocess.run(
        ["git", "grep", "-l", "HP_REQUIRE_NESTED", "--", "*.py"],
        cwd=root,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert [f for f in out if not f.startswith(("scratchpad/", "attic/", "tests/"))] == [
        "experiments/scaling_hp_search.py"
    ], (
        f"HP_REQUIRE_NESTED is read in {out}; albench.ensemble.menu.load_labelled and "
        "albench.acquisition.run_al still load a pool without consulting it."
    )


def test_menu_load_labelled_ignores_require_nested(tmp_path, require_nested):
    """Pinned as the CURRENT behaviour: the library loader never sees the env var."""
    from albench.ensemble.menu import load_labelled

    d = _ladder(tmp_path / "k562_cumulative", "genomic", nested=False)
    seqs, y = load_labelled(d / "genomic_d1000.npz")
    assert len(seqs) == 1_000
    assert os.environ["HP_REQUIRE_NESTED"] == "1"
