"""The selection path has to leave evidence that the rule did something.

Three silent failures, all measured on the live rx190 pilot, all of the same shape: a
full, plausible artefact with nothing in it that could contradict the command line.

``scripts/label_pool.py`` wrote a fixed whitelist of seven keys, so labelling a
``run_al`` selection dropped ``acq_method``, ``acq_from``, ``acq_seed``,
``acq_selected`` and the per-row ``source`` column. 24 of the 30 rx190 arm artefacts
therefore record ``acq_method_stamp: null``, and the ``acq_selected != n_add`` guard in
``rx190_build_arm_data_dec22.py`` could never fire because the key it reads was gone.

``run_al``'s only measured statistic was ``label_mean_selected``, which is NaN whenever
the candidate pool is unlabelled -- i.e. in every mixture-pool arm the study runs -- and
which ``json.dump`` then wrote as a bare ``NaN`` that is valid to Python and invalid to
every other JSON reader.

And a ``genomic`` acquisition can be 100% sequences the base corpus already contains, so
the arm adds a second, disagreeing label for rows it already has rather than adding data.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- run_al


def test_separation_tells_a_top_k_rule_from_a_collapsed_one():
    """The statistic that would have caught BatchBALD selecting at random.

    A top-k rule puts every selected candidate above every unselected one, so the
    probability that a selected row outranks an unselected one is exactly 1. A rule that
    has silently collapsed gives 0.5, and a full plausible batch cannot fake the gap.
    """
    from albench.acquisition.run_al import _separation

    rng = np.random.default_rng(0)
    score = rng.normal(size=1000)
    topk = np.zeros(1000, bool)
    topk[np.argsort(-score)[:200]] = True
    assert _separation(score, topk)["auc"] == pytest.approx(1.0)

    uniform = np.zeros(1000, bool)
    uniform[rng.choice(1000, 200, replace=False)] = True
    assert _separation(score, uniform)["auc"] == pytest.approx(0.5, abs=0.07)

    # Degenerate inputs are absent, not a number: nothing selected, everything selected.
    assert _separation(score, np.zeros(1000, bool))["auc"] is None
    assert _separation(score, np.ones(1000, bool))["auc"] is None


def test_a_non_finite_summary_is_null_not_a_bare_nan():
    """``json.dump`` writes bare ``NaN``. Python reads it back; nothing else does.

    An unlabelled candidate pool has no label mean, and every mixture-pool arm in this
    study runs on one, so the meta files that said ``"label_mean_selected": NaN`` were
    both meaningless and unparseable outside Python.
    """
    from albench.acquisition.run_al import _or_none

    assert _or_none(np.float64("nan")) is None
    assert _or_none(np.float64("inf")) is None
    assert _or_none(np.float64(1.23456)) == pytest.approx(1.2346)
    json.loads(json.dumps({"label_mean_selected": _or_none(np.float64("nan"))}))


def test_realised_composition_is_measured_against_the_candidates():
    """A mixed pool exists so a rule can change the mixture; the change has to be stamped.

    Measured against the CANDIDATES, not the whole pool: the seed prefix was never on
    offer, and counting it would make every rule look as if it had shifted the mixture.
    """
    from albench.acquisition.run_al import _composition

    src = np.array(["a"] * 60 + ["b"] * 40)
    sel = np.zeros(100, bool)
    sel[:30] = True  # all from "a"
    out = _composition(src, sel)
    assert out["a"]["selected"] == 30
    assert out["a"]["share"] == pytest.approx(1.0)
    assert out["a"]["pool_share"] == pytest.approx(0.6)
    assert out["b"]["selected"] == 0


# ------------------------------------------------------------------- the rules' scores


class _Bank:
    """A two-member ensemble whose spread is known, so top-k is checkable exactly."""

    def __init__(self, n: int = 200) -> None:
        self.n = n
        self._u = np.linspace(0.0, 1.0, n)

    separates_uncertainty = True

    def uncertainty(self, c):
        return self._u[: len(c)]

    def epistemic_uncertainty(self, c):
        return self._u[: len(c)]

    def aleatoric_uncertainty(self, c):
        return np.ones(len(c))

    def predict(self, c):
        return self._u[: len(c)] * 2

    def embed(self, c):
        return np.stack([self._u[: len(c)], np.zeros(len(c))], axis=1)


def test_the_uncertainty_rule_keeps_the_score_it_selected_on():
    from albench.acquisition.run_al import _separation
    from albench.acquisition.uncertainty import UncertaintyAcquisition

    bank, cands = _Bank(), [f"s{i}" for i in range(200)]
    acq = UncertaintyAcquisition()
    pick = acq.select(bank, cands, 50)
    assert acq.scores_.shape == (200,)
    m = np.zeros(200, bool)
    m[pick] = True
    assert _separation(acq.scores_, m)["auc"] == pytest.approx(1.0)


def test_badge_reports_how_much_of_its_batch_kmeanspp_could_not_place():
    """A collapsed embedding fills the rest of the batch uniformly. Stamp it, do not log it.

    The warning existed; in this project a logged warning has been emitted and ignored
    for three whole arms, so the count now travels with the artefact.
    """
    from albench.acquisition.badge import KMeansPPOnlyAcquisition, kmeanspp

    rng = np.random.default_rng(0)
    collapsed = np.zeros((100, 4))  # every candidate at the same point
    report: dict = {}
    out = kmeanspp(collapsed, 30, rng, report=report)
    assert len(out) == 30
    assert report["n_uniform_fallback_"] == 29 and report["n_kmeanspp_"] == 1

    spread = rng.normal(size=(100, 4))
    report2: dict = {}
    kmeanspp(spread, 30, rng, report=report2)
    assert report2["n_uniform_fallback_"] == 0

    acq = KMeansPPOnlyAcquisition(seed=0)
    acq.select(_Bank(), [f"s{i}" for i in range(200)], 20)
    assert acq.n_uniform_fallback_ == 0


def test_badges_ratio_mode_is_recorded_as_the_rescaling_it_is():
    """aleatoric is a constant on this study's banks, so ratio == epistemic exactly.

    Measured on the pilot's own 3-member bank over 3,000 candidates: identical index
    sets. The arm is epistemic weighting, not a fusion, and the effective dimension of
    the space k-means++ works in is what decides whether the other half did anything.
    """
    from albench.acquisition.badge import BADGEAcquisition

    bank, cands = _Bank(), [f"s{i}" for i in range(200)]
    a = BADGEAcquisition(seed=3, mode="ratio").select(bank, cands, 40)
    b = BADGEAcquisition(seed=3, mode="epistemic").select(bank, cands, 40)
    assert np.array_equal(np.sort(a), np.sort(b))

    acq = BADGEAcquisition(seed=3, mode="ratio")
    acq.select(bank, cands, 40)
    # This embedding is one real axis padded with a zero column; the measured value for
    # the penultimate layer of the pilot's bank is 1.11 of 256.
    assert acq.effective_dim_ == pytest.approx(1.0, abs=0.05)


# ----------------------------------------------------------------------- label_pool


def test_labelling_carries_the_acquisition_stamps_through(tmp_path, monkeypatch):
    """The labelling pass must not be where a selection forgets which rule made it."""
    src = tmp_path / "sel.npz"
    n = 8
    np.savez(
        src,
        sequences=np.array([f"ACGT{i}" for i in range(n)], dtype=object),
        oracle_labels=np.full(n, np.nan, np.float32),
        source=np.array(["random"] * 4 + ["motif"] * 4),
        acq_method="epistemic",
        acq_from="pool_rep1.npz",
        acq_seed=1,
        acq_selected=n,
        strategy="mix",
        params="{}",
        seed=42,
    )

    fake_exp = type(sys)("experiments.exp1_1_scaling")
    fake_exp._load_oracle = lambda task, oracle_type=None: object()
    fake_gen = type(sys)("scripts.generate_labeled_pools")
    fake_gen._label_sequences = lambda oracle, seqs: np.arange(len(seqs), dtype=np.float32)
    monkeypatch.setitem(sys.modules, "experiments.exp1_1_scaling", fake_exp)
    monkeypatch.setitem(sys.modules, "scripts.generate_labeled_pools", fake_gen)

    lp = _load("label_pool_under_test", "scripts/label_pool.py")
    dst = tmp_path / "lab.npz"
    monkeypatch.setattr(sys, "argv", ["label_pool", "--in", str(src), "--out", str(dst)])
    assert lp.main() == 0

    z = np.load(dst, allow_pickle=True)
    for key in ("acq_method", "acq_from", "acq_seed", "acq_selected", "source"):
        assert key in z.files, f"{key} was dropped by the labelling pass"
    assert str(z["acq_method"]) == "epistemic"
    assert len(z["source"]) == n, "the per-row source column must stay aligned with the rows"
    assert str(z["oracle_id"]) == "oracle_v3"
    np.testing.assert_allclose(z["oracle_labels"], np.arange(n))


# ------------------------------------------------------------------- arm assembly


def _base_npz(path: Path, seqs, ncell=3):
    n = len(seqs)
    rng = np.random.default_rng(0)
    np.savez(
        path,
        cells=np.array(["K562", "HepG2", "SKNSH"], dtype=object),
        train_seqs=np.array(seqs, dtype=object),
        train_y=rng.normal(size=(n, ncell)).astype(np.float32),
        train_se=np.ones((n, ncell), np.float32),
        train_chrom=np.array(["1"] * n, dtype=object),
        val_seqs=np.array(["V" * 10], dtype=object),
        test_seqs=np.array(["T" * 10], dtype=object),
        testall_seqs=np.array(["T" * 10], dtype=object),
        test_y=rng.normal(size=(2000, ncell)).astype(np.float32),
        test_oracle_k562=rng.normal(size=2000).astype(np.float32),
    )


def _sel_npz(path: Path, seqs, **extra):
    np.savez(
        path,
        sequences=np.array(seqs, dtype=object),
        oracle_labels=np.zeros(len(seqs), np.float32),
        **extra,
    )


def _build(tmp_path, base, sel, *args):
    cmd = [
        sys.executable,
        str(ROOT / "scripts/analysis/rx190_build_arm_data_dec22.py"),
        "--base",
        str(base),
        "--sel",
        str(sel),
        "--out",
        str(tmp_path / "arm.npz"),
        "--n_add",
        "100",
        "--reservoir",
        "genomic",
        "--rule",
        "random",
        "--rep",
        "1",
        *args,
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def test_an_addition_already_in_the_base_is_refused_unless_it_is_asked_for(tmp_path):
    """`genomic` draws from the Gosai library the base already IS.

    Measured on the pilot: all 100,000 rows of every genomic arm are base sequences, so
    the arm appends a second, disagreeing target (calibrated oracle K562, HepG2 and
    SK-N-SH NaN) for rows that already carry the real measured log2FC in three cells. It
    adds no sequence at all, and the readout reports it as a reservoir.
    """
    seqs = [f"SEQ{i:05d}" for i in range(2000)]
    base, sel = tmp_path / "base.npz", tmp_path / "sel.npz"
    _base_npz(base, seqs)
    _sel_npz(sel, seqs[:100])  # every added row is already in the base

    r = _build(tmp_path, base, sel)
    assert r.returncode != 0, "a 100%-duplicate addition was built without comment"
    assert "do not add data" in (r.stdout + r.stderr) or "does not add data" in (
        r.stdout + r.stderr
    )

    r = _build(tmp_path, base, sel, "--allow_base_duplicates")
    assert r.returncode == 0, r.stderr
    prov = json.loads((tmp_path / "arm.npz.provenance.json").read_text())
    assert prov["duplicate_fraction_vs_base"] == pytest.approx(1.0)
    assert prov["allow_base_duplicates"] is True


def test_a_stamp_that_contradicts_the_command_line_stops_the_build(tmp_path):
    """The stamps are the only thing that can contradict ``--rule``; make them count."""
    seqs = [f"SEQ{i:05d}" for i in range(2000)]
    base, sel = tmp_path / "base.npz", tmp_path / "sel.npz"
    _base_npz(base, seqs)
    _sel_npz(sel, [f"NEW{i:05d}" for i in range(100)], acq_method="epistemic", acq_selected=100)

    r = _build(tmp_path, base, sel)  # --rule random, stamp says epistemic
    assert r.returncode != 0
    assert "epistemic" in (r.stdout + r.stderr)

    r = _build(tmp_path, base, sel, "--rule", "epistemic")
    assert r.returncode == 0, r.stderr
    prov = json.loads((tmp_path / "arm.npz.provenance.json").read_text())
    assert prov["acq_method_stamp"] == "epistemic"
    assert prov["acq_stamps_present"] == ["acq_method", "acq_selected"]


def test_an_unstamped_selection_says_so_instead_of_passing_silently(tmp_path):
    """A guard that cannot run is not a guard that passed."""
    seqs = [f"SEQ{i:05d}" for i in range(2000)]
    base, sel = tmp_path / "base.npz", tmp_path / "sel.npz"
    _base_npz(base, seqs)
    _sel_npz(sel, [f"NEW{i:05d}" for i in range(100)])

    r = _build(tmp_path, base, sel)
    assert r.returncode == 0, r.stderr
    assert "carries no" in r.stdout, "a selection with no acquisition stamps built in silence"
    prov = json.loads((tmp_path / "arm.npz.provenance.json").read_text())
    assert prov["acq_stamps_present"] == []
