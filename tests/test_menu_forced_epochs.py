"""The forced-epoch path must actually change the horizon, and leave the default alone."""

from __future__ import annotations

from albench.ensemble.menu import _with_default_epochs, load_menu


def test_every_v1c_entry_pins_its_own_epochs_so_the_default_cannot_reach_it():
    """The reason the per-size horizon was inert: all 20 carry an epochs of their own."""
    m = load_menu()
    pinned = [e for e in m.entries if "epochs" in e.train_config]
    assert len(pinned) == len(m.entries) == 20
    assert {e.train_config["epochs"] for e in pinned} <= {60, 70, 80}


def test_force_replaces_a_pinned_horizon_and_default_preserves_it():
    m = load_menu()
    cfg = dict(m.entries[0].train_config)
    assert _with_default_epochs(dict(cfg), 30_000, 500)["epochs"] == cfg["epochs"]
    assert _with_default_epochs(dict(cfg), 30_000, 500, force=True)["epochs"] == 500


def test_force_clears_the_aliases_that_would_otherwise_win():
    for alias in ("n_epochs", "max_epochs"):
        got = _with_default_epochs({alias: 60}, 30_000, 500, force=True)
        assert got["epochs"] == 500 and alias not in got


def test_force_falls_back_to_the_tuned_table_when_no_default_is_passed():
    assert _with_default_epochs({"epochs": 60}, 10_000, None, force=True)["epochs"] == 800
