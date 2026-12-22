"""``--elites`` must put real source in the proposer's context, and lineage must be traceable.

The flag defaulted to 0 and all 139 cells before this ran without it, which is why 273 of 273
ideas at 300k were distinct: the loop was proposing from scratch every time, while in the
reference search every one of the top 20 architectures is 4-12 single edits deep from a seed.
Switching the flag on is only half of it -- a run also has to be able to show, afterwards,
that the block was there and that an edit was an edit of a particular model.
"""

from __future__ import annotations

import pytest

from albench.arch_search.propose import build_arch_prompt, parse_proposals, rank_ids

MARKER = "x_unique_elite_marker_7a3f"
SRC = (
    "import torch.nn as nn\n"
    "class Model(nn.Module):\n"
    "    def __init__(self):\n"
    f"        super().__init__()  # {MARKER}\n"
    "        self.c = nn.Conv1d(4, 8, 3, padding=1)\n"
)


def _hist(n=3):
    return [
        {
            "idea": f"idea {i}",
            "ok": True,
            "model_id": f"r00_arch_{i:02d}",
            "score": 0.50 + 0.01 * i,
            "n_params": 1_000_000,
            "train_s": 300.0,
            "epochs": 40,
            "epochs_req": 300,
            "truncated": i == 0,
            "source": SRC.replace(MARKER, f"{MARKER}_{i}"),
        }
        for i in range(n)
    ]


def test_elites_zero_puts_no_source_in_the_prompt():
    """The default must stay byte-comparable with the 139 cells that already ran."""
    _, user = build_arch_prompt(4, _hist(), elites=0, local_share=0.0)
    assert MARKER not in user
    assert "MOVE BUDGET" not in user and "### PARENT" not in user


def test_elites_puts_real_source_and_the_move_budget_in_the_prompt():
    _, user = build_arch_prompt(4, _hist(), elites=2, local_share=0.5, cap_min=120)
    # The two BEST models' source, verbatim -- not a summary of them.
    assert f"{MARKER}_2" in user and f"{MARKER}_1" in user
    assert f"{MARKER}_0" not in user  # the third-best is listed, not printed
    assert "```python" in user
    assert "MOVE BUDGET" in user
    assert "### PARENT:" in user and "### CHANGE:" in user
    # 4 proposals at local_share 0.5 -> 2 must be edits.
    assert "Of your 4 proposals, 2 must be an EDIT" in user


def test_the_leaderboard_shows_trained_against_requested_epochs():
    """A proposer that cannot see its designs were guillotined keeps proposing slow ones."""
    _, user = build_arch_prompt(4, _hist(), elites=2, local_share=0.5, cap_min=120)
    assert "40/300ep!" in user  # the truncated one is marked
    assert "40/300ep " in user  # the others are not


def test_rank_ids_orders_by_score_so_m01_is_the_leader():
    ranked = rank_ids(_hist() + [{"ok": False, "idea": "broken"}])
    assert [h["model_id"] for h in ranked] == [
        "r00_arch_02",
        "r00_arch_01",
        "r00_arch_00",
    ]


def test_parse_proposals_reads_parent_and_change():
    text = (
        "### PARENT: M02\n"
        "### CHANGE: replaced max pooling with attention pooling\n"
        "### IDEA: attention readout\n"
        "### WHY: pooling loses position\n"
        "```python\n" + SRC + "```\n"
        "### PARENT: NEW\n"
        "### CHANGE: new design\n"
        "### IDEA: a dilated stack\n"
        "### WHY: wider receptive field\n"
        "```python\n" + SRC + "```\n"
    )
    props = parse_proposals(text)
    assert len(props) == 2
    assert props[0]["parent"] == "M02"
    assert props[0]["change"].startswith("replaced max pooling")
    assert props[1]["parent"] == "NEW"


def test_a_parent_label_resolves_to_a_model_id():
    """M01/M02 are RANKS. Resolving them at proposal time is what makes depth computable."""
    hist = _hist()
    rank = {f"M{i + 1:02d}": h["model_id"] for i, h in enumerate(rank_ids(hist))}
    assert rank["M01"] == "r00_arch_02"  # the top scorer, not the first proposed
    depth = {"r00_arch_02": 1}
    assert depth.get(rank.get("M01"), 0) + 1 == 2  # an edit of a from-scratch design
    assert depth.get(rank.get("NEW"), 0) + 1 == 1  # a from-scratch design is depth 1


@pytest.mark.parametrize("share,want", [(0.25, 1), (0.6, 2), (1.0, 4)])
def test_local_share_sets_how_many_proposals_must_be_edits(share, want):
    _, user = build_arch_prompt(4, _hist(), elites=2, local_share=share, cap_min=120)
    assert f"Of your 4 proposals, {want} must be an EDIT" in user
