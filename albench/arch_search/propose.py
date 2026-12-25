"""Ask a model to WRITE architectures, not to fill in a config schema.

The hand-written HP space can only express CNN variants, so it can never answer
"does architecture matter here?" -- the question is outside its vocabulary. This
path hands over a contract and a budget and lets the proposer write whatever it
can express in torch.

The prompt deliberately does NOT list architecture families. Naming CNN/RNN/
transformer would steer toward exactly the three everyone thinks of first, and
the point is to find out what it reaches for unprompted. The only hard statements
are the input/output contract and the resource budget, because violating those
produces a model that cannot be scored rather than an interesting one.
"""

from __future__ import annotations

import os
import re
import textwrap

CONTRACT = """\
CONTRACT (a proposal violating any of this is discarded unscored):
  - define a class `Net(nn.Module)` taking NO constructor arguments
  - forward(x) receives x of shape (batch, 4, {seq_len}) -- one-hot DNA, ACGT order
  - forward must return shape {out_shape} -- {out_words}
  - <= {max_params:,} parameters, <= {max_fwd_ms:.0f} ms for a batch-8 CPU forward
  - importable: torch, numpy, math, random, functools, itertools, typing, re
    (no filesystem, network, subprocess or interpreter-internals access)
  - output must depend on the input
"""

SYSTEM = """\
You are designing neural network architectures for a genomics regression task, \
and you write them as working PyTorch code.

You are not filling in a hyperparameter schema. You are free to propose ANY \
architecture you can express in torch -- including ideas that have no name, that \
combine families, or that you are simply curious about. Unusual ideas that are \
plausibly motivated are more valuable here than another well-tuned version of \
whatever is currently winning, because the point of this search is to find out \
what the task actually rewards.

Return exactly {n} proposals. For each, emit:

### IDEA: <one line naming the mechanism you are betting on>
### WHY: <one or two sentences -- what property of the task makes this plausible>
```python
<complete, self-contained source defining Net>
```

Write real code. It will be executed and trained."""

TASK = """\
TASK: predict measured regulatory activity of a 200bp human DNA sequence in a \
massively parallel reporter assay (episomal plasmid MPRA, K562). Input is one-hot DNA; target \
is a single continuous activity value. Training set size for this run: {D:,} \
sequences. Local sequence motifs (transcription-factor binding sites) are known to \
drive activity, but so are their number, spacing and arrangement, and long-range \
composition effects are plausible but unestablished.
"""

# The organism is not framing. Until 2026-12-24 a ``--task yeast`` run sent the K562 TASK
# above verbatim -- "200bp human DNA ... episomal plasmid MPRA, K562" -- sitting one
# paragraph above a CONTRACT that says ``(batch, 4, 150)``. Read off the artefact
# (outputs/yd207/cell_yeast_glugly/prompts/prompt_r00.txt), not inferred. Nothing crashed:
# the proposer wrote 150-bp models because the contract is the binding statement, and simply
# reasoned about the wrong organism, the wrong assay and the wrong length while doing it.
# The yeast wording below mirrors the human one sentence for sentence ON PURPOSE -- same
# register, same closing hedge, no yeast biology the human version does not have an analogue
# for -- because this string is the CONTROL for the domain-knowledge arms (y230), and a
# control that smuggles in domain facts cannot measure what adding domain facts is worth.
TASK_YEAST = """\
TASK: predict measured expression driven by an 80bp random yeast (S. cerevisiae) promoter \
sequence in a massively parallel reporter assay (the Random Promoter DREAM Challenge 2022 \
library; expression measured by sort-seq). The {seq_len}bp input window is the 80bp variable \
region in its fixed construct context, at a fixed distance from the core promoter. Input is \
one-hot DNA; target is {target}. Training set size for this run: {D:,} sequences. Local \
sequence motifs (transcription-factor binding sites) are known to drive expression, but so \
are their number, spacing and arrangement, and long-range composition effects are plausible \
but unestablished.
"""


def contract_text(
    *, seq_len: int, max_params: int, max_fwd_ms: float = 400.0, n_out: int = 1
) -> str:
    """The CONTRACT paragraph. ``n_out`` > 1 states the real output shape.

    It used to say "(batch,)" unconditionally while the round note said "(batch,2)", so a
    two-condition proposal that believed the contract -- the document the prompt calls
    binding -- died on a broadcast error with its whole training slot already spent.
    """
    return CONTRACT.format(
        seq_len=seq_len,
        max_params=max_params,
        max_fwd_ms=max_fwd_ms,
        out_shape="(batch,)" if n_out == 1 else f"(batch,{n_out})",
        out_words=(
            "one scalar regression output per sequence"
            if n_out == 1
            else f"{n_out} regression outputs per sequence, one per condition "
            "(do NOT squeeze to (batch,))"
        ),
    )


_TASKS = {"k562": TASK, "yeast": TASK_YEAST}


def task_text(task: str, D: int, *, seq_len: int = 200, n_out: int = 1) -> str:
    """The TASK paragraph for ``task``. ``k562`` is byte-identical to what it always was."""
    if task not in _TASKS:
        raise ValueError(f"unknown task {task!r}; have {sorted(_TASKS)}")
    if task == "k562":
        return TASK.format(D=D)
    target = (
        "a single continuous expression value"
        if n_out == 1
        else f"measured expression in {n_out} growth conditions, one column each"
    )
    return TASK_YEAST.format(D=D, seq_len=seq_len, target=target)


# Opt-in context. The unguided prompt above exists to answer "what does a proposer reach for
# with no steer?", and that baseline stays reproducible by leaving this off. It is ON for
# production searches, where the question is different: produce architectures that are both
# good AND mechanistically varied for a specific deliverable, so the menu can stand in for
# "architecture" as a factor rather than for one lucky family.
# Context is TIERED so the search can be run at several levels of guidance and the levels
# compared. ESSENTIALS is in every tier: it is the information whose absence produces an
# avoidable failure rather than an interesting one -- a proposal that reimplements the input
# window wrongly, or that is tuned for a 60-epoch schedule it will never be trained under,
# is not evidence about architecture. The optional tiers are the arguable ones, and whether
# they help is exactly what the ablation measures.
ESSENTIALS = """\
THINGS YOU WOULD OTHERWISE GET WRONG, so do not spend a proposal on them:
  - The input you receive is ALREADY framed. It is the 200bp insert plus 20 real plasmid
    bases on each side (240 total). Do not add padding, trim to 200, or try to locate the
    insert -- just consume the 240 positions you are given.
  - Augmentation is handled outside your model: the training window is shifted by up to +-10
    real bases and predictions are averaged over both strands at evaluation. Do not
    implement shift or reverse-complement augmentation yourself. You MAY make the
    architecture reverse-complement equivariant by construction, which is a different thing
    and is worth trying.
  - You will be trained on a long schedule -- roughly 800 epochs at 10k training sequences,
    500 at 30k and 100k, 300 at 300k, with one-cycle spanning the full horizon. Design for
    convergence over that budget, not for a fast early peak.
  - Scoring is on three very different distributions: held-out genomic sequences,
    high-activity designed sequences, and uniformly random sequences. An architecture that
    wins on one often loses on another.
"""

DELIVERABLE = """\
WHY THIS SEARCH EXISTS. We are choosing what sequences to put on a ~3-4 million oligo MPRA
library. Student models trained on candidate corpora are the measuring instrument: a corpus
is judged by how well students generalise from it. An architecture is useful here when it
(a) scores well and (b) fails DIFFERENTLY from the others, because a set of models sharing a
blind spot cannot separate "this corpus is better" from "this architecture likes this
corpus". Propose architectures that differ in MECHANISM -- how motifs are detected, how they
are combined at range, how strand symmetry is handled, how positions are mixed, how the
sequence is aggregated to a scalar. Two proposals sharing a mechanism and differing in width
or depth count as one proposal.
"""

REFERENCE = """\
THE INCUMBENT. The reference student is a LegNet-style 1D CNN: a stem convolution (k=11),
then four EfficientNet-ish blocks with squeeze-excite and residual connections, widths
64 -> 80 -> 96 -> 112 -> 128, halving length each block, then global pooling and a small MLP
head. It is strong, and beating it is the bar. Resembling it closely is not interesting.
"""

FOLKLORE = """\
THINGS WE HAVE TRIED THAT DID NOT WORK, offered as information rather than instruction --
they may simply not have been tried well, and a motivated attempt is still welcome:
EvoAug-style augmentation regressed accuracy; gradient clipping was inert across its whole
range; scaling parameters alone saturates. The Muon optimiser is available and has helped
some non-standard blocks.
"""

TIERS: dict[str, tuple[str, ...]] = {
    "essentials": (ESSENTIALS,),
    "deliverable": (ESSENTIALS, DELIVERABLE),
    "reference": (ESSENTIALS, DELIVERABLE, REFERENCE),
    "full": (ESSENTIALS, DELIVERABLE, REFERENCE, FOLKLORE),
    "none": (),
}


ELITE_HEADER = """\
THE BEST ARCHITECTURES SO FAR, IN FULL. This is the source that was actually trained and
scored, not a description of it. You may copy from it, and you are expected to."""

# The reference searches on this task (CAMEO gosai2024-mpra-evoloop-opus2, 297 scored trials)
# never improved on an idea written from scratch: all 26 `new_approach` runs classified as
# `worse` or `no_change`, while every one of the top 20 is 4-12 single-change edits deep from
# a seed. Our loop proposes 1,594 distinct ideas across 1,611 models -- it is 100% new
# approaches and 0% refinement, which is the half of their search that produced the gains.
MOVE_BUDGET = """\
MOVE BUDGET. Of your {n} proposals, {k} must be an EDIT of one architecture printed in full
above: keep its code and change ONE thing (a block type, a width, a depth, the pooling, the
readout, where the downsampling happens), so that the result has one attributable cause.
The remaining {j} may be new designs. An edit that only rescales widths is not one change,
it is a size sweep; prefer a change of mechanism at the same size.

Head EVERY proposal with two extra lines, before ### IDEA:
### PARENT: <the id in brackets, e.g. M03, or NEW for a fresh design>
### CHANGE: <the single thing you changed, or "new design">
A proposal whose PARENT line names an id must differ from that parent in exactly the one
thing its CHANGE line states."""


def rank_ids(history: list[dict]) -> list[dict]:
    """The scored entries in the order the prompt labels them M01, M02, ...

    The labels are RANKS, so M01 in round 4 and M01 in round 5 need not be the same model. A
    proposal's recorded ``parent: "M01"`` is therefore only meaningful next to the ranking
    that was in force when it was proposed, which is why the caller resolves it to a
    model_id at proposal time rather than leaving the label to be re-interpreted later.
    """
    return sorted((h for h in history if h.get("ok")), key=lambda h: -(h.get("score") or -9))


def _elite_block(tried: list[dict], ids: dict[int, str], k: int) -> list[str]:
    """Full source of the k best scoring architectures, so an edit can be a real edit."""
    out = [""]
    out.append(ELITE_HEADER)
    for h in sorted(tried, key=lambda h: -(h.get("score") or -9))[:k]:
        if not h.get("source"):
            continue
        out.append(
            f"\n----- [{ids[id(h)]}]  validation r = {h.get('score', float('nan')):.4f}  "
            f"{h.get('n_params', 0):,} params  -- {h.get('idea', '')[:70]}"
        )
        out.append("```python\n" + str(h["source"]).strip() + "\n```")
    return out


def build_arch_prompt(
    n: int,
    history: list[dict],
    *,
    seq_len: int = 200,
    D: int = 30000,
    max_params: int = 60_000_000,
    max_fwd_ms: float = 400.0,
    note: str | None = None,
    context: str | None = None,
    elites: int = 0,
    local_share: float = 0.0,
    cap_min: float = 0.0,
    task: str = "k562",
    n_out: int = 1,
) -> tuple[str, str]:
    """-> (system, user). `history` entries: {idea, layers, n_params, score, ok, reason}.

    ``elites`` > 0 prints that many of the best architectures as source and asks for
    ``local_share`` of the proposals to be single-change edits of one of them. Both default
    to off: every result so far was produced by the prompt without them, and a search that
    silently changed shape mid-run could not be compared with those.
    """
    sys_p = SYSTEM.format(n=n)
    parts = [task_text(task, D, seq_len=seq_len, n_out=n_out)]
    tier = context or os.environ.get("AL_ARCH_CONTEXT", "none")
    if tier not in TIERS:
        raise ValueError(f"unknown context tier {tier!r}; have {sorted(TIERS)}")
    # Every tier below ESSENTIALS states the HUMAN input standard (240 bp, 20 flank bases,
    # +-10 shift) and the HUMAN eval panel. On yeast those sentences are false, and false in
    # the one way the proposer cannot check. Refuse rather than silently brief it wrongly.
    if task != "k562" and tier != "none":
        raise ValueError(
            f"context tier {tier!r} describes the human input standard (240 bp, 20 flank "
            f"bases, +-10 shift) and the K562 eval sets, so it is wrong for task={task!r}. "
            f"Use AL_ARCH_CONTEXT=none and pass task-specific text with --context_file."
        )
    parts.extend(TIERS[tier])
    parts.append(
        contract_text(seq_len=seq_len, max_params=max_params, max_fwd_ms=max_fwd_ms, n_out=n_out)
    )

    tried = [h for h in history if h.get("ok")]
    failed = [h for h in history if not h.get("ok")]
    ranked = rank_ids(history)
    ids = {id(h): f"M{i + 1:02d}" for i, h in enumerate(ranked)}
    if tried:
        parts.append("\nARCHITECTURES ALREADY TRIED (validation Pearson r, higher is better):")
        for h in ranked[:18]:
            ts = h.get("train_s")
            if elites and cap_min > 0:
                # Seconds against a cap quoted in minutes is why every proposal so far has
                # finished in a twentieth of its budget: 230s does not read as "4 of 120
                # minutes". Measured at D=30k: median 8 min used of a 120 min cap.
                mins = (ts or 0) / 60.0
                tcol = f"  {mins:>5.1f}/{cap_min:.0f}min ({mins / cap_min * 100:>2.0f}%)"
                # trained/requested, with a mark when the clock ended the run rather than the
                # schedule: "60/300ep!" is the difference between a converged design and one
                # that never finished, and a bare epoch count hides it.
                ecol = f"  {h.get('epochs', '?')!s}/{h.get('epochs_req', '?')!s}ep" + (
                    "!" if h.get("truncated") else " "
                )
            else:
                tcol = f"  {ts:>4.0f}s" if ts else ""
                ecol = ""
            tag = f"[{ids[id(h)]}] " if elites else ""
            parts.append(
                f"  {tag}r={h.get('score', float('nan')):.4f}  "
                f"{h.get('n_params', 0):>9,}p{tcol}{ecol}  {h.get('idea', '')[:66]}"
            )
        if elites:
            parts.extend(_elite_block(tried, ids, elites))
    if failed:
        parts.append("\nPROPOSALS THAT WERE DISCARDED (do not repeat these mistakes):")
        for h in failed[:8]:
            parts.append(f"  {h.get('reason', '')[:88]}  <- {h.get('idea', '')[:50]}")
            # A one-line reason does not stop the same broken construct coming back; the lines that failed do.
            # Opt-in because it lengthens a prompt that is already long.
            if os.environ.get("AL_SHOW_FAILED_CODE") and h.get("source"):
                head = "\n".join(str(h["source"]).splitlines()[:14])
                parts.append(
                    "    the code that failed, first lines:\n" + textwrap.indent(head, "      ")
                )
    if elites and tried:
        k = max(1, min(n, round(n * local_share)))
        parts.append("\n" + MOVE_BUDGET.format(n=n, k=k, j=n - k))
    if note:
        parts.append(f"\nNOTE: {note}")
    parts.append(f"\nPropose {n} architectures now.")
    return sys_p, "\n".join(parts)


_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
_IDEA = re.compile(r"###\s*IDEA:\s*(.+)")
_WHY = re.compile(r"###\s*WHY:\s*(.+)")
_PARENT = re.compile(r"###\s*PARENT:\s*(.+)")
_CHANGE = re.compile(r"###\s*CHANGE:\s*(.+)")


def parse_proposals(text: str) -> list[dict]:
    """Pull (idea, why, source) triples out of a response.

    Code blocks are the anchor: an idea line without code is not a proposal, and
    code without an idea line still counts -- losing a working architecture to a
    formatting slip would bias the search toward whichever model formats best.
    """
    out = []
    blocks = _BLOCK.findall(text)
    ideas = _IDEA.findall(text)
    whys = _WHY.findall(text)
    # PARENT/CHANGE are matched by POSITION, not by index: they are optional, so one
    # proposal that omits them would shift every later proposal's parent onto the wrong
    # architecture -- an attribution error that looks exactly like a result.
    spans = [(m.start(), m.end()) for m in _BLOCK.finditer(text)]

    def _in(rx, lo, hi):
        """The last match strictly between the previous code block and this one, if any."""
        hit = [m.group(1).strip() for m in rx.finditer(text) if lo <= m.start() < hi]
        return hit[-1] if hit else ""

    for i, src in enumerate(blocks):
        lo = spans[i - 1][1] if i else 0
        out.append(
            {
                "idea": (ideas[i].strip() if i < len(ideas) else f"unnamed proposal {i + 1}"),
                "why": (whys[i].strip() if i < len(whys) else ""),
                "parent": _in(_PARENT, lo, spans[i][0]),
                "change": _in(_CHANGE, lo, spans[i][0]),
                "source": src.strip(),
            }
        )
    return out


def call_model(system: str, user: str, model: str | None = None, max_tokens: int = 16000) -> str:
    """Reuse the existing AutoResearch transport (CLI when a token is set, else API)."""
    import sys

    sys.path.insert(
        0,
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "experiments",
        ),
    )
    from llm_autoresearch import _call_claude_api, _call_claude_cli

    # The CLI rejects "claude-sonnet-4-5" -- the form this produces after the date suffix is
    # stripped -- so the shipped default silently failed every call with rc=1 and an empty
    # stderr. Short aliases are what the CLI catalog accepts.
    mdl = model or os.environ.get("LLM_MODEL", "sonnet")
    # Prefer the CLI whenever it can authenticate itself, not only when a token happens to be
    # exported. A logged-in CLI stores an access token that expires within hours alongside a
    # refresh token good for weeks, and it refreshes itself; pasting the access token into a
    # job environment bakes in the short deadline and the loop dies mid-run some hours later
    # with an auth error that looks nothing like an expiry.
    creds = os.path.expanduser("~/.claude/.credentials.json")
    use_cli = (
        bool(os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")) or os.path.exists(creds)
    ) and not os.environ.get("LLM_FORCE_API")
    if use_cli:
        return _call_claude_cli(system, user, mdl)
    return _call_claude_api(system, user, mdl, max_tokens, temperature=None)
