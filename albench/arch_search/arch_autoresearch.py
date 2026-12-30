"""Iterative free-architecture AutoResearch, now with the SAME training levers the HP-menu path
has. Each round the model WRITES a Net(nn.Module) AND may specify its training recipe (optimizer
incl. muon, lr, weight_decay, batch_size, epochs, lr_schedule). Reverse-complement + random-shift
augmentation are ALWAYS applied (the two settled defaults); anything it omits is randomly sampled,
so defaults vary rather than being fixed. Results feed back so the next round improves.

COST CONTROL: per-model training wall-clock cap (--model_max_min) + a per-cell total training
budget (--budget_hours) that stops starting new rounds; plus the proposal param/latency caps.
Writes the same val_pred/test_pred_* npz + meta -> comparable to the HP-menu grid via enet_all_pos.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

from albench.arch_search.harness_standard import (  # noqa: E402
    SHIFT_ENV,
    harness_shift_max,
    resolve_shift_max,
)
from albench.core.contrast import contrast_metrics, format_contrast  # noqa: E402
from albench.core.paths import REPO_ROOT  # noqa: E402
from albench.core.run_status import (  # noqa: E402
    PAUSED,
    UNKNOWN,
    stop_fields,
)
from albench.core.time_budget import gpu_class, per_model_cap_min  # noqa: E402

REPO = str(REPO_ROOT)  # was the cluster checkout, hard-coded
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "experiments"))

from albench.arch_search.propose import (  # noqa: E402  (after the sys.path setup)
    build_arch_prompt,
    call_model,
    parse_proposals,
    rank_ids,
)
from albench.arch_search.train_generated import (  # noqa: E402  (after the sys.path setup)
    one_hot,
    predict,
)
from albench.arch_search.validate import (  # noqa: E402  (after the sys.path setup)
    build_and_check,
    static_check,
)

TRAIN_NOTE = (
    "SETUP: you write ONLY the architecture (the Net class, always required and complete). A fixed "
    "harness trains it: reverse-complement + random-shift augmentation are ALWAYS applied, optimizers "
    "available are muon (orthogonalized momentum, often best on conv stacks) / adamw / adam, with "
    "onecycle|plateau|cosine schedules. BUDGET: each model must train within ~{max_min:.0f} min of GPU "
    "wall-clock (slow models are stopped early and keep their best epoch) and <= {max_params:,} params; "
    "design within that. Each tried architecture below reports its validation r AND its train seconds, so "
    "prefer ideas that are both strong and efficient.\n\n"
    "You may ALSO choose the TRAINING recipe for each architecture. After its code block, add a line:\n"
    '  ### TRAIN: {{"optimizer":"muon|adamw|adam","lr":2e-3,"weight_decay":1e-5,'
    '"batch_size":128,"epochs":80,"lr_schedule":"onecycle|plateau|cosine","ema_decay":0}}\n'
    "ema_decay keeps an exponential moving average of the weights and validates on it; 0 is "
    "off, 0.99-0.999 are typical. It helps where a model overfits, and the decay is counted "
    "in OPTIMIZER STEPS -- a value only takes effect after about 9/(1-d) of them, so on a "
    "short run a high decay never warms up and does nothing.\n"
    "muon (orthogonalized momentum) often beats AdamW on conv stacks. Reverse-complement and "
    "random-shift augmentation are ALWAYS applied for you, so do not implement them. If you omit "
    "### TRAIN, reasonable settings are sampled for you — so feel free to specify only what you care about."
)
_TRAIN = re.compile(r"###\s*TRAIN:\s*(\{.*?\})", re.S)
REFERENCE_SRC = """\
import torch
import torch.nn as nn
import torch.nn.functional as F


class SE(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        h = max(c // r, 4)
        self.fc1 = nn.Linear(c, h)
        self.fc2 = nn.Linear(h, c)

    def forward(self, x):
        s = torch.sigmoid(self.fc2(F.silu(self.fc1(x.mean(-1)))))
        return x * s.unsqueeze(-1)


class EffBlock(nn.Module):
    # inverted residual + squeeze-excitation (LegNet-style)
    def __init__(self, cin, cout, ks=7, expand=2):
        super().__init__()
        mid = cin * expand
        self.body = nn.Sequential(
            nn.Conv1d(cin, mid, 1, bias=False), nn.BatchNorm1d(mid), nn.SiLU(),
            nn.Conv1d(mid, mid, ks, padding=ks // 2, groups=mid, bias=False), nn.BatchNorm1d(mid), nn.SiLU(),
        )
        self.se = SE(mid)
        self.proj = nn.Sequential(nn.Conv1d(mid, cout, 1, bias=False), nn.BatchNorm1d(cout))
        self.skip = nn.Conv1d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()

    def forward(self, x):
        return self.skip(x) + self.proj(self.se(self.body(x)))


class Net(nn.Module):
    def __init__(self, n_out: int = 1):
        super().__init__()
        widths = [64, 96, 128, 128, 128, 96, 64]
        self.stem = nn.Sequential(nn.Conv1d(4, widths[0], 7, padding=3, bias=False), nn.BatchNorm1d(widths[0]), nn.SiLU())
        blocks, c = [], widths[0]
        for i, w in enumerate(widths):
            blocks.append(EffBlock(c, w, ks=7 if i % 2 == 0 else 9))
            c = w
            if i in (1, 3, 5):
                blocks.append(nn.MaxPool1d(2))
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(c * 2, 64), nn.SiLU(), nn.Dropout(0.1), nn.Linear(64, n_out))

    def forward(self, x):
        h = self.blocks(self.stem(x))
        h = torch.cat([h.mean(-1), h.amax(-1)], dim=1)
        return self.head(h).squeeze(-1)
"""

KNOWN_GOOD = (
    "WHAT WE ALREADY KNOW WORKS ON THIS TASK (from thousands of earlier training runs on this and related datasets; "
    "a starting point, not a constraint):\n"
    "- Reverse-complement and shift augmentation are applied for you; do not re-implement them.\n"
    "- Optimizer: muon (orthogonalized momentum) had the highest mean validation Pearson of the three optimizers we tried "
    "(muon 0.76 vs adamw and adam lower). Typical muon settings: lr 1e-3 to 5e-3, weight decay 1e-5 to 3e-4, "
    "onecycle or cosine schedule, batch size 256 to 512.\n"
    "- Backbone: LegNet-style inverted-residual blocks with squeeze-excitation had the highest mean validation Pearson of "
    "the conv block types we tried (0.77). Good settings: 8 to 12 blocks, base width 64 to 128 with a wider middle, "
    "kernel size 7 to 9, low conv dropout (about 0.05 to 0.1) and higher dense dropout (about 0.3 to 0.4).\n"
    "- Free-form architectures reached validation Pearson 0.80 to 0.82 when they paired a convolutional motif stem with "
    "residual/squeeze-excite towers, a U-Net style encoder-decoder, or one small attention layer; purely hand-built "
    "motif-grammar, frequency-domain or wavelet models scored clearly lower (0.55 to 0.74).\n"
    "- A good single model reaches validation Pearson of about 0.78 to 0.82 with 30,000 training sequences."
)
PHASE_EXPLOIT = (
    "PHASE 1 - BUILD ON WHAT WORKS: for these rounds, propose variations on the reference network below and on the best "
    "architectures already tried (change depth, width, kernel size or block design; add squeeze-excitation, gating or one "
    "small attention layer; change pooling or residual wiring), keeping what makes them strong. Do not propose unrelated "
    "designs yet."
)
PHASE_EXPLORE = (
    "PHASE 2 - EXPLORE WIDER: the well-known designs are now covered. Propose structurally different architectures that "
    "could complement the best ones (different inductive biases; different ways of modelling motif spacing, arrangement "
    "and composition), while still using ingredients known to work (muon, residual structure, normalisation). Avoid "
    "near-duplicates of anything in the tried list."
)
ENSEMBLE_NOTE = (
    "Your models are combined by an ElasticNet ensemble fit on validation predictions, so ensemble value matters: a "
    "decorrelated architecture that is slightly weaker alone can be worth more than another near-duplicate of the best. "
    "Propose architectures that differ from each other as well as from those already tried."
)
FULL_NOTE = (
    "FULL CONTROL: besides the Net class, you may ALSO write a function "
    "`def train(model, Xtr, ytr, Xva, yva, device, time_budget_s):` that performs the ENTIRE "
    "training yourself (optimizer, schedule, augmentation — anything in torch/numpy) and returns the "
    # Templated, not literal. With --flank_ctx the arrays are 200 + 2*F wide, and a note that
    # says 200 makes every full-control model that sizes anything off this number fail to
    # build -- which is discarded as a bad proposal rather than read as a broken prompt.
    "trained model. Xtr/Xva are float32 arrays (N,4,{seq_len}) one-hot ACGT; ytr/yva are float32 {y_shape}. You "
    "MUST return within time_budget_s (~{max_min:.0f} min of GPU wall-clock here) — checkpoint your "
    "best and stop in time. Reverse-complement + random-shift augmentation are good defaults but now "
    "YOURS to include or not. If you omit train(), a default harness (muon/adamw, RC+shift) is used. "
    "Model params <= {max_params:,}. Each tried architecture below reports validation r AND train seconds; "
    "prefer ideas that are strong and efficient.\n\n"
    "You may add ### TRAIN: {{...}} for the default harness instead, if you did not write train()."
)


def pear(a, b):
    """Pearson r, averaged over columns when the run predicts several conditions.

    With a multi-condition run both arrays are (N, C). Flattening them would correlate
    condition 0 of one against condition 1 of the other wherever the rows interleave, and
    centring on a single global mean would subtract one cell's offset from the other. The
    per-column mean is the only reduction that means what the single-condition case meant.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.ndim == 2 and b.ndim == 2 and a.shape == b.shape and a.shape[1] > 1:
        return float(np.mean([pear(a[:, j], b[:, j]) for j in range(a.shape[1])]))
    # Refuse rather than ravel. One side (N,C) and the other (N,) is the exact shape of the
    # silent failure this whole function was rewritten to avoid: ravelling scores a
    # C-condition model against one condition's labels, and reports a plausible number for
    # it. Where column 0 is genuinely the right target, the caller has to say so by passing
    # a[:, 0] -- in the open, in a line someone can read.
    if (a.ndim > 1 and a.shape[-1] > 1) != (b.ndim > 1 and b.shape[-1] > 1):
        raise ValueError(
            f"pear() got {a.shape} against {b.shape}: one side is multi-condition and the "
            f"other is not. Select the column you mean explicitly."
        )
    a = a.ravel() - np.mean(a)
    b = b.ravel() - np.mean(b)
    d = (a * a).sum() ** 0.5 * (b * b).sum() ** 0.5
    return float((a * b).sum() / d) if d > 0 else 0.0


def rc(x):  # (B,4,L) ACGT one-hot -> reverse complement
    return x.flip(-1)[:, [3, 2, 1, 0], :]


def _as_target(t):
    """Model output reshaped to match the target: drop ONLY a trailing singleton.

    Bare ``.squeeze()`` drops every size-1 dimension, so it turns a (1, C) batch into (C,) --
    a C-condition batch of one silently becomes one sample of C predictions, which then
    broadcasts against the labels instead of failing. Doing it by hand at each call site is
    how the single-output and multi-output paths drifted apart in the first place.
    """
    return t.squeeze(-1) if t.ndim == 2 and t.shape[-1] == 1 else t


def shift(x, m):  # padded random shift along length
    if m <= 0:
        return x
    import torch

    s = random.randint(-m, m)
    if s == 0:
        return x
    y = torch.zeros_like(x)
    flank = (
        os.environ.get("AL_FLANK_SHIFT") == "1"
    )  # real plasmid bases instead of zeros where the window moves past the insert
    if s > 0:
        y[:, :, s:] = x[:, :, :-s]
        if flank:
            y[:, :, :s] = _flank(x.device, x.dtype)[0][:, -s:]
    else:
        y[:, :, :s] = x[:, :, -s:]
        if flank:
            y[:, :, s:] = _flank(x.device, x.dtype)[1][:, :-s]
    return y


_FLANK_CACHE: dict = {}


def _flank(device, dtype):
    """(upstream tail, downstream head) one-hot (4, N) tensors in ACGT order."""
    key = (str(device), dtype)
    if key not in _FLANK_CACHE:
        import torch

        from albench.arch_search.plasmid_flank import DOWNSTREAM_HEAD, UPSTREAM_TAIL

        def oh(seq):
            t = torch.zeros(4, len(seq), device=device, dtype=dtype)
            for i, c in enumerate(seq):
                t["ACGT".index(c), i] = 1.0
            return t

        _FLANK_CACHE[key] = (oh(UPSTREAM_TAIL), oh(DOWNSTREAM_HEAD))
    return _FLANK_CACHE[key]


class _EMA:
    """Exponential moving average of a model's weights and BN statistics; ``.model`` is the shadow copy that validation and the final model are taken from."""

    def __init__(self, model, decay):
        import copy

        self.decay = float(decay)
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        ms, es = model.state_dict(), self.model.state_dict()
        self._fl = [(ms[k], es[k]) for k in ms if ms[k].dtype.is_floating_point]
        self._int = [(ms[k], es[k]) for k in ms if not ms[k].dtype.is_floating_point]

    def update(self, n):
        import torch

        d = min(self.decay, (1.0 + n) / (10.0 + n))
        with torch.no_grad():
            torch._foreach_lerp_(
                [e for _, e in self._fl], [m.detach() for m, _ in self._fl], 1.0 - d
            )
            for m, e in self._int:
                e.copy_(m)


def _bn_recalc(model, X, dev, amp_on, amp_dt, n=16384, bs=256):
    """Recompute BatchNorm running statistics (cumulative average) of ``model`` on up to n training sequences, both strands, no shift augmentation."""
    import torch

    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return 0
    moms = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    idx = np.random.default_rng(0).permutation(len(X))[: min(n, len(X))]
    model.train()
    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dt, enabled=amp_on):
        for i in range(0, len(idx), bs):
            xb = torch.from_numpy(X[np.sort(idx[i : i + bs])]).to(dev)
            model(xb)
            model(rc(xb))
    for m, mo in zip(bns, moms):
        m.momentum = mo
    model.eval()
    return len(bns)


def build_opt(model, name, lr, wd):
    import torch

    name = (name or "adamw").lower()
    if name == "muon":
        try:
            from muon import SingleDeviceMuonWithAuxAdam

            p2 = [p for p in model.parameters() if p.ndim >= 2 and p.requires_grad]
            p1 = [p for p in model.parameters() if p.ndim < 2 and p.requires_grad]
            groups = [dict(params=p2, use_muon=True, lr=lr, weight_decay=wd, momentum=0.95)]
            if p1:
                groups.append(
                    dict(params=p1, use_muon=False, lr=lr, weight_decay=wd, betas=(0.9, 0.95))
                )
            return SingleDeviceMuonWithAuxAdam(groups), "muon"
        except Exception as e:
            print(f"    [muon unavailable: {e}; falling back to adamw]", flush=True)
            name = "adamw"
    cls = torch.optim.Adam if name == "adam" else torch.optim.AdamW
    return cls(model.parameters(), lr=lr, weight_decay=wd), name


def sample_train(spec, rng=None):
    """Fill missing training HPs with randomly-varied defaults.

    ``rng`` is a ``random.Random`` to draw from. Without it the draws come from a FRESH,
    OS-seeded generator, which is why seeding the global ``random`` module before calling
    this does nothing -- the evoloop adapter's ``EVO_SEED`` did exactly that and its
    docstring's determinism claim was false, so a resumed design could be handed a different
    optimizer from the one its checkpoint was written with.
    """
    if (
        os.environ.get("AL_RECIPE_MODE") == "tuned"
    ):  # every model trains with the same, size-specific recipe (AL_TUNED_RECIPE), the one that makes the reference LegNet strong
        _o, _lr, _wd, _bs, _ep, _sch = os.environ["AL_TUNED_RECIPE"].split(",")
        return {
            "optimizer": _o,
            "lr": float(_lr),
            "weight_decay": float(_wd),
            "batch_size": int(_bs),
            "epochs": int(_ep),
            "lr_schedule": _sch,
        }
    if os.environ.get("AL_RECIPE_MODE") == "fixed":
        # One recipe for every proposal that does not state its own. The default path below
        # draws lr over a 10x range and weight decay over a 1000x range PER MODEL, so eight
        # proposals in a round differ in architecture AND in recipe and the architecture
        # cannot be read off the scores: measured at D=30k, the within-round spread of
        # validation r is ~0.04, several times the 0.008 seed noise. The reference search
        # ran 151 of its 154 recipes at one setting and moved the recipe only as a
        # deliberate, separately-labelled move.
        return {
            "optimizer": spec.get("optimizer", "muon"),
            "lr": float(spec.get("lr", 2e-3)),
            "weight_decay": float(spec.get("weight_decay", 1e-4)),
            "batch_size": int(spec.get("batch_size", 256)),
            "epochs": int(spec.get("epochs", 80)),
            "lr_schedule": spec.get("lr_schedule", "onecycle"),
            "ema_decay": float(spec.get("ema_decay", 0.0)),
        }
    if (
        os.environ.get("AL_RECIPE_MODE") == "harness"
    ):  # the harness assigns the recipe: Muon with a small spread around the settings that every recipe study found equivalent
        r = rng if rng is not None else random.Random()
        return {
            "optimizer": "muon",
            "lr": r.choice([1e-3, 2e-3, 2e-3, 4e-3]),
            "weight_decay": r.choice([1e-4, 1e-4, 3e-4, 1e-3]),
            "batch_size": r.choice([128, 256, 256, 512]),
            "epochs": 80,
            "lr_schedule": r.choice(["onecycle", "onecycle", "cosine"]),
        }
    r = rng if rng is not None else random.Random()
    out = {
        "optimizer": spec.get("optimizer", r.choice(["muon", "muon", "adamw"])),
        "lr": float(spec.get("lr", 10 ** r.uniform(-3.3, -2.3))),
        "weight_decay": float(spec.get("weight_decay", 10 ** r.uniform(-6, -3))),
        "batch_size": int(spec.get("batch_size", r.choice([64, 128, 256]))),
        "epochs": int(spec.get("epochs", 80)),
        "lr_schedule": spec.get("lr_schedule", r.choice(["onecycle", "plateau", "cosine"])),
        # Per-architecture, not harness-wide. Weight averaging is reported to help most where
        # a model overfits most, which is a property of the architecture and its schedule, not
        # of the run -- so forcing one value on every proposal would hide where it pays and
        # confound any architecture comparison made under it. AL_EMA remains the override for
        # a deliberately uniform arm; otherwise a proposal states its own, and most sample 0.
        "ema_decay": float(spec.get("ema_decay", r.choice([0.0, 0.0, 0.0, 0.99, 0.999]))),
    }
    return out


def train_one(
    model,
    Xtr,
    ytr,
    Xva,
    yva,
    tc,
    device="cuda",
    max_sec=900,
    log=print,
    ckpt_dir=None,
    on_epoch=None,
    col_weights=None,
    shift_max=None,
):
    """Train one design; optionally checkpoint every epoch so the run survives being ended.

    ``ckpt_dir`` makes each epoch resumable: the model, optimizer, scheduler, EMA shadow and
    the best state seen so far are written there, and a later call with the same directory
    continues from the last completed epoch instead of starting over. ``on_epoch(ep, vmse,
    best)`` is called after each validation pass and may return ``"stop"`` to end the run and
    keep its score, or ``"pause"`` to leave the run unfinished for a later call to continue.

    Both default to off and the path without them is unchanged, because every result so far
    was produced by it. With them, a design can ask for a short time limit -- which starts
    sooner on a busy cluster, survives preemption on a nice queue, and lets a search give
    GPUs back without losing the work already done.

    ``col_weights`` is a per-condition weight vector for a multi-condition run
    (``albench.core.label_scaling``). Without it the loss is the plain mean squared error
    over every output, which is dominated by whichever condition has the largest spread and
    therefore under-weights the DIFFERENCE between them -- the quantity a two-condition
    library is bought for. The weights average to 1, so the loss keeps its magnitude and
    only the balance between conditions changes; with one output they are all 1.0 and this
    function takes the identical, unweighted path it always did.

    ``shift_max`` is how far the training loop's OWN zero-padded shift may move the window.
    It has no default: unset, it is read from ``AL_SHIFT_MAX`` (that is the env var's name,
    kept so every existing caller and stamp still works), and if that is unset too this
    raises rather than guessing. See ``harness_standard.resolve_shift_max`` for why -- the
    guess it replaces stacked a second +-10 shift on top of WideCrop's in two live arms.
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    # Resolved once, before anything is built: a run that cannot say how it augments should
    # fail in the first second, not after a GPU-hour of plausible-looking training.
    shift_max = resolve_shift_max(shift_max)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    opt, used = build_opt(model, tc["optimizer"], tc["lr"], tc["weight_decay"])
    bs, epochs = tc["batch_size"], tc["epochs"]
    dl = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
        batch_size=bs,
        shuffle=True,
        drop_last=True,
    )
    if tc["lr_schedule"] == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=tc["lr"],
            epochs=epochs,
            steps_per_epoch=max(1, len(dl)),
            cycle_momentum=False,
        )
        per_step = True
    elif tc["lr_schedule"] == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        per_step = False
    else:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
        per_step = False
    # Per-condition weighting, or exactly the unweighted MSE when there is nothing to
    # balance. `_cw` is None whenever the weights are absent or uniform, and every
    # arithmetic path below then reduces to the one that produced every existing number.
    _cw = None
    if col_weights is not None:
        _w = torch.as_tensor(np.asarray(col_weights, np.float32), device=dev)
        if _w.numel() > 1 and not bool(torch.allclose(_w, torch.ones_like(_w))):
            _cw = _w

    if _cw is None:
        lossf = torch.nn.MSELoss()
    else:

        def lossf(p, t):
            return (((p - t) ** 2) * _cw).mean()

    # Precision is set by the harness for every model alike (env AL_PRECISION); a proposal cannot opt in or out, so no model gets a private speed-up.
    prec = os.environ.get("AL_PRECISION", "fp32").lower()
    amp_on = prec in ("fp16", "bf16") and dev.type == "cuda"
    amp_dt = torch.float16 if prec == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda") if (prec == "fp16" and dev.type == "cuda") else None
    if prec == "tf32" and dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    Xva_t = torch.from_numpy(Xva).to(dev)
    yva_t = torch.from_numpy(yva).to(dev)

    def _vmse(v):
        # The number best-epoch selection is on. It uses the SAME weighting as the loss:
        # training on one objective and picking the epoch on another is how a run ends up
        # reporting the best epoch of a thing it was not optimising.
        se = (v - yva_t) ** 2
        return float((se * _cw).mean() if _cw is not None else se.mean())

    best, best_state, bad = np.inf, None, 0
    _nf_run = _nf_total = 0
    # Why the epoch loop ended. Six of eight architectures in one cell reached 5-112 of a
    # requested 300 epochs because they ran out of wall-clock, and nothing in the report said
    # so: `epochs_trained` alone cannot tell a converged run from a guillotined one, and the
    # two were compared against each other twice. Overwritten by whichever branch breaks.
    stop_reason = "completed"
    # The recipe's own value unless AL_EMA pins one for the whole run.
    ema_decay = float(os.environ.get("AL_EMA") or tc.get("ema_decay", 0) or 0)
    ema = _EMA(model, ema_decay) if ema_decay > 0 else None
    ema_n = 0
    t0 = time.time()
    start_ep, _ck = 0, None
    if ckpt_dir:
        _ck = os.path.join(ckpt_dir, "train_one.pt")
        if os.path.exists(_ck):
            # Parse the whole checkpoint BEFORE touching the model, optimizer or scheduler.
            # An earlier version applied them as it went and set start_ep, then failed on the
            # generator state; the fallback reset start_ep but left a scheduler that had
            # already consumed its steps, so the "fresh" run over-stepped and died. A partial
            # restore is worse than no restore.
            try:
                _st = torch.load(_ck, map_location="cpu", weights_only=False)
                _need = ("model", "opt", "best", "bad", "ep")
                if not all(k in _st for k in _need):
                    raise KeyError("checkpoint is missing %s" % [k for k in _need if k not in _st])
                _r = _st.get("rng") or {}
                _tr = _r.get("torch")
                if _tr is not None:  # must be a CPU uint8 tensor whatever it was saved as
                    _tr = torch.as_tensor(_tr, dtype=torch.uint8).cpu()
                # The checkpoint directory is keyed by (round, model index), NOT by the
                # architecture that occupied that slot. Only round `start_rd`'s prompt is
                # cached, so a job requeued during any later round RE-PROPOSES, and the new
                # proposal lands in the same slot as the old one. Measured on 2026-12-30
                # (cell w330rq_preempt_r1, job 4679388 requeued mid-model): the restarted
                # run proposed a different network, load_state_dict raised on the missing
                # keys, and the loop recorded `"status": "failed"` against an architecture
                # that had never been trained -- a false failure in failed_runs.jsonl AND
                # the loss of both the checkpointed model and the new proposal. The longer
                # the per-model cap, the more that costs: at a 900-minute cap the discarded
                # checkpoint is up to fifteen GPU-hours.
                _have = model.state_dict()
                _want = _st["model"]
                _mismatch = [
                    k
                    for k in set(_have) | set(_want)
                    if k not in _have
                    or k not in _want
                    or tuple(_have[k].shape) != tuple(_want[k].shape)
                ]
                if _mismatch:
                    raise KeyError(
                        f"checkpoint belongs to a different architecture "
                        f"({len(_mismatch)} of {len(set(_have) | set(_want))} tensors differ, "
                        f"e.g. {sorted(_mismatch)[:3]})"
                    )
            except Exception as exc:
                log(f"    [checkpoint unreadable ({exc}); starting over]")
                _st = None
            if _st is not None:
                model.load_state_dict(_st["model"])
                opt.load_state_dict(_st["opt"])
                if _st.get("sched") is not None and sched is not None:
                    sched.load_state_dict(_st["sched"])
                if ema is not None and _st.get("ema") is not None:
                    ema.model.load_state_dict(_st["ema"])
                best, bad, start_ep = _st["best"], _st["bad"], _st["ep"] + 1
                best_state = _st.get("best_state")
                if _tr is not None:
                    torch.set_rng_state(_tr)
                if _r.get("cuda") is not None and torch.cuda.is_available():
                    try:
                        torch.cuda.set_rng_state_all(
                            [torch.as_tensor(c, dtype=torch.uint8).cpu() for c in _r["cuda"]]
                        )
                    except Exception:
                        pass  # a device-count change is not worth losing the run over
                if _r.get("numpy") is not None:
                    np.random.set_state(_r["numpy"])
                if _r.get("python") is not None:
                    random.setstate(_r["python"])
                log(f"    [resumed at ep{start_ep}, best {best:.5f}]")
    # A run resumed at or past its last epoch does no iterations, so the loop variable would
    # never be bound and the summary below would raise instead of reporting a finished run.
    ep = start_ep - 1
    for ep in range(start_ep, epochs):
        model.train()
        for xb, yb in dl:
            xb = shift(xb.to(dev), shift_max)  # resolved above; AL_SHIFT_MAX, never a default
            yb = yb.to(dev)
            opt.zero_grad()
            with torch.autocast("cuda", dtype=amp_dt, enabled=amp_on):
                if os.environ.get("AL_RC_MODE", "consistency") == "aug":
                    # oracle-style augmentation: flip half of the samples, one forward pass
                    _flip = torch.rand(xb.shape[0], device=xb.device) < 0.5
                    out = _as_target(model(torch.where(_flip[:, None, None], rc(xb), xb)))
                    out_rc = out
                else:
                    out = _as_target(model(xb))
                    # RC consistency: average fwd + reverse-complement prediction in the loss
                    out_rc = _as_target(model(rc(xb)))
            loss = 0.5 * (lossf(out.float(), yb) + lossf(out_rc.float(), yb))
            if not torch.isfinite(loss):
                if (
                    scaler is not None and os.environ.get("AL_NONFINITE_SKIP") == "1"
                ):  # fp16: skip the batch, give up after 20 in a row
                    _nf_run += 1
                    _nf_total += 1
                    if _nf_run > 20:
                        return (
                            None,
                            {"error": f"non-finite loss ep{ep} (20 batches in a row)"},
                            used,
                        )
                    continue
                return None, {"error": f"non-finite loss ep{ep}"}, used
            _nf_run = 0
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if ema is not None:
                ema_n += 1
                ema.update(ema_n)
            if per_step:
                sched.step()
        model.eval()
        evm = ema.model if ema is not None else model
        with torch.no_grad(), torch.autocast("cuda", dtype=amp_dt, enabled=amp_on):
            vp = torch.cat(
                [
                    (_as_target(evm(Xva_t[i : i + 512])) + _as_target(evm(rc(Xva_t[i : i + 512]))))
                    / 2
                    for i in range(0, len(Xva_t), 512)
                ]
            ).float()
            vmse = _vmse(vp)
        if not per_step:
            sched.step(vmse) if tc["lr_schedule"] == "plateau" else sched.step()
        if vmse < best - 1e-4:
            best, bad = vmse, 0
            best_state = {k: v.detach().clone() for k, v in evm.state_dict().items()}
        else:
            bad += 1
            # AL_PATIENCE (default 8 as before); AL_ONECYCLE_FULL=1: a one-cycle schedule only anneals at its end, so patience never stops it (the time cap below still does)
            if bad >= int(os.environ.get("AL_PATIENCE", "8")) and not (
                os.environ.get("AL_ONECYCLE_FULL") == "1" and tc["lr_schedule"] == "onecycle"
            ):
                stop_reason = "early_stop"
                break
        if _ck:
            # Written to a temporary name and moved, so a job killed mid-write leaves the
            # previous epoch's checkpoint intact rather than an unreadable one.
            _tmp = _ck + ".part"
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict() if sched is not None else None,
                    "ema": ema.model.state_dict() if ema is not None else None,
                    "best": best,
                    "bad": bad,
                    "ep": ep,
                    "best_state": best_state,
                    # Without the generator states a resumed run shuffles and drops out
                    # differently from the run it continues, so it would not land where an
                    # uninterrupted run lands -- which is the one property resume must have.
                    "rng": {
                        "torch": torch.get_rng_state().cpu().to(torch.uint8),
                        "cuda": torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else None,
                        "numpy": np.random.get_state(),
                        "python": random.getstate(),
                    },
                },
                _tmp,
            )
            os.replace(_tmp, _ck)
        if on_epoch is not None:
            _say = on_epoch(ep, vmse, best)
            if _say == "stop":
                log(f"    [asked to stop at ep{ep}]")
                stop_reason = "asked_to_stop"
                break
            if _say == "pause":
                # Unfinished on purpose: the caller will start this run again and the
                # checkpoint above carries it on. Returning no model says so.
                log(f"    [pausing at ep{ep}; checkpoint kept]")
                return (
                    None,
                    {
                        "paused": True,
                        "stop_reason": PAUSED,
                        "epochs_trained": ep + 1,
                        "epochs_requested": epochs,
                        "time_cap_s": max_sec,
                        "best_val_mse": best,
                        "shift_max_used": int(shift_max),
                    },
                    used,
                )
        if time.time() - t0 > max_sec:
            log(f"    [time cap {max_sec}s hit at ep{ep} of {epochs} requested]")
            stop_reason = "time_cap"
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    extra = {}
    if best_state is not None and os.environ.get("AL_BN_RECALC") == "1":
        extra["val_mse_before_bn_recalc"] = best
        extra["bn_layers_recalculated"] = _bn_recalc(model, Xtr, dev, amp_on, amp_dt)
        with torch.no_grad(), torch.autocast("cuda", dtype=amp_dt, enabled=amp_on):
            vp = torch.cat(
                [
                    (
                        _as_target(model(Xva_t[i : i + 512]))
                        + _as_target(model(rc(Xva_t[i : i + 512])))
                    )
                    / 2
                    for i in range(0, len(Xva_t), 512)
                ]
            ).float()
        best = _vmse(vp)
    if ema is not None:
        extra["ema_decay"] = ema_decay
    if _nf_total:
        extra["nonfinite_skipped"] = _nf_total
    if _cw is not None:
        # best_val_mse is then the WEIGHTED mean squared error, not the plain one, so a
        # reader comparing it with a run that had no weighting has to know. Saying so in the
        # artefact is cheaper than a footnote nobody reads.
        extra["loss_col_weights"] = [float(x) for x in _cw.detach().cpu().numpy()]
        extra["val_mse_is_weighted"] = True
    return (
        model,
        {
            "best_val_mse": best,
            "epochs_trained": ep + 1,
            # The three facts that make a truncated run self-evident instead of inferable.
            # `epochs_requested` is what the recipe asked for; `truncated_by_time` is the
            # one comparison a reader should never have to do by hand.
            "epochs_requested": epochs,
            "time_cap_s": max_sec,
            "stop_reason": stop_reason,
            "truncated_by_time": stop_reason == "time_cap",
            "optimizer_used": used,
            # What the TRAINING LOOP actually passed to `shift()`, not what someone meant to
            # set. The stamp proves the environment; this proves the code path, and the two
            # disagreeing is precisely the failure that produced it (a stamp copied from
            # ar195 while the loop ran on an inherited default of 10).
            "shift_max_used": int(shift_max),
            **extra,
        },
        used,
    )


def predict_rc(model, X):  # RC-averaged prediction
    import torch

    dev = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            xb = torch.from_numpy(X[i : i + 512]).to(dev)
            # squeeze() with no argument also collapses a (1,C) final batch into (C,),
            # which then fails to concatenate with the (512,C) blocks before it. Dropping
            # only a trailing singleton is correct for one output and for several.
            p = (_as_target(model(xb)) + _as_target(model(rc(xb)))) / 2
            out.append(p.cpu().numpy())
    return np.concatenate(out)


import builtins as _bi  # noqa: E402  (after the sys.path setup)

_SAFE_BUILTINS = {
    k: getattr(_bi, k)
    for k in (
        "range len enumerate zip min max sum abs int float bool str bytes list dict tuple set "
        "frozenset sorted reversed map filter any all round pow print isinstance issubclass super "
        "getattr setattr hasattr delattr type object Exception ValueError RuntimeError TypeError "
        "KeyError IndexError StopIteration slice iter next repr format divmod complex callable id "
        "True False None NotImplemented"
    ).split()
    if hasattr(_bi, k)
}
from albench.arch_search.validate import (  # noqa: E402  (after the sys.path setup)
    ALLOWED_IMPORTS as _ALLOWED,
)


def _gated_import(name, *a, **k):
    import importlib

    if name.split(".")[0] not in {i.split(".")[0] for i in _ALLOWED}:
        raise ImportError(f"import of {name!r} not permitted")
    return importlib.__import__(name, *a, **k)


def extract_train(src):
    """Return the model-written train() if the source defines one and is AST-safe, else None."""
    if static_check(src):  # non-None = unsafe
        return None
    import math
    import random

    import numpy
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    sb = dict(_SAFE_BUILTINS)
    sb["__import__"] = _gated_import
    ns = {
        "__builtins__": sb,
        "torch": torch,
        "nn": nn,
        "F": F,
        "np": numpy,
        "numpy": numpy,
        "math": math,
        "random": random,
    }
    try:
        exec(compile(src, "<gen-train>", "exec"), ns)  # noqa: S102 (AST-checked + sandboxed builtins)
    except Exception:
        return None
    t = ns.get("train")
    return t if callable(t) else None


def run_full_control(tfn, model, Xtr, ytr, Xva, yva, cap_s):
    """Run a model-written train() under a hard wall-clock cap (SIGALRM)."""
    import signal

    class _TO(Exception):
        pass

    def _h(sig, frm):
        raise _TO()

    old = signal.signal(signal.SIGALRM, _h)
    signal.alarm(int(cap_s * 1.3))
    try:
        m = tfn(model, Xtr, ytr, Xva, yva, "cuda", cap_s)
        return (
            (m if m is not None else model),
            # A model-written train() owns its own loop, so the loop cannot say how many
            # epochs it asked for or whether it stopped itself. Record the cap it was given
            # and say plainly that the rest is unknown, rather than leaving fields absent and
            # letting a reader read their absence as "ran to completion".
            {
                "best_val_mse": None,
                "epochs_trained": None,
                "time_cap_s": cap_s,
                # UNKNOWN is a value, not an absence: a reader must be able to tell
                # "did not hit the cap" from "nobody can say". See run_status.
                "stop_reason": UNKNOWN,
            },
            "model_train",
        )
    except _TO:
        return None, {"error": "full-control train() exceeded hard cap"}, "model_train"
    except Exception as e:
        return (
            None,
            {"error": f"model train() failed: {type(e).__name__}: {str(e)[:80]}"},
            "model_train",
        )
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


STYLE_EXPLORE = (
    "EXPLORATION STYLE: be bold. Spend most of your proposals on structurally different ideas that the history does not yet contain "
    "(different block types, receptive-field layouts, pooling, attention placement, heads, widths and depths), not small variations of the current best. "
    "Each proposal should differ from the others and from earlier ones in more than one design choice, while still being a model you expect to train well."
)
STYLE_REFLECT = (
    "REFLECTION STYLE: before the proposals, write one short paragraph that starts with the word REFLECTION: and states what the results so far show about which design "
    "choices raise or lower validation Pearson r (cite specific earlier ideas and their scores) and which hypotheses are still untested. Then give the proposals, "
    "chosen to test those hypotheses."
)


def _style_parts(args, lessons):
    st = getattr(args, "style", "none")
    parts = []
    if "explore" in st:
        parts.append(STYLE_EXPLORE)
    if "reflect" in st:
        parts.append(STYLE_REFLECT)
        if lessons:
            parts.append(
                "YOUR EARLIER REFLECTIONS (oldest first):\n"
                + "\n".join(f"- {x}" for x in lessons[-5:])
            )
    return parts


FLANK_NOTE = (
    "INPUT CONTEXT: x has length L = {L}: the 200-bp variable insert in the centre plus {F} real bases of the constant plasmid sequence on EACH side. "
    "The assay and the oracle that labels the sequences see the insert inside this plasmid, so a motif that spans the insert boundary is part of the label; the flank bases are identical for every "
    "sequence. During training the window is shifted by up to +-{S} bases over real sequence; evaluation uses the centred window. Write the architecture for any L divisible by 8: do not hard-code 200 "
    "or {L} (use global or adaptive pooling and operations that do not depend on the length). A model that cannot run at L = {L} is discarded."
)


FLANK_NOTE_FIXED = (
    "INPUT CONTEXT: x has length L = {L} for every model in this study, fixed by the harness and never changed: the 200-bp variable insert in the centre plus {F} real bases of the constant plasmid sequence on EACH side. "
    "The assay and the oracle that labels the sequences see the insert inside this plasmid, so a motif that spans the insert boundary is part of the label; the flank bases are identical for every sequence. "
    "During training the window is shifted by up to +-{S} bases over real sequence; evaluation uses the centred window. Because L is fixed you may use position-specific designs sized for L "
    "(position-resolved readouts, fixed windows, learned positional parameters); you are free to explore any architecture."
)

REFERENCE_LEGNET_NOTE = (
    "REFERENCE: THE PUBLISHED MPRA-LegNet (the standard baseline for this task), written to this contract. A model of this kind trained by this harness on this training set reaches the validation r given with it. "
    "It has about 1.3 million parameters; whether a larger or a smaller model is better can depend on the training-set size (in a first test, doubling the channel widths of our earlier configurations at 100k sequences changed the genomic-test r by -0.002 to +0.004, within noise), so capacity is worth testing, not assuming. It is a starting point and a bar, not a template: the goal is a set of strong architectures that differ from each other and from it, so propose different designs as well as improvements of it.\n```python\n"
)


MINIMAL_GUIDANCE = (
    "WHAT EARLIER SEARCHES ON THIS TASK SHOWED (facts, not instructions):\n"
    "- The ensemble of your models is what is scored, so a model whose predictions are decorrelated from the best ones is worth more than a slightly better copy of a design that is already trained "
    "(a 0.002 gain on a near-duplicate adds nothing to the ensemble).\n"
    "- Convolutional models, most often with squeeze-excitation blocks, have been the strongest family: validation Pearson 0.77 to 0.82 at this size. Pure transformer, MLP-mixer, spectral or wavelet "
    "and hand-built motif-grammar models have scored clearly lower (0.43 to 0.74), as have models that discard position entirely.\n"
    "- Reverse-complement and shift augmentation are applied for you and the input includes real plasmid context (see below); do not re-implement them.\n"
    "- Retraining the same design with another seed moves its validation Pearson by about 0.005 to 0.01: do not read a smaller gap between two designs as real."
)


OPEN_GUIDANCE = (
    "WHAT EARLIER SEARCHES ON THIS TASK SHOWED (facts, not instructions):\n"
    "- The ensemble of your models is what is scored, so a model whose predictions are decorrelated from the best ones is worth more than a slightly better copy of a design that is already trained "
    "(a 0.002 gain on a near-duplicate adds nothing to the ensemble).\n"
    "- No architecture family is known to be best on this task; unusual mechanisms have not been ruled out, so look widely before refining.\n"
    "- Reverse-complement and shift augmentation are applied for you and the input includes real plasmid context (see below); do not re-implement them.\n"
    "- Retraining the same design with another seed moves its validation Pearson by about 0.005 to 0.01: do not read a smaller gap between two designs as real."
)


def _round_note(args, rd, cap_min, lessons=()):
    """Per-round prompt note. Default (no --guidance) is byte-identical to the old behaviour."""
    n_out = int(getattr(args, "n_out", 1))
    # Measured at D=30k: 326 models, median 450k params trained in 364 s against a 120-min
    # cap, and NOT ONE hit the cap. The reference searches on this task converge at a median
    # of 3.1M params and up to 9.7M. The loop is not being throttled -- it is proposing
    # models an order of magnitude too small and leaving ~95% of its budget unused, which is
    # the likeliest single cause of the 0.03-0.05 gap to the tuned reference.
    size_push = (
        "\n\nSIZE AND BUDGET. Models on this task that reach the best scores run 3M-10M "
        "parameters and train for 70-120 epochs. Recent proposals here have averaged under "
        "500k parameters and finished in a twentieth of the time allowed, so the budget is "
        "NOT the constraint -- capacity is. Propose wider and deeper than feels necessary; "
        "a model that uses most of its time budget is the intent, not a risk."
    )

    base = (FULL_NOTE if args.full_control else TRAIN_NOTE).format(
        max_min=cap_min,
        max_params=args.max_params,
        seq_len=args.seq_len,
        y_shape=("(N,)" if n_out == 1 else f"(N,{n_out})"),
    )
    if n_out > 1:
        base += (
            f"\n\nTHIS RUN PREDICTS {n_out} CONDITIONS AT ONCE. ytr/yva are (N,{n_out}) and your "
            f"model MUST return shape (batch,{n_out}) -- not (batch,) and not (batch,1). The "
            f"final layer has to be nn.Linear(..., {n_out}), and do NOT call .squeeze() on the "
            f"output: a model that returns one column dies on a broadcast error against the "
            f"(batch,{n_out}) target and its whole training run is wasted. The score is the mean "
            f"Pearson r over "
            f"the {n_out} columns AND the r of their DIFFERENCE, which is the harder quantity: a "
            "model can predict both columns well and still predict their difference badly, "
            "because the difference has far less variance than either column. Architectures "
            "that share a trunk and branch late tend to do better on the difference than two "
            "independent towers, since correlated errors cancel in the subtraction."
        )
    if getattr(args, "wide", False):
        base += "\n\n" + (
            FLANK_NOTE_FIXED if getattr(args, "fixed_length", False) else FLANK_NOTE
        ).format(L=200 + 2 * args.ctx_F, F=args.ctx_F, S=args.ctx_S)
    ctx = ""
    if getattr(args, "context_file", ""):
        ctx = (
            open(args.context_file).read().strip()
        )  # pre-built cross-D hand-off (see scripts/analysis/make_ladder_context.py)
    base += size_push
    sp = _style_parts(args, lessons)
    if args.guidance not in ("known_good", "minimal", "open"):
        return "\n\n".join(([ctx] if ctx else []) + sp + [base])
    parts = [
        {"minimal": MINIMAL_GUIDANCE, "open": OPEN_GUIDANCE}.get(args.guidance, KNOWN_GOOD)
    ] + ([ctx] if ctx else [])
    if getattr(args, "target_val", 0):
        parts.append(
            f"TARGET: models with validation Pearson r of about {args.target_val:.3f} have been trained on this task at this training-set size."
        )
    elif getattr(args, "target_delta", 0) and getattr(args, "baseline_file", ""):
        import re as _re

        try:
            _b = float(
                _re.search(
                    r"validation Pearson r = ([0-9]+[.][0-9]+)", open(args.baseline_file).read()
                ).group(1)
            )
            parts.append(
                f"TARGET: models with validation Pearson r of about {_b + args.target_delta:.3f} (a little above a well-tuned convolutional baseline) have been trained on this task at this training-set size."
            )
        except Exception:
            pass
    if getattr(args, "reference_legnet", False) and rd >= getattr(args, "reference_from_round", 0):
        from albench.arch_search.mpra_legnet_ref import SOURCE as LEGNET_SRC

        bl = (
            open(args.baseline_file).read().strip() + "\n\n"
            if getattr(args, "baseline_file", "")
            else ""
        )
        parts.append(bl + REFERENCE_LEGNET_NOTE + LEGNET_SRC + "```")
    elif getattr(args, "baseline_file", "") and not getattr(args, "reference_legnet", False):
        parts.append(open(args.baseline_file).read().strip())
    if args.phase_split and rd < args.phase_split:
        parts += [
            PHASE_EXPLOIT,
            "REFERENCE IMPLEMENTATION (a LegNet-style network that trains in this harness; copy or "
            "modify it):\n```python\n" + REFERENCE_SRC + "```",
        ]
    elif args.phase_split:
        parts.append(PHASE_EXPLORE)
    if args.ensemble_aware:
        parts.append(ENSEMBLE_NOTE)
    parts += sp
    parts.append(base)
    return "\n\n".join(parts)


def _env_snapshot() -> dict:
    """Python, framework and package versions as they are at this moment.

    Recorded once per run because nothing else in the output says which torch trained the models,
    and a reader rebuilding a model from the deposited code needs it.
    """
    import platform

    pkgs = {}
    for name in ("torch", "numpy", "scipy", "sklearn", "pandas"):
        try:
            mod = __import__(name)
            pkgs[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            continue
    fw = f"PyTorch {pkgs['torch']}" if "torch" in pkgs else "not_reported"
    return {"python": platform.python_version(), "framework": fw, "packages": pkgs}


def _record_failure(out_dir, proposal: dict, reason: str, **extra) -> None:
    """Append one line to ``failed_runs.jsonl``: a proposal that was never scored, with its code.

    A failed run is as much a result as a trained one -- it says which designs the harness cannot
    build or train -- and until now it survived only in the printed log, so the code that failed
    was lost. One line per failure, appended, so a requeue never rewrites earlier ones.
    """
    row = {
        "status": "failed",
        "reason": reason,
        "idea": proposal.get("idea", ""),
        "why": proposal.get("why", ""),
        "source": proposal.get("source", ""),
        **extra,
    }
    try:
        with open(Path(out_dir) / "failed_runs.jsonl", "a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
    except OSError:  # a lost failure record must never take the run down
        pass


def main():
    ap = argparse.ArgumentParser()
    # Not required any more, and required_by task below. A --task yeast run with no corpus
    # takes the study's default: the two-condition glucose/glycerol corpus at --D, with
    # MEASURED de Boer labels. The human path still demands one, because it has no single
    # default pool to fall back on.
    ap.add_argument(
        "--reservoir_cache",
        default=None,
        help="the training pool. Required for --task k562. For --task yeast the default is "
        "the measured two-condition corpus at --D inside the yeast_corpus asset "
        "(pair_GluGly_d{D}.npz).",
    )
    ap.add_argument("--D", type=int, default=30000)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--per_round", type=int, default=4)
    ap.add_argument("--seq_len", type=int, default=200)
    # Which organism's data path to run. This used to be implicit -- every loader below was
    # human K562 and a yeast pool passed as --reservoir_cache produced a full run of
    # meaningless test numbers without crashing and without a warning. It is a flag and not
    # an inference from the pool, because a pool that is not stamped would then pick the path
    # by guesswork, and the guess that goes wrong is the silent one.
    ap.add_argument(
        "--task",
        default="k562",
        choices=["k562", "yeast"],
        help="k562: the human data path (200-bp insert, chr holdout, V0c, 18 K562 eval sets). "
        "yeast: albench/yeast (150-bp DREAM window, measured validation, DREAM eval panel). "
        "A --task yeast run never falls back to the human chr19/21/X validation set: with no "
        "--val_cache it takes the yeast validation asset whose column count matches the "
        "corpus (two-condition glucose/glycerol by default).",
    )
    ap.add_argument(
        "--no_test_sets",
        action="store_true",
        help="skip the eval panel entirely and select on validation alone. Useful to get a "
        "run moving before a panel exists; every test_* number is then simply absent rather "
        "than wrong.",
    )
    ap.add_argument("--max_params", type=int, default=40_000_000)
    # How many conditions the model predicts at once. THE POOL DECIDES: left unset, this
    # takes the training pool's label-column count, so pointing the loop at the two-condition
    # glucose/glycerol corpus gives a two-output run without a second flag to forget. Passed
    # explicitly, it is checked against the pool and a disagreement is refused up front
    # rather than surfacing as a broadcast error 20 GPU-minutes into training.
    ap.add_argument(
        "--n_out",
        type=int,
        default=None,
        help="number of conditions predicted at once. Default: whatever the pool has "
        "(1 for a single-condition corpus, 2 for the glucose/glycerol pair).",
    )
    # WHICH KIND OF LABEL the search trains on. Yeast only, because yeast is where the two
    # kinds both exist: the de Boer glucose/glycerol MEASUREMENTS and the ye43 oracle's
    # predictions. The default is `measured`, and that is a decision rather than a
    # convenience -- see albench/yeast/standard.ARCH_SEARCH_LABEL_SOURCE. An oracle-labelled
    # search is still supported and says so in every artefact it writes.
    ap.add_argument(
        "--label_source",
        default=None,
        choices=["measured", "oracle"],
        help="yeast only: which kind of labels the search may train on. Default 'measured' "
        "(real de Boer / DREAM expression values). 'oracle' runs on an oracle-labelled pool "
        "instead. The corpus's stamp must agree, the validation set must come from the same "
        "source, and both are written into every model's meta so the two cannot be mixed or "
        "compared by accident.",
    )
    ap.add_argument(
        "--mixed_label_sources",
        action="store_true",
        help="yeast only: allow a validation set from the other label source than the "
        "training corpus. It is a real case -- an oracle-labelled generated pool has no "
        "oracle-labelled validation set, only the measured DREAM one -- and it is not the "
        "default, because the quiet version of it selects models on a different "
        "experiment's numbers. Every artefact is then stamped "
        "label_source='mixed(train=...,val=...)' instead of a bare source.",
    )
    # Whether the loss is balanced across conditions. 'auto' = balance a multi-condition
    # run, leave a single-condition run exactly as it was, which is why this cannot move a
    # human number. See albench/core/label_scaling.py for the arithmetic and for why the
    # weights are relative (mean 1) rather than a z-score of the targets.
    ap.add_argument(
        "--loss_standardize",
        default="auto",
        choices=["auto", "on", "off"],
        help="balance the training loss across conditions by weighting each one by 1/var of "
        "its training column (weights rescaled to mean 1, so the loss magnitude and hence "
        "the effective learning rate are unchanged). auto: on for a multi-condition --task "
        "yeast run, off otherwise -- including for a human multi-condition run, whose "
        "existing numbers were produced unweighted. 'on' applies it to any task. "
        "A run's choice is stamped in each model's meta and in the out_dir, and a resumed "
        "run that disagrees with the models already there is refused.",
    )
    ap.add_argument(
        "--requeue",
        action="store_true",
        help="stop-and-reload: checkpoint every epoch and, on SIGUSR1 (slow_nice "
        "preemption or an approaching wall limit, via sbatch --signal=B:USR1@300), pause "
        "the model at the next epoch boundary and `scontrol requeue` the job. --resume "
        "already rebuilt the history from out_dir, but the model being trained when the "
        "job was evicted was lost and started over; this keeps it.",
    )
    ap.add_argument(
        "--strict_cap",
        action="store_true",
        help="honour --base_cap_min below the measured requirement; truncated models are "
        "then recorded with stop_reason=time_cap and are not comparable with converged ones",
    )
    ap.add_argument(
        "--base_cap_min",
        type=float,
        default=None,
        help="per-model wall cap in H100-equivalent minutes; raised to what --D needs "
        "unless --strict_cap. Omit it for the measured, D-scaled budget",
    )  # per-model cap, H100-equiv min (x2.5 on V100)
    ap.add_argument(
        "--model_max_min", type=float, default=None
    )  # back-compat: flat per-model cap (no GPU scale)
    ap.add_argument("--full_control", action="store_true")  # model writes the whole training loop
    ap.add_argument("--budget_hours", type=float, default=40.0)  # per-cell total train budget
    ap.add_argument(
        "--guidance", default="none", choices=["none", "known_good", "minimal", "open"]
    )  # prior knowledge block in the prompt
    ap.add_argument(
        "--phase_split", type=int, default=0
    )  # rounds < split: build on known-good; after: explore wider (0 = off)
    ap.add_argument(
        "--ensemble_aware", action="store_true"
    )  # tell the proposer the deploy metric is an ensemble
    ap.add_argument(
        "--context_file", default=""
    )  # text block with results from a smaller dataset size (cross-D context)
    ap.add_argument(
        "--style", default="none", choices=["none", "explore", "reflect", "explore_reflect"]
    )  # extra prompt persona; none = unchanged prompt
    ap.add_argument(
        "--resume", action="store_true"
    )  # rebuild history from out_dir and continue (safe under requeue)
    ap.add_argument(
        "--loop", default="single", choices=["single", "agent"]
    )  # agent = multi-agent proposer/coder/reflector loop (albench/arch_search/agent_loop.py)
    ap.add_argument(
        "--agent_cfg", default=""
    )  # agent loop only: JSON object or path (stages, repairs, ...)
    ap.add_argument(
        "--val_cache",
        default="",
        help="npz (sequences, oracle_labels, oracle_id) replacing the chr19/21/X validation set for early stopping, val_pred, val_labels and proposer feedback; default empty = unchanged behaviour",
    )
    ap.add_argument(
        "--flank_ctx",
        type=int,
        default=-1,
        help="F real plasmid bases of input context on each side of the 200-bp insert (shift over real bases); -1 = off",
    )
    ap.add_argument(
        "--reference_from_round",
        type=int,
        default=0,
        help="show the reference LegNet code and baseline only from this round on (0 = every round)",
    )
    ap.add_argument(
        "--target_val",
        type=float,
        default=0.0,
        help="optional known-achievable validation r stated in the prompt (0 = off)",
    )
    ap.add_argument(
        "--target_delta",
        type=float,
        default=0.0,
        help="state a target = the in-run baseline validation r + this delta (needs the baseline, i.e. --reference_legnet; 0 = off)",
    )
    ap.add_argument(
        "--reference_legnet",
        action="store_true",
        help="show the proposer the published MPRA-LegNet (as a bar and a starting point)",
    )
    ap.add_argument(
        "--baseline_file",
        default="",
        help="text file appended to the guidance block (e.g. the baseline's validation r on this training set)",
    )
    ap.add_argument(
        "--fixed_length",
        action="store_true",
        help="with --flank_ctx: the input length is fixed by the harness, position-specific designs are allowed",
    )
    ap.add_argument(
        "--no_context",
        action="store_true",
        help="train on the bare 200-bp insert (an experiment that deliberately differs from the standard: 20 real flank bases each side, shift +-10)",
    )
    ap.add_argument(
        "--length_agnostic",
        action="store_true",
        help="with context: ask for length-agnostic architectures instead of telling the proposer the length is fixed",
    )
    ap.add_argument(
        "--shift_max",
        type=int,
        default=-1,
        help="+-shift of the training window with --flank_ctx (default 10); -1 = off",
    )
    ap.add_argument(
        "--harness_shift_max",
        type=int,
        default=None,
        help="OVERRIDE the training loop's own zero-padded shift (AL_SHIFT_MAX). Leave it "
        "unset: the value follows the task's standard (0 with --flank_ctx, because WideCrop "
        "already shifts over real bases; 0 for --task yeast; 10 on the bare insert). A run "
        "that passes this is deliberately non-standard and says so in its stamp.",
    )
    ap.add_argument(
        "--elites",
        type=int,
        default=0,
        help="print this many of the best architectures as SOURCE and ask for single-change "
        "edits of them (0 = off, the shape every earlier result was produced with)",
    )
    ap.add_argument(
        "--local_share",
        type=str,
        default="0.25:0.60",
        help="with --elites: fraction of each round's proposals that must be edits of an "
        "elite, as start:end over the model budget (the reference search anneals 25%% -> 60%%)",
    )
    args = ap.parse_args()

    from scaling_hp_search import _atomic_savez, _atomic_write_text

    os.makedirs(args.out_dir, exist_ok=True)
    import torch as _t

    gpu = _t.cuda.get_device_name(0) if _t.cuda.is_available() else "cpu"
    # The cap now mentions D. It used to be a flat 20 H100-minutes whatever the training
    # set size, so the same number governed D=10k and D=300k, where one epoch costs
    # thirty times as much -- which is how six of eight architectures in one arm reached
    # 5-112 of a requested 300 epochs. --model_max_min is still an absolute override and
    # is honoured as given.
    if args.model_max_min is not None and args.base_cap_min is None:
        cap_min = args.model_max_min
        print(
            f"  GPU={gpu} -> per-model cap={cap_min:.0f}min (--model_max_min, as given)", flush=True
        )
    else:
        cap_min = per_model_cap_min(args.D, gpu, args.base_cap_min or 0.0, strict=args.strict_cap)
    print(
        f"  GPU={gpu} ({gpu_class(gpu)}) D={args.D:,} -> per-model cap={cap_min:.0f}min; "
        f"full_control={args.full_control}",
        flush=True,
    )

    # Stop-and-reload. The handler only sets a flag: the one safe place to stop is between
    # epochs, where train_one has just written its checkpoint. See orchestration/dispatcher,
    # which emits --signal=B:USR1@300 and the forwarding trap for commands that opt in.
    _pause_now = {"flag": False}
    if args.requeue:
        import signal as _signal

        def _on_usr1(_sig, _frm):
            _pause_now["flag"] = True
            print("  [USR1] pausing at the next epoch boundary and requeueing", flush=True)

        _signal.signal(_signal.SIGUSR1, _on_usr1)

    def _requeue_self() -> None:
        jid = os.environ.get("SLURM_JOB_ID")
        if not jid:
            print("  [requeue] no SLURM_JOB_ID; exiting so a scheduler can resubmit", flush=True)
            return
        import shutil
        import subprocess

        # `scontrol` is not on every node's default PATH; the cluster keeps it under
        # /cm/shared/apps/slurm/current/bin, and a requeue that silently did nothing would
        # end the job exactly as the eviction would have.
        exe = shutil.which("scontrol") or "/cm/shared/apps/slurm/current/bin/scontrol"
        rc = subprocess.run([exe, "requeue", jid], check=False).returncode
        if rc != 0:
            print(f"  [requeue] {exe} requeue {jid} failed (rc={rc})", flush=True)
            return
        print(f"  [requeue] job {jid} requeued; checkpoints kept", flush=True)

    # ---- data path, by task -------------------------------------------------------
    # Everything below used to be the human path unconditionally. A yeast pool ran through
    # it happily: human 200-mers one-hot at the yeast length, human eval sets scored against
    # a yeast-trained model, meaningless numbers in labels.npz and in every test metric, no
    # crash and no warning. Selection would still have been correct (it is on validation), so
    # the run would have looked fine and every reported number would have been nonsense.
    yeast = args.task == "yeast"
    if not yeast and not args.reservoir_cache:
        raise SystemExit(
            "--reservoir_cache is required for --task k562: the human path has no single "
            "default pool. (A --task yeast run may omit it and take the measured "
            "two-condition corpus at --D.)"
        )
    if not yeast and args.label_source:
        raise SystemExit(
            "--label_source is a yeast flag. The human path has one label space, the "
            "oracle_v3 predictions, and load_chr_train_pool already refuses anything else."
        )
    if yeast:
        from albench.yeast.data import (
            default_corpus,
            default_val_cache,
            load_corpus,
            load_eval_panel,
            load_validation,
            run_label_source,
        )
        from albench.yeast.encoding import onehot as yeast_onehot
        from albench.yeast.standard import (
            ARCH_SEARCH_LABEL_SOURCE,
            PANEL_CONDITION,
            PANEL_CONDITION_COLUMN,
        )
        from albench.yeast.standard import CHANNELS as Y_CH
        from albench.yeast.standard import INPUT_LEN as Y_LEN

        if args.flank_ctx >= 0 or args.shift_max >= 0:
            raise SystemExit(
                "--flank_ctx/--shift_max are the HUMAN input standard (20 real plasmid bases "
                "each side of a 200-bp insert, shifted +-10). The yeast construct has 223 "
                "real bases in total and its variable region sits at a fixed distance from "
                "the TATA box; see albench/yeast/standard.py. Drop both flags."
            )
        # Which condition column the single-condition eval panel scores, taken from the
        # yeast standard rather than written as 0 twice: the message printed below and the
        # column actually scored have to be the same thing, or the artefact lies about
        # itself. Human: K562 is column 0 by the loader's own convention.
        panel_col = PANEL_CONDITION_COLUMN
        # THE SEARCH TRAINS ON REAL EXPERIMENTAL LABELS BY DEFAULT. A model shape found
        # against measured de Boer expression transfers to the oracle-labelled landscape
        # with small but tolerable variance, and waiting for oracle labelling before
        # searching is not worth the delay. It also removes a blocker outright: the ye43
        # oracle predicts ONE condition, so an oracle-labelled yeast search cannot be run on
        # the contrast objective at all, while the measured glucose/glycerol pair can.
        # In-silico experiments still use oracle labels -- a generated sequence has no
        # measurement -- so the two are not like-for-like, and that is what the stamp below
        # is for. albench/yeast/standard.ARCH_SEARCH_LABEL_SOURCE.
        if not args.label_source:
            args.label_source = ARCH_SEARCH_LABEL_SOURCE
        if not args.reservoir_cache:
            args.reservoir_cache = str(default_corpus(args.D))
            print(f"  --reservoir_cache not given; using {args.reservoir_cache}", flush=True)
        tr_s, tr_y, _cm = load_corpus(
            args.reservoir_cache, args.D, require_label_source=args.label_source
        )
        # The corpus decides how many conditions there are, and the validation set follows
        # it. With no --val_cache this never reaches for the human chr19/21/X default: it
        # resolves the yeast validation asset with the matching column count, which for the
        # study's default two-condition corpus is the glucose/glycerol set. Passed
        # explicitly, a mismatched one is refused by name -- the architecture search must not
        # be able to train on two conditions and select on one.
        if not args.val_cache:
            args.val_cache = str(default_val_cache(_cm["n_label_cols"]))
            print(f"  --val_cache not given; using {args.val_cache}", flush=True)
        va_s, va_y, _vc = load_validation(
            args.val_cache,
            train_seqs=tr_s,
            n_cols=_cm["n_label_cols"],
            require_label_source=None if args.mixed_label_sources else _cm["label_source"],
        )
        run_src = run_label_source(_cm["label_source"], _vc["label_source"])
        print(
            f"  task=yeast corpus={_cm['path']} labels={_cm['label_id']} "
            f"({_cm['label_source']}) n={_cm['n']:,} "
            f"cols={_cm['n_label_cols']} ({', '.join(_cm['conditions'])}) "
            f"val={_vc['path']} labels={_vc['label_id']} ({_vc['label_source']}) "
            f"n={_vc['n']:,} cols={_vc['n_label_cols']}",
            flush=True,
        )
        # One run, one label source, written down where a resumed or extended run has to
        # agree with it. Models in one out_dir are ranked against each other; half of them
        # trained on measurements and half on oracle predictions is a leaderboard of two
        # different experiments, and nothing in the per-model numbers would say so.
        _ls_file = Path(args.out_dir) / "label_source.json"
        _ls_now = {
            "label_source": run_src,
            "corpus_label_id": _cm["label_id"],
            "val_label_id": _vc["label_id"],
        }
        if _ls_file.exists():
            _ls_was = json.loads(_ls_file.read_text())
            if _ls_was.get("label_source") != _ls_now["label_source"]:
                raise SystemExit(
                    f"{args.out_dir} already holds models trained on "
                    f"{_ls_was.get('label_source')!r} labels ({_ls_was.get('corpus_label_id')}) "
                    f"and this run would add {_ls_now['label_source']!r} ones "
                    f"({_ls_now['corpus_label_id']}). The two are not comparable and the "
                    f"leaderboard ranks them against each other. Use a fresh --out_dir."
                )
        else:
            _atomic_write_text(_ls_file, json.dumps(_ls_now, indent=2))
        if _cm["n_label_cols"] > 1:
            print(
                f"  two-condition run: the DREAM eval panel is measured in {PANEL_CONDITION} "
                f"only, so every test_* number scores column {panel_col}; the "
                f"contrast endpoint r2_diff x var(diff) is on the validation set",
                flush=True,
            )
        if args.no_test_sets:
            tests = {}
        else:
            tests = load_eval_panel()
            print(
                "  yeast eval panel: "
                + ", ".join(f"{k}={len(v[0]):,}" for k, v in tests.items())
                + "  (measured DREAM labels; there is NO out-of-distribution set here)",
                flush=True,
            )
        # The human run reports a held-out genomic set separately, with both oracle and
        # experimental labels. Yeast has one label per sequence and it is the experiment, so
        # the two columns are the same array and `random` stands in for "the" test set.
        te_s, te_y = tests.get("random", ([], np.zeros(0, np.float32)))
        te_oracle = te_true = np.asarray(te_y, np.float32)
        args.seq_len = Y_LEN
        args.channels = Y_CH
    else:
        # The 18 evaluation sets are labelled in K562 only, and the loader pins K562 to
        # column 0, so that is the column a multi-condition human run is scored on.
        panel_col = 0
        from scaling_hp_search import (
            load_all_test_sets,
            load_chr_test_genomic,
            load_chr_train_pool,
        )

        tr_s, tr_y, va_s, va_y = load_chr_train_pool(
            args.D,
            # Only meaningful without a pool file: it chooses between the two chr_train
            # caches. With --reservoir_cache the pool decides, so asserting it here says
            # something the call cannot honour.
            ref_only=None if args.reservoir_cache else True,
            val_frac=0.1,
            seed=0,
            reservoir_cache=args.reservoir_cache,
            chr_val=True,
        )
        if args.val_cache:  # alternative validation set (albench/arch_search/val_cache.py); the default chr19/21/X path above is untouched
            from albench.arch_search.val_cache import guard_out_dir, load_val_cache

            va_s, va_y, _vc = load_val_cache(args.val_cache, train_seqs=tr_s)
            guard_out_dir(args.out_dir, _vc)
            print(
                f"  val_cache={_vc['path']} variant={_vc['variant']} n={_vc['n']:,} sha={_vc['sha1_16']} oracle={_vc['oracle_id']} "
                f"test_overlap={_vc['n_test_overlap']} train_overlap={_vc['n_train_overlap']}",
                flush=True,
            )
        elif os.path.exists(os.path.join(args.out_dir, "val_cache.json")):
            raise SystemExit(
                f"{args.out_dir} was started with --val_cache; pass the same --val_cache or use a fresh --out_dir"
            )
        te_s, te_oracle, te_true = load_chr_test_genomic()
        tests = {} if args.no_test_sets else load_all_test_sets()
    from albench.arch_search.harness_standard import FLANK_CTX as STD_F
    from albench.arch_search.harness_standard import SHIFT_MAX as STD_S

    if yeast:
        # The yeast standard IS no human flank context: the window is already the whole
        # construct the oracle reads. Leaving the human default to apply here would attach
        # human plasmid to yeast promoters, which is the single worst version of this bug.
        args.flank_ctx = args.shift_max = -1
    elif args.no_context:
        args.flank_ctx = args.shift_max = -1
    elif (
        args.flank_ctx < 0 and args.shift_max < 0
    ):  # the standard, unless this directory already holds models trained without context
        _legacy = (
            bool(list(Path(args.out_dir).glob("r*_arch_*_meta.json")))
            and not (Path(args.out_dir) / "flank_ctx.json").exists()
        )
        if not _legacy:
            args.flank_ctx, args.shift_max = STD_F, STD_S
    args.wide = args.flank_ctx >= 0 or args.shift_max >= 0
    if args.wide and not args.length_agnostic:
        args.fixed_length = True
    args.ctx_F, args.ctx_S = max(args.flank_ctx, 0), (args.shift_max if args.shift_max >= 0 else 10)
    _cp = Path(args.out_dir) / "flank_ctx.json"
    if args.wide:
        from albench.arch_search.flank_context import wide_onehot
        from albench.arch_search.flank_context import wrap as wrap_ctx

        if os.environ.get("AL_FLANK_SHIFT") == "1":
            raise SystemExit("--flank_ctx/--shift_max replace AL_FLANK_SHIFT; unset it")
        if not _cp.exists() and list(Path(args.out_dir).glob("r*_arch_*_meta.json")):
            raise SystemExit(
                f"{args.out_dir} already holds models trained without flank context; use a fresh --out_dir"
            )
        if _cp.exists() and json.load(open(_cp)) != {"F": args.ctx_F, "S": args.ctx_S}:
            raise SystemExit(
                f"{args.out_dir} was started with {open(_cp).read()}; pass the same flags"
            )
        _cp.write_text(json.dumps({"F": args.ctx_F, "S": args.ctx_S}))
        args.seq_len = 200 + 2 * args.ctx_F  # the contract the proposer and the coder see
    elif _cp.exists():
        raise SystemExit(
            f"{args.out_dir} was started with flank context; pass the same flags or use a fresh --out_dir"
        )

    # The training loop's OWN shift, on EVERY branch. It used to be set only inside
    # `if args.wide:`, so a yeast run (flank_ctx = shift_max = -1, hence not wide) fell
    # through to train_one's literal default of 10 and slid a 150-bp promoter over zeros.
    # It is the task's standard, so it is resolved once, here, and stamped below.
    _std_shift = harness_shift_max(task="yeast" if yeast else "k562", wide=args.wide)
    if args.harness_shift_max is not None:  # a deliberately different arm, which says so
        print(
            f"  NOTE --harness_shift_max {args.harness_shift_max} replaces the "
            f"{'yeast' if yeast else 'k562'} standard ({_std_shift}); this run is NOT "
            "comparable with the study's numbers",
            flush=True,
        )
        _std_shift = int(args.harness_shift_max)
    _pre = os.environ.get(SHIFT_ENV)
    if _pre is not None and int(_pre) != _std_shift:
        # Inheriting a stale value from the environment is exactly how this went wrong.
        raise SystemExit(
            f"{SHIFT_ENV}={_pre} in the environment but this run's standard is {_std_shift} "
            f"(task={'yeast' if yeast else 'k562'}, wide={args.wide}). Unset it, or pass "
            f"--harness_shift_max {_pre} to say the difference is deliberate."
        )
    os.environ[SHIFT_ENV] = str(_std_shift)

    def _enc(seqs):
        if yeast:
            return yeast_onehot(seqs, args.channels)
        return (
            wide_onehot(seqs, args.ctx_F + args.ctx_S) if args.wide else one_hot(seqs, args.seq_len)
        )

    def _wrap(m):
        return wrap_ctx(m, args.ctx_F, args.ctx_S) if args.wide else m

    args.harness = {
        k: os.environ[k]
        for k in (
            "AL_EMA",
            "AL_BN_RECALC",
            "AL_FLANK_SHIFT",
            "AL_SHIFT_MAX",
            "AL_PATIENCE",
            "AL_PRECISION",
            "AL_ONECYCLE_FULL",
            "AL_NONFINITE_SKIP",
            "AL_RC_MODE",
            "AL_RECIPE_MODE",
            "AL_TUNED_RECIPE",
            "AL_FIXED_EPOCHS",
        )
        if os.environ.get(k)
    }
    # Unconditionally, and outside the `if os.environ.get(k)` filter above: an augmentation
    # that differs between arms and is ABSENT from the stamp is how this bug stayed invisible
    # for a month. arm1's meta read as ar195's minus the one key that differed. A missing key
    # is not "the default", it is "nobody knows", and the readouts cannot tell them apart.
    args.harness[SHIFT_ENV] = str(_std_shift)
    if args.wide:
        args.harness.update({"flank_ctx": args.ctx_F, "shift_max": args.ctx_S})

    Xtr, ytr = _enc(tr_s), np.asarray(tr_y, np.float32)
    Xva, yva = _enc(va_s), np.asarray(va_y, np.float32)
    # The pool decides how many conditions there are. Unset, --n_out takes the pool's column
    # count, so a two-condition corpus gives a two-output run with no second flag to forget;
    # set, it has to agree, and a mismatch is caught here rather than surfacing as a shape
    # error inside training.
    _cols = 1 if ytr.ndim == 1 else ytr.shape[1]
    if getattr(args, "n_out", None) is None:
        args.n_out = _cols
    n_out = int(args.n_out)
    if n_out != _cols:
        raise SystemExit(
            f"--n_out {n_out} but the pool has {_cols} label column(s). "
            f"Pass --n_out {_cols}, drop the flag and let the pool decide, or point "
            f"--reservoir_cache at a pool with the columns you want."
        )
    # The same check on the VALIDATION labels, which --val_cache can supply from a different
    # file entirely. Without it a 2-column run validated against a 1-column cache and every
    # model died mid-training on a broadcast error, 20 GPU-minutes at a time.
    _vcols = 1 if yva.ndim == 1 else yva.shape[1]
    if _vcols != _cols:
        raise SystemExit(
            f"the training pool has {_cols} label column(s) but the validation set has "
            f"{_vcols}. A model cannot be selected on conditions it was not trained on; "
            f"re-label the validation set with scripts/label_pool_multicell.py."
        )
    # Per-condition loss weights. var(glucose)=17.2 and var(glycerol)=18.1 against
    # var(diff)=7.77: an MSE averaged over output columns is dominated by whichever level
    # has the larger spread and under-weights the difference, which is the quantity the
    # library is bought for. The weights average to 1 (no learning-rate confound) and are
    # exactly 1.0 for a single-output run, so nothing on the human path moves.
    from albench.core.label_scaling import condition_weights

    # `auto` is on for a multi-condition YEAST run and off everywhere else. Not because the
    # arithmetic is yeast-specific -- it is not -- but because the human n_out=2 cells have
    # numbers already, produced with the unweighted loss, and changing what they optimise
    # without measuring it there would make those numbers quietly incomparable with
    # themselves. `--loss_standardize on` turns it on for any task, and measuring it on the
    # human pair is the way to make it the default there too.
    _lsmode = args.loss_standardize
    if _lsmode == "auto" and not yeast:
        _lsmode = "off"
    cw = condition_weights(ytr, mode=_lsmode, n_out=n_out)
    print("  " + cw.describe(), flush=True)
    _sp = Path(args.out_dir) / "loss_standardize.json"
    if _sp.exists():
        _was = json.loads(_sp.read_text())
        if bool(_was.get("applied")) != cw.applied:
            raise SystemExit(
                f"{args.out_dir} already holds models trained with "
                f"loss standardisation {'ON' if _was.get('applied') else 'OFF'} and this run "
                f"would add models trained with it "
                f"{'ON' if cw.applied else 'OFF'}. They are optimising different objectives "
                f"and the leaderboard ranks them against each other; use a fresh --out_dir."
            )
    else:
        # No marker file, but models already here: this directory predates the flag. Those
        # models were trained with the plain MSE whatever they say, because nothing else
        # existed, and resuming into them with the weighted loss would fill one leaderboard
        # with two objectives -- the state the marker file exists to prevent, arrived at by
        # the one route the marker file cannot see. Same shape as the `_legacy` check that
        # guards flank context above.
        _old = [
            p
            for p in Path(args.out_dir).glob("r*_arch_*_meta.json")
            if "loss_standardization" not in json.loads(p.read_text())
        ]
        if _old and cw.applied:
            raise SystemExit(
                f"{args.out_dir} holds {len(_old)} model(s) from before the loss was "
                f"standardisable, so they were trained with the plain MSE, and this run would "
                f"add weighted ones to the same leaderboard. Pass --loss_standardize off to "
                f"continue the cell as it was, or use a fresh --out_dir to start the "
                f"standardised one."
            )
        _atomic_write_text(_sp, json.dumps(cw.as_meta(), indent=2))
    Xte = _enc(te_s)
    Xsets = {k: _enc(v[0]) for k, v in tests.items()}
    labels = {"val_labels": yva, "test_oracle": te_oracle, "test_true": te_true}
    for k, v in tests.items():
        labels[f"oracle_{k}"] = v[1]
    _atomic_savez(Path(args.out_dir) / "labels.npz", **labels)
    print(
        f"  train={len(tr_s):,} val={len(va_s):,} test={len(te_s):,} evals={len(tests)}", flush=True
    )

    if (
        args.reference_legnet and not args.baseline_file
    ):  # bank-derived reference bar (docs/TUNED_LEGNET.md)
        _bl = Path(args.out_dir) / "baseline_legnet.txt"
        _bank = {  # D: (tuned recipe description, tuned bank mean val r, out-of-the-box bank mean val r); 20 seeds each, V0c
            10000: ("weight decay 0.4, 800 epochs", 0.809, 0.756),
            30000: ("weight decay 0.2, 500 epochs", 0.905, 0.882),
            100000: ("weight decay 0.1, 500 epochs", 0.945, 0.940),
        }.get(int(args.D))
        if not _bl.exists() and _bank is not None:
            _bl.write_text(
                f"BASELINE: the MPRA-LegNet (shown below), trained 20 times with its reference script on {len(tr_s):,} sequences of this kind, reaches validation Pearson r = {_bank[1]:.3f} (mean over seeds; tuned recipe: "
                f"AdamW, learning rate 0.01, {_bank[0]}, batch 1024, one-cycle). Its out-of-the-box recipe (weight decay 0.1, 100 epochs) reaches {_bank[2]:.3f}. Networks trained by this harness can score lower than the reference "
                f"script does for the same architecture, so treat the first value as the level a single model should approach; what is scored is the ensemble of everything you train."
            )
        if _bl.exists():
            args.baseline_file = str(_bl)

    if args.loop == "agent":  # opt-in; everything below this branch (the default loop) is untouched
        from types import SimpleNamespace

        from albench.arch_search.agent_loop import run_agent_loop

        return run_agent_loop(
            args,
            SimpleNamespace(
                Xtr=Xtr,
                ytr=ytr,
                Xva=Xva,
                yva=yva,
                Xte=Xte,
                Xsets=Xsets,
                te_oracle=te_oracle,
                gpu=gpu,
                cap_min=cap_min,
                # Bound, not passed through: the agent loop calls train_one itself and would
                # otherwise train with the unweighted loss while the default loop trained
                # with the weighted one, which is the kind of difference that is invisible
                # in the artefacts and fatal in a comparison. The shift is bound for the
                # same reason and is the case that actually happened -- a caller that does
                # not pass it inherits whatever the environment holds, and the two arms this
                # fix is for inherited a value nobody chose.
                train_one=functools.partial(
                    train_one, col_weights=cw.weights, shift_max=_std_shift
                ),
                sample_train=sample_train,
                predict_rc=predict_rc,
                wrap_model=_wrap,
                harness=args.harness,
                pear=pear,
                atomic_savez=_atomic_savez,
                atomic_write_text=_atomic_write_text,
                guidance_note=lambda rd: _round_note(args, rd, cap_min),
                train_note=(FULL_NOTE if args.full_control else TRAIN_NOTE).format(
                    max_min=cap_min, max_params=args.max_params, seq_len=args.seq_len
                ),
            ),
        )
    history, midx, t_start = [], 0, time.time()
    lessons = []
    if args.resume and (Path(args.out_dir) / "reflections.jsonl").exists():
        lessons = [
            json.loads(ln)["text"]
            for ln in open(Path(args.out_dir) / "reflections.jsonl")
            if ln.strip()
        ]
    last_err, streak, start_rd, budget_hit = None, 0, 0, False
    # model_id -> how many single-change edits it is from a from-scratch design. Carried
    # across a requeue by re-reading the metas below, so depth does not reset to 1 whenever
    # a nice-queue cell is preempted -- which would have made every lineage look shallow.
    _depth: dict[str, int] = {}
    out_p = Path(args.out_dir)
    (out_p / "prompts").mkdir(exist_ok=True)
    if args.resume:
        rows = []
        for f in sorted(out_p.glob("r*_arch_*_meta.json")):
            try:
                m = json.loads(f.read_text())
            except Exception:
                continue
            if m.get("strategy") == "arch_search" and (out_p / (m["model_id"] + ".npz")).exists():
                rows.append(m)
        rows.sort(key=lambda m: (int(m["round"]), m["model_id"]))
        for m in rows:
            _depth[m["model_id"]] = int(m.get("lineage_depth") or 0)
            history.append(
                {
                    "idea": m["idea"],
                    "ok": True,
                    "model_id": m["model_id"],
                    "score": m.get("val_pearson"),
                    "n_params": m.get("n_params"),
                    "val": m.get("val_pearson"),
                    "train_s": m.get("train_time_sec"),
                    "epochs": m.get("epochs_trained"),
                    "epochs_req": m.get("epochs_requested"),
                    "truncated": m.get("truncated_by_time"),
                    # A requeued cell that lost the sources would stop being able to make an
                    # edit move halfway through, which is where the edits matter most.
                    "source": m.get("source"),
                }
            )
        if rows:
            midx = 1 + max(int(m["model_id"].split("_")[-1]) for m in rows)
            start_rd = len(
                {int(m["round"]) for m in rows}
            )  # productive rounds; failed/empty rounds are redone
            print(
                f"  [resume] {len(rows)} models on disk; continuing at round {start_rd}, model index {midx}",
                flush=True,
            )
    _atomic_write_text(
        out_p / "config.json",
        json.dumps(
            {
                "args": vars(args),
                "LLM_MODEL": os.environ.get("LLM_MODEL"),
                "argv": sys.argv,
                "resumed_from_round": start_rd,
                # package versions cannot be recovered from the artefacts afterwards, and a CAMEO
                # deposit needs them (albench/arch_search/cameo.py reads this block verbatim)
                "env": _env_snapshot(),
            },
            indent=2,
            default=str,
        ),
    )
    target = (
        args.rounds * args.per_round
    )  # every cell ends with the same number of TRAINED models, not rounds
    max_rounds = args.rounds + max(6, args.rounds // 4)
    rd = start_rd - 1
    while midx < target and rd + 1 < max_rounds:
        rd += 1
        if time.time() - t_start > args.budget_hours * 3600:
            print(f"  [budget {args.budget_hours}h reached at round {rd}] stopping", flush=True)
            budget_hit = True
            break
        try:
            # The share of edit-moves rises with the budget spent, as the reference search's
            # phase schedule does (25% local early, 60% late): early rounds have nothing
            # worth refining, late rounds have no time for a design to be refined at all.
            _s0, _s1 = (float(x) for x in str(args.local_share).split(":"))
            _frac = min(1.0, midx / max(1, target))
            sys_p, user = build_arch_prompt(
                args.per_round,
                history,
                seq_len=args.seq_len,
                D=args.D,
                max_params=args.max_params,
                note=_round_note(args, rd, cap_min, lessons),
                elites=args.elites,
                local_share=_s0 + (_s1 - _s0) * _frac,
                cap_min=cap_min,
                # The TASK paragraph used to be the K562 one for every task, so a yeast run
                # briefed the proposer on the wrong organism, assay and length (see
                # propose.TASK_YEAST). n_out likewise: the CONTRACT said "(batch,)" while
                # the round note said "(batch,2)", and a proposal that believed the contract
                # died on a broadcast error after its whole training slot was spent.
                task=args.task,
                n_out=n_out,
            )
            # The elite block only exists from the second round on, so saving the first
            # round's prompt and the phase split saved every prompt that CANNOT contain one:
            # whether the leaders' source ever reached the proposer was unanswerable from a
            # finished run's artefacts. Under --elites every round's prompt is kept (~50 KB
            # each), because that block is the whole claim the arm is making.
            if rd in (start_rd, args.phase_split) or args.elites:
                _atomic_write_text(
                    out_p / "prompts" / f"prompt_r{rd:02d}.txt", sys_p + "\n\n=====\n\n" + user
                )
            # M01/M02 are ranks within THIS round's leaderboard, so a parent label recorded
            # on its own cannot be resolved afterwards -- and lineage depth, the question the
            # arm exists to answer, is exactly what it cannot answer. Resolve now.
            _rank = {f"M{i + 1:02d}": h.get("model_id") for i, h in enumerate(rank_ids(history))}
            text = call_model(sys_p, user)
            if "reflect" in args.style:
                import re as _re

                _m = _re.search(r"REFLECTION:\s*(.+?)(?:\n\s*\n|\Z)", text, _re.S)
                if _m:
                    lessons.append(_m.group(1).strip()[:900])
                    with open(Path(args.out_dir) / "reflections.jsonl", "a") as _fh:
                        _fh.write(json.dumps({"round": rd, "text": lessons[-1]}) + "\n")
            props = parse_proposals(text)
            trains = _TRAIN.findall(text)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            print(f"  [round {rd}] propose failed: {msg}", flush=True)
            if type(e).__name__ == "RateLimitExceeded":
                print(
                    f"RATE_LIMITED at round {rd} ({midx} models so far): exiting 75 so the dispatcher backs off; no rounds burned",
                    flush=True,
                )
                raise SystemExit(75)
            streak = streak + 1 if msg == last_err else 1
            last_err = msg
            if midx == 0 and streak >= 4:
                print(
                    f"FAILED_ARCH: identical propose failure x{streak} with nothing trained; aborting",
                    flush=True,
                )
                raise SystemExit(3)
            continue
        print(f"  [round {rd}] {len(props)} proposals", flush=True)
        for pi, p in enumerate(props):
            model, verdict = build_and_check(
                p["source"],
                seq_len=args.seq_len,
                max_params=args.max_params,
                n_out=int(getattr(args, "n_out", 1)),
            )
            if model is None:
                history.append({"idea": p["idea"], "ok": False, "reason": verdict.reason})
                _record_failure(args.out_dir, p, verdict.reason, status="invalid", round=rd)
                print(f"    discard: {verdict.reason[:75]}", flush=True)
                continue
            spec = {}
            try:
                if pi < len(trains):
                    spec = json.loads(trains[pi])
            except Exception:
                spec = {}
            tc = sample_train(spec)
            import torch

            seed = 1000 + midx
            torch.manual_seed(seed)
            t0 = time.time()
            try:
                tfn = extract_train(p["source"]) if args.full_control else None
                if tfn is not None:
                    model, info, used = run_full_control(
                        tfn, model, Xtr, ytr, Xva, yva, cap_min * 60
                    )
                else:
                    _ckpt = (
                        os.path.join(args.out_dir, "ckpt", f"r{rd:02d}_arch_{midx:02d}")
                        if args.requeue
                        else None
                    )
                    if _ckpt:
                        os.makedirs(_ckpt, exist_ok=True)
                    model, info, used = train_one(
                        _wrap(model),
                        Xtr,
                        ytr,
                        Xva,
                        yva,
                        tc,
                        max_sec=cap_min * 60,
                        ckpt_dir=_ckpt,
                        on_epoch=(lambda _ep, _v, _b: "pause" if _pause_now["flag"] else None)
                        if args.requeue
                        else None,
                        col_weights=cw.weights,
                    )
            except Exception as e:
                history.append(
                    {"idea": p["idea"], "ok": False, "reason": f"train err {type(e).__name__}"}
                )
                _record_failure(
                    args.out_dir,
                    p,
                    f"train err {type(e).__name__}: {str(e)[:200]}",
                    status="failed",
                    round=rd,
                    seed=seed,
                    train_config=tc,
                    n_params=verdict.n_params,
                    train_minutes=(time.time() - t0) / 60,
                )
                print(f"    train-err: {type(e).__name__}: {str(e)[:60]}", flush=True)
                continue
            if info.get("paused"):
                # Not a failure and not a result: the checkpoint holds this model's state,
                # so it is not recorded, not counted as failed, and the requeued job picks
                # it up at the epoch it stopped on.
                print(
                    f"    PAUSED at epoch {info.get('epochs_trained')}; checkpoint kept, "
                    "requeueing",
                    flush=True,
                )
                _requeue_self()
                return
            if model is None:
                history.append(
                    {"idea": p["idea"], "ok": False, "reason": info.get("error", "fail")}
                )
                _record_failure(
                    args.out_dir,
                    p,
                    str(info.get("error", "fail")),
                    status="failed",
                    round=rd,
                    seed=seed,
                    train_config=tc,
                    n_params=verdict.n_params,
                    train_minutes=(time.time() - t0) / 60,
                )
                print(f"    train-fail: {info.get('error')}", flush=True)
                continue
            res = {"val_pred": predict_rc(model, Xva), "test_pred": predict_rc(model, Xte)}
            _vp = res["val_pred"]
            if (not np.isfinite(_vp).all()) or float(
                np.abs(_vp).max()
            ) > 1e3:  # finite-but-absurd outputs (seen: ~1e20) wreck any ensemble
                history.append(
                    {"idea": p["idea"], "ok": False, "reason": "exploded predictions (|pred|>1e3)"}
                )
                _record_failure(
                    args.out_dir,
                    p,
                    "exploded predictions (|pred|>1e3)",
                    status="invalid",
                    round=rd,
                    seed=seed,
                    train_config=tc,
                    n_params=verdict.n_params,
                    train_minutes=(time.time() - t0) / 60,
                )
                print("    train-fail: exploded predictions (|pred|>1e3)", flush=True)
                continue
            for k, Xk in Xsets.items():
                res[f"test_pred_{k}"] = predict_rc(model, Xk)
            _bad = [
                k
                for k, v in res.items()
                if (not np.isfinite(v).all()) or float(np.abs(v).max()) > 1e3
            ]
            if _bad:  # ~0.8% of models validate normally but explode on a shifted eval set; such a model poisons any ensemble that includes it
                history.append(
                    {
                        "idea": p["idea"],
                        "ok": False,
                        "reason": f"exploded predictions on {_bad[0]} (|pred|>1e3)",
                    }
                )
                _record_failure(
                    args.out_dir,
                    p,
                    f"exploded predictions on {_bad[0]} (|pred|>1e3)",
                    status="invalid",
                    round=rd,
                    seed=seed,
                    train_config=tc,
                    n_params=verdict.n_params,
                    train_minutes=(time.time() - t0) / 60,
                )
                print(f"    train-fail: exploded predictions on {_bad[0]} (|pred|>1e3)", flush=True)
                continue
            # Every evaluation set has labels in ONE condition: the 18 human sets are K562
            # only, and the yeast DREAM panel is glucose only. A multi-condition model is
            # therefore scored on them through column 0 and the meta says so, which is what
            # stops a two-column run being read later as if both columns had been tested.
            _c0 = (
                (lambda v: v[:, panel_col] if np.ndim(v) > 1 else v) if n_out > 1 else (lambda v: v)
            )
            r = pear(_c0(res["test_pred"]), te_oracle)
            vr = pear(res["val_pred"], yva)
            # The prompt tells the proposer it is scored on the mean r over conditions AND on
            # the r of their DIFFERENCE. Nothing computed the second number, so the hardest
            # part of the task it was set was never measured. The difference has far less
            # variance than either column, so it is not recoverable from the two column rs.
            #
            # And the reported endpoint is the ABSOLUTE recovered contrast,
            # r2_diff x var(diff), not r_diff: a normalised score rewards the easy pair whose
            # differences are smallest, which is the whole reason glucose/glycerol was chosen
            # over complex/defined (1.433 against 0.248). albench/core/contrast.py.
            vr_cols = vr_diff = None
            vcontrast = None
            if n_out > 1 and np.ndim(yva) > 1:
                vp = np.asarray(res["val_pred"], float)
                vr_cols = [pear(vp[:, j], np.asarray(yva, float)[:, j]) for j in range(n_out)]
                if n_out == 2:
                    vcontrast = contrast_metrics(vp, np.asarray(yva, float))
                    vr_diff = vcontrast["r_diff"]
            mid = f"r{rd:02d}_arch_{midx:02d}"
            meta = {
                "model_id": mid,
                "strategy": "arch_search",
                # Stamped, because "which organism's data path produced this number?" must be
                # answerable from the artefact. Reading it off the launcher is exactly how six
                # other settings in this loop were silently wrong at some point.
                "task": args.task,
                "input_length": args.seq_len,
                "round": rd,
                "idea": p["idea"],
                "why": p.get("why", ""),
                # What this design was edited FROM and what single thing changed. Without
                # them a search is a bag of unrelated models and no gain can be attributed.
                "parent": p.get("parent", ""),
                # The rank label resolved to the model it actually named, plus lineage depth:
                # 1 for a from-scratch design, 2 for an edit of one, and so on. Without these,
                # "does the loop refine anything?" can only be answered by re-deriving every
                # round's leaderboard, and depth -- the measurement the reference search is
                # compared on, where the top 20 are all 4-12 edits deep -- not at all.
                "parent_model_id": _rank.get(str(p.get("parent", "")).strip()),
                "lineage_depth": _depth.get(_rank.get(str(p.get("parent", "")).strip()), 0) + 1,
                "change": p.get("change", ""),
                "n_params": verdict.n_params,
                "train_config": tc,
                "seed": seed,  # torch.manual_seed above; a CAMEO run entry must carry it
                "optimizer_used": used,
                "val_pearson": vr,
                "best_val_pearson": vr,
                "test_oracle_pearson": r,
                # Which column the K562-only evaluation sets scored, and the two numbers the
                # proposer was told it would be judged on.
                "n_out": n_out,
                "test_scored_column": panel_col if n_out > 1 else None,
                "val_pearson_per_col": vr_cols,
                "val_pearson_diff": vr_diff,
                # THE endpoint for a two-condition run: r2_diff x var(diff), in the label's
                # own squared units. `val_contrast` keeps the parts (r_diff, var_diff, the
                # stricter 1 - SSE/SST, and the calibration slope that caught a head which
                # ranked correctly and scaled wrongly) so the number can be audited.
                "val_contrast_recovered": None if vcontrast is None else vcontrast["recovered"],
                "val_contrast": vcontrast,
                # Which KIND of label this model was trained and selected on, from the files
                # themselves rather than from the launcher. A yeast architecture search runs
                # on the measured de Boer values by default; the in-silico reservoir work
                # necessarily runs on oracle predictions, because a generated sequence has no
                # measurement. Both are legitimate, neither is comparable with the other, and
                # this is the field that says which one a number came from.
                "label_source": run_src if yeast else "oracle",
                "corpus_label_id": _cm.get("label_id") if yeast else "oracle_v3",
                "val_label_id": _vc.get("label_id") if yeast else None,
                # Whether the loss was balanced across conditions, and with what. Without it
                # the two halves of the A/B that measured this are indistinguishable in the
                # artefacts, and `val_mse` below means two different things.
                "loss_standardization": cw.as_meta(),
                "val_mse": info.get("best_val_mse"),
                "val_mse_is_weighted": bool(info.get("val_mse_is_weighted", False)),
                # From the training loop itself, beside args.harness["AL_SHIFT_MAX"] below.
                # The stamp says what the environment held; this says what the code used,
                # and a reader can check they agree instead of trusting one of them.
                "shift_max_used": info.get("shift_max_used"),
                # Truncation, stated rather than inferred, in the shared vocabulary
                # (albench/core/run_status.py): epochs_trained, epochs_requested,
                # time_cap_s, train_time_sec, stop_reason, truncated_by_time, cap_hit,
                # converged -- each tri-state field None when the loop could not say.
                # `epochs_trained` on its own made a run stopped by the 300-minute cap at
                # epoch 5 indistinguishable from one that converged at epoch 5, and both
                # were reported as results.
                **stop_fields(
                    info,
                    elapsed_s=time.time() - t0,
                    cap_s=cap_min * 60,
                    epochs_requested=tc.get("epochs"),
                ),
                "gpu": gpu,
                # THE TRAINING SIZE, STAMPED. It was only ever in the cell's directory name
                # (`..._d600000`), which meant `scripts/analysis/cap_audit.py` -- the one tool
                # AGENTS.md and the yeast handoff name for re-measuring time_budget.py's
                # constants -- matched zero of the 682 ar195 metas and zero of the 247 y230
                # ones, printed "0 model metas" and exited 0. The per-model wall cap scales
                # with D, so a cap audit that cannot read D is the audit of nothing.
                # `D` is the size the cap was computed from; `n_train` is the number of rows
                # that were actually loaded. They are stamped separately on the same
                # principle as `shift_max_used` above -- one says what was asked for, the
                # other what the code used, and a reader can check they agree.
                "D": args.D,
                "n_train": len(tr_s),
                "source": p["source"],
                "harness": args.harness,
            }
            if args.val_cache:
                # The two paths describe their validation set with different keys; copy
                # whichever are present rather than assuming the human ones and losing the
                # whole stamp to a KeyError.
                meta["val_cache"] = {
                    k: _vc[k]
                    for k in ("path", "sha1_16", "variant", "n", "label_id", "oracle_id")
                    if k in _vc
                }
            _atomic_savez(
                Path(args.out_dir) / f"{mid}.npz",
                **{k: np.asarray(x, np.float32) for k, x in res.items()},
            )
            _atomic_write_text(
                Path(args.out_dir) / f"{mid}_meta.json", json.dumps(meta, indent=2, default=str)
            )
            if args.requeue:  # the model is on disk; its resume state is now dead weight
                import shutil as _sh

                _sh.rmtree(os.path.join(args.out_dir, "ckpt", mid), ignore_errors=True)
            _depth[mid] = meta["lineage_depth"]
            history.append(
                {
                    "idea": p["idea"],
                    "ok": True,
                    "model_id": mid,
                    "score": vr,
                    "n_params": verdict.n_params,
                    "val": vr,
                    "train_s": time.time() - t0,
                    "epochs": info.get("epochs_trained"),
                    # So the leaderboard can show "60/300ep": a proposer that cannot see its
                    # designs were cut off by the clock has no reason to propose cheaper ones.
                    "epochs_req": info.get("epochs_requested", tc.get("epochs")),
                    "truncated": info.get("truncated_by_time"),
                    # Only read back when --elites prints the leaders in full; carried
                    # always so a resumed run can print them too.
                    "source": p["source"],
                }
            )
            midx += 1
            print(
                f"    {mid} r={r:.4f} val={vr:.4f} {verdict.n_params:,}p {used} "
                f"{info.get('epochs_trained')}ep {time.time() - t0:.0f}s  {p['idea'][:46]}",
                flush=True,
            )
            if vcontrast is not None:
                # The contrast is the number a two-condition library is bought for and it is
                # NOT recoverable from the two column rs, so it is printed where the per-model
                # line is read rather than left for the analysis stage.
                print(
                    "      per-condition "
                    + " ".join(f"{v:.4f}" for v in (vr_cols or []))
                    + "  contrast "
                    + format_contrast(vcontrast),
                    flush=True,
                )
    print(f"DONE_ARCH trained={midx} elapsed={(time.time() - t_start) / 3600:.1f}h", flush=True)
    if not budget_hit and midx > 0:
        (out_p / "COMPLETE").write_text(f"rounds_run={rd + 1} models={midx} target={target}\n")
    if midx == 0:
        print("FAILED_ARCH: 0 models trained", flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
