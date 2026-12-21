"""Build a network from third-party source and repoint its head at N cell types (arms cx181/cx182).

WHY this is a module and not three copies: the crossover arms train the SAME architectures on
two different label landscapes, and the head-count arm trains the same architecture twice with
a different number of outputs. If the way a head is widened differed between those cells, the
arm would measure the widening and not the thing it claims to measure.

Three silent failures this guards against:

  * CAMEO's forward() runs manifold mixup whenever the module is in training mode and passes
    the mixing coefficients to its own loss through ``torch._evoloop_mix``. Under a plain MSE
    against unmixed targets, half of every batch is regressed onto the wrong label and the loss
    curve looks normal. ``assert_no_train_mode_mixing`` fails the build instead.
  * widening a head by replacing "the last Linear" is a guess. It is only taken when that
    Linear really is the output (out_features == 1 for our loop's models), and the rebuilt model
    is probed afterwards; a model whose head is not a trailing Linear is reported as skipped
    rather than trained with a head stuck somewhere in the middle.
  * a model that silently keeps its old width would train fine and score as if the extra cells
    were free. Every builder here returns the probed output shape and the caller asserts it.
"""

from __future__ import annotations

import hashlib
from typing import Any

# Output heads are named conventionally in the CAMEO distillation study: the mean head and the
# log-variance head are separate Sequentials ending in Linear(h, 3).
_MEAN_HEAD_NAMES = ("mean_head", "mu_head")
_VAR_HEAD_NAMES = ("var_head", "logvar_head", "logv_head")


def source_sha(src: str) -> str:
    return hashlib.sha1(src.strip().encode()).hexdigest()[:12]


def _parent_of(model, dotted: str):
    import torch.nn as nn

    parts = dotted.split(".")
    parent = model
    for p in parts[:-1]:
        parent = (
            parent[int(p)]
            if isinstance(parent, nn.Sequential) and p.isdigit()
            else getattr(parent, p)
        )
    return parent, parts[-1]


def _set_child(parent, name: str, mod) -> None:
    import torch.nn as nn

    if isinstance(parent, nn.Sequential) and name.isdigit():
        parent[int(name)] = mod
    else:
        setattr(parent, name, mod)


def retarget_trailing_linear(model, n_out: int, expect_old: int = 1):
    """Widen the model's final Linear to n_out outputs, in place.

    Only applied when the trailing Linear has ``expect_old`` outputs, i.e. it really is the
    single-cell head our loop's architectures end with. Returns the dotted name it replaced,
    or None when the model does not end in a Linear of that width.
    """
    import torch.nn as nn

    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    if not linears:
        return None
    name, last = linears[-1]
    if last.out_features != expect_old:
        return None
    parent, child = _parent_of(model, name)
    _set_child(parent, child, nn.Linear(last.in_features, n_out, bias=last.bias is not None))
    return name


def retarget_split_heads(model, n_out: int, old_width: int = 3) -> list[str]:
    """Widen a mean head and its paired log-variance head (the distillation study's layout).

    Returns the names changed; empty when the model does not use that layout.
    """
    import torch.nn as nn

    changed = []
    for want in (_MEAN_HEAD_NAMES, _VAR_HEAD_NAMES):
        for attr in want:
            head = getattr(model, attr, None)
            if head is None:
                continue
            linears = [(n, m) for n, m in head.named_modules() if isinstance(m, nn.Linear)]
            if not linears or linears[-1][1].out_features != old_width:
                continue
            name, last = linears[-1]
            parent, child = _parent_of(head, name) if name else (head, name)
            if not name:
                continue
            _set_child(
                parent, child, nn.Linear(last.in_features, n_out, bias=last.bias is not None)
            )
            changed.append(f"{attr}.{name}")
            break
    return changed


class TakeColumns:
    """Marker for how many leading output columns are the predictions we train on."""

    def __init__(self, k: int):
        self.k = k


def _wrap_slice(model, k: int):
    import torch.nn as nn

    class Sliced(nn.Module):
        def __init__(self, inner, k):
            super().__init__()
            self.inner = inner
            self.k = k

        def forward(self, x):
            return self.inner(x)[:, : self.k]

    return Sliced(model, k)


def assert_no_train_mode_mixing(model, x) -> dict[str, Any]:
    """Run one training-mode forward and refuse any hidden-state mixing we cannot compensate.

    CAMEO's models stash the mixup permutation on the torch module itself. Finding it set means
    the forward pass mixed hidden states, so the targets would have to be mixed the same way;
    we train under plain MSE, so the only safe state is 'no mixing happened'.
    """
    import torch

    for attr in ("_evoloop_mix", "_evoloop_pair", "_evoloop_vat"):
        if hasattr(torch, attr):
            setattr(torch, attr, None)
    model.train()
    with torch.no_grad():
        model(x)
    left = {
        a: getattr(torch, a, None) is not None
        for a in ("_evoloop_mix", "_evoloop_pair", "_evoloop_vat")
    }
    model.eval()
    if left.get("_evoloop_mix"):
        raise SystemExit(
            "manifold mixup is still active in training mode: the plain-MSE targets would not "
            "match the mixed hidden states. Build with mix_alpha=0 and mix_prob=0."
        )
    return left


def build_cameo(entry: dict, n_out: int, seq_len: int = 240):
    """Instantiate one architecture from the CAMEO pack with an n_out-wide head.

    The agentic-search models take the output count as a constructor argument, which is exact.
    The distillation study's students hardcode 3 means + 3 log variances, so both heads are
    widened and the log-variance columns are sliced off -- we train a point predictor.
    """
    import torch

    ns: dict[str, Any] = {}
    exec(compile(entry["source"], f"<cameo:{entry['cameo_id']}>", "exec"), ns)  # noqa: S102
    build = ns.get("build_model")
    if build is None:
        raise SystemExit(f"{entry['cameo_id']}: source has no build_model()")

    # build_model() exposes only the output count; mixup lives on the class, so it is turned
    # off as an attribute below rather than passed in and silently swallowed by **kwargs.
    import inspect

    want = dict(entry.get("build_kwargs") or {})
    accepted = set(inspect.signature(build).parameters)
    kw = {k: v for k, v in want.items() if k in accepted}
    post = {k: v for k, v in want.items() if k not in accepted}
    info: dict[str, Any] = {"kwargs": {}, "retargeted": [], "post_attrs": {}}
    if "n_outputs" in kw:
        kw["n_outputs"] = n_out
        model = build(**kw)
        info["kwargs"] = dict(kw)
        take = None
    else:
        model = build(**kw)
        info["kwargs"] = dict(kw)
        changed = retarget_split_heads(model, n_out, old_width=3)
        if len(changed) < 2:
            raise SystemExit(
                f"{entry['cameo_id']}: expected a mean head and a log-variance head to widen, "
                f"found {changed}"
            )
        info["retargeted"] = changed
        take = n_out

    # Mixup must be off before any training-mode forward, including the probe below. Anything
    # the pack asked for that build_model() would not take is applied here and recorded, so a
    # knob that silently does not exist on this model shows up as a missing key rather than as
    # a quietly mixed batch.
    for attr, val in post.items():
        if not hasattr(model, attr):
            raise SystemExit(
                f"{entry['cameo_id']}: build_kwargs asks for {attr!r} but the model has no "
                "such attribute, so it cannot be turned off"
            )
        setattr(model, attr, val)
        info["post_attrs"][attr] = val
    for attr in ("mix_alpha", "mix_prob"):
        if hasattr(model, attr) and float(getattr(model, attr)) != 0.0:
            setattr(model, attr, 0.0)
            info.setdefault("forced_off", []).append(attr)

    x = torch.zeros(4, 4, seq_len)
    x[:, 0] = 1.0
    info["train_mode_globals"] = assert_no_train_mode_mixing(model, x)
    if take is not None:
        model = _wrap_slice(model, take)
    model.eval()
    with torch.no_grad():
        shape = tuple(model(x).shape)
    want = (4, n_out)
    if shape != want:
        raise SystemExit(f"{entry['cameo_id']}: output shape {shape}, expected {want}")
    info["out_shape"] = list(shape)
    info["n_params"] = sum(p.numel() for p in model.parameters())
    return model, info


def build_loop_arch(src: str, n_out: int, seq_len: int = 240, max_params: int = 40_000_000):
    """Instantiate one of OUR loop's architectures and widen its single-cell head to n_out.

    Returns (model, info) or (None, info-with-reason). The source goes through the repo's own
    validator, so the restricted namespace and the static check that every other arm relies on
    still apply; the head is widened afterwards and the model re-probed.
    """
    import torch

    from albench.arch_search.validate import build_and_check

    model, verdict = build_and_check(src, seq_len=seq_len, max_params=max_params)
    info: dict[str, Any] = {"source_sha1_12": source_sha(src)}
    if model is None:
        info["reason"] = f"build failed: {verdict.reason}"
        return None, info
    info["n_params_1out"] = verdict.n_params
    if n_out == 1:
        info["out_shape"] = [4, 1]
        info["n_params"] = verdict.n_params
        return model, info

    name = retarget_trailing_linear(model, n_out, expect_old=1)
    if name is None:
        info["reason"] = "model does not end in a 1-wide Linear, so its head cannot be widened"
        return None, info
    info["retargeted"] = name
    x = torch.zeros(4, 4, seq_len)
    x[:, 0] = 1.0
    model.eval()
    with torch.no_grad():
        y = model(x)
    if tuple(y.shape) != (4, n_out):
        info["reason"] = f"after widening, output shape {tuple(y.shape)} != {(4, n_out)}"
        return None, info
    info["out_shape"] = list(y.shape)
    info["n_params"] = sum(p.numel() for p in model.parameters())
    return model, info


def build_legnet(repo: str, n_out: int, arch: dict):
    """The tuned MPRA-LegNet reference, head widened to n_out (mc180's construction)."""
    import importlib.util
    from pathlib import Path

    import torch
    import torch.nn as nn

    spec = importlib.util.spec_from_file_location(
        "human_legnet_model", str(Path(repo) / "external/human_legnet/model.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.LegNet(**arch)
    head_in = model.head[-1].in_features
    model.head[-1] = nn.Linear(head_in, n_out)
    model.apply(mod.initialize_weights)
    x = torch.zeros(4, 4, 240)
    x[:, 0] = 1.0
    model.eval()
    with torch.no_grad():
        shape = tuple(model(x).shape)
    want = (4,) if n_out == 1 else (4, n_out)
    if shape != want:
        raise SystemExit(f"LegNet output shape {shape}, expected {want}")
    return model, {"n_params": sum(p.numel() for p in model.parameters()), "out_shape": list(shape)}
