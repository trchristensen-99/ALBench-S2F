"""Train one yeast student and score it on the yeast eval panel.

This is the yeast sibling of ``scripts/program_oct22/bench33_legnet.py``. The human harness
is K562 from end to end -- a 200 bp insert, the 240 bp input standard, real *human* plasmid
flanks, the V0c validation asset and 18 K562 eval sets -- and the differences a yeast student
needs are not parameters it exposes. What is shared is the part worth sharing: the artefact
layout.

ARTEFACT LAYOUT IS THE POINT. A model directory holds ``labels.npz`` plus
``r{seed:02d}_menu_{idx:03d}.npz`` / ``_meta.json`` with ``val_pred`` and ``test_pred_<set>``
arrays, and meta keys ``val_pearson``, ``n_params``, ``best_epoch``, ``report``, ``history``,
``train_time_sec``, ``gpu``, ``hparams``. Every analysis tool the handoff recommends
(``ar195_verify``, ``ar195_truncation``, ``ar195_axes``, ``ar195_diversity``) is keyed on
those, so writing them is what makes a yeast wave analysable with the tooling that already
exists rather than with tooling someone has to write first.

What differs from the human harness, deliberately:

* input is the 150 bp DREAM window at 4 channels (``albench.yeast.standard``), no flank
  context and no shift -- see that module for why each is not merely a different number;
* validation is a held-out slice with MEASURED labels, of the same experiment the training
  corpus comes from -- glucose/glycerol for the study's default two-condition corpus, the
  DREAM validation split for a single-condition one;
* the eval panel is the DREAM test set by class, also measured, and measured in ONE
  condition. A two-condition student is therefore scored on it through
  ``PANEL_CONDITION_COLUMN`` and the meta records which column that was. The second
  condition is measured on the validation set, where the contrast endpoint
  (``r2_diff x var(diff)``, ``albench.core.contrast``) lives.

Predictions are reverse-complement averaged, as the human students' are, and the forward-only
predictions are kept as ``fwd_*`` so the two can be told apart afterwards.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from albench.core.contrast import contrast_metrics, format_contrast
from albench.core.label_scaling import condition_weights
from albench.yeast.data import run_label_source
from albench.yeast.encoding import onehot, reverse_complement
from albench.yeast.standard import (
    CHANNELS,
    CONDITIONS,
    INPUT_LEN,
    PANEL_CONDITION,
    PANEL_CONDITION_COLUMN,
    SHIFT_MAX,
)

#: Reference architectures, by name. Each is a module exposing ``SOURCE``: Python source
#: defining a ``Net(nn.Module)`` taking no constructor arguments -- the same contract the
#: architecture loop's proposals obey, so a reference and a proposal are trained identically.
REFERENCE_ARCHS = {
    "dream_rnn": "albench.arch_search.dream_rnn_ref",
    "dream_attn": "albench.arch_search.dream_attn_ref",
    "legnet": "albench.arch_search.mpra_legnet_ref",
}

#: Training recipes. Deliberately few: §1.1 of the handoff measured loop/recipe shape at
#: -0.0005 against corpus identity's -0.2527, so the recipe axis is not where yeast GPU time
#: should go. These exist to have a converged default and a cheap one, not to be swept.
RECIPES = {
    "e60": dict(batch=1024, epochs=60, max_lr=0.01, wd=0.1),
    "e150": dict(batch=1024, epochs=150, max_lr=0.01, wd=0.1),
    "e300": dict(batch=1024, epochs=300, max_lr=0.01, wd=0.1),
    "smoke": dict(batch=512, epochs=2, max_lr=0.01, wd=0.1),
}


def load_arch(
    name_or_path: str, n_out: int = 1, seq_len: int = INPUT_LEN
) -> tuple[str, Callable[[], Any]]:
    """Return (source, build) for a reference name or a path to a file defining ``Net``.

    ``build()`` takes no arguments, which is the contract a *proposed* architecture obeys --
    the proposer is told the output width and writes it into its own final layer. The three
    REFERENCE architectures are shared with the human path, where every run has one output,
    so they were written with ``nn.Linear(..., 1)`` hard-coded and a two-condition yeast run
    died on `shape '[512, 2]' is invalid for input of size 512` after the data path had done
    everything right. They now take ``n_out`` (and ``seq_len``, which DREAM-Attn needs for its
    positional embedding and which is 240 in human and 150 here) as keyword arguments with
    the human defaults, so ``Net()`` is unchanged and ``Net(n_out=2)`` is a two-condition
    model. Keywords the class does not accept are simply not passed, so an architecture file
    from elsewhere still works.
    """
    import inspect

    if name_or_path in REFERENCE_ARCHS:
        import importlib

        src = importlib.import_module(REFERENCE_ARCHS[name_or_path]).SOURCE
    else:
        src = Path(name_or_path).read_text()
    ns: dict[str, Any] = {}
    exec(compile(src, f"<arch:{name_or_path}>", "exec"), ns)  # noqa: S102
    if "Net" not in ns:
        raise ValueError(f"{name_or_path} defines no class Net")
    Net = ns["Net"]
    try:
        accepts = set(inspect.signature(Net.__init__).parameters) - {"self"}
    except (TypeError, ValueError):
        accepts = set()
    kw = {
        k: v
        for k, v in (("n_out", n_out), ("seq_len", seq_len), ("seqsize", seq_len))
        if k in accepts
    }
    # A Net with no `n_out` argument is NOT rejected here: a proposed architecture is told the
    # output width in its prompt and writes it into its own final layer, so it legitimately
    # takes no arguments at all. The output width is checked by a forward pass on two rows in
    # `train_student`, which is where both shapes can be named.
    return src, (lambda: Net(**kw))


def pearson(a, b) -> float:
    """Pearson r, averaged over columns when the run predicts several conditions.

    RAVELLING IS NOT AN OPTION HERE. With a two-condition run both arrays are (N, 2):
    flattening them correlates condition 0 of one against condition 1 of the other wherever
    the rows interleave, and centring on a single global mean subtracts one condition's
    offset from the other. The per-column mean is the only reduction that means what the
    single-condition case meant.

    And where ONE side is multi-condition and the other is not -- a two-output model against
    the single-condition eval panel -- this refuses rather than ravelling. Ravelling there
    produced a shape mismatch of exactly the kind that reports a plausible number for a
    comparison nobody made. The caller selects the column it means, in the open, in a line
    someone can read (see ``PANEL_CONDITION_COLUMN``).

    This mirrors ``albench.arch_search.arch_autoresearch.pear`` deliberately: the two
    harnesses write artefacts the same analysis tools read, so they must not disagree about
    what a reported r is.
    """
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    a_multi = a.ndim > 1 and a.shape[-1] > 1
    b_multi = b.ndim > 1 and b.shape[-1] > 1
    if a_multi and b_multi:
        if a.shape != b.shape:
            raise ValueError(f"pearson() got {a.shape} against {b.shape}")
        return float(np.mean([pearson(a[:, j], b[:, j]) for j in range(a.shape[1])]))
    if a_multi != b_multi:
        raise ValueError(
            f"pearson() got {a.shape} against {b.shape}: one side is multi-condition and the "
            f"other is not. Select the column you mean explicitly."
        )
    a, b = a.ravel(), b.ravel()
    if a.shape != b.shape:
        raise ValueError(f"pearson() got {a.shape} against {b.shape}")
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _col(v, j: int):
    """Column ``j`` of a multi-condition array; the array itself if it has one condition."""
    v = np.asarray(v)
    return v[:, j] if v.ndim > 1 and v.shape[-1] > 1 else v.ravel()


def _atomic_savez(path: Path, **arrays) -> None:
    tmp = Path(str(path).replace(".npz", f".tmp{os.getpid()}.npz"))
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def save_labels(out_dir: Path, val_y, panel) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "labels.npz"
    if p.exists():
        return
    lab = {"val_labels": np.asarray(val_y, np.float32)}
    lab.update({f"oracle_{k}": np.asarray(v[1], np.float32) for k, v in panel.items()})
    _atomic_savez(p, **lab)


def train_student(
    *,
    out_dir: Path,
    name: str,
    arch: str,
    recipe: dict,
    train_seqs,
    train_y,
    val_seqs,
    val_y,
    panel: dict[str, tuple[list[str], np.ndarray]],
    seed: int,
    seed_index: int,
    corpus_meta: dict,
    val_meta: dict,
    save_weights: bool = False,
    channels: int = CHANNELS,
    loss_standardize: str = "auto",
    log=print,
    on_epoch: Callable[[int, float, float], Any] | None = None,
) -> dict:
    """Train one student; write ``{name}.npz`` and ``{name}_meta.json``; return the meta.

    ``loss_standardize`` balances the loss across conditions: each output column is weighted
    by 1/var of its own training column, with the weights rescaled to mean 1 so the loss
    magnitude -- and hence the effective learning rate -- is unchanged
    (``albench.core.label_scaling``). ``"auto"`` applies it to a multi-condition run and not
    to a single-condition one, where the weight is exactly 1.0 and the arithmetic is
    identical to what it always was.

    ``on_epoch(epoch_index, val_pearson, best_so_far)`` is called after every validation pass
    and may return ``"stop"`` to end training at the best epoch so far. It exists so an outer
    search can run its own early-stopping ladder -- evoloop's, in ``evoloop_search/yeast`` --
    without that search having to reimplement this trainer and thereby make its results
    incomparable with ours. Returning anything else continues.
    """
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    # The DATA decides how many conditions there are, so the shapes are read before the model
    # is built -- the architecture is then constructed to match, rather than the labels being
    # bent to fit an architecture.
    Xtr = onehot(train_seqs, channels)
    ytr = np.asarray(train_y, np.float32)
    n_out = 1 if ytr.ndim == 1 else ytr.shape[1]
    Xva, yva = onehot(val_seqs, channels), np.asarray(val_y, np.float32)
    v_out = 1 if yva.ndim == 1 else yva.shape[1]
    if v_out != n_out:
        # The human loop learned this one the expensive way: a 2-column run validated
        # against a 1-column cache and every model died mid-training on a broadcast error.
        raise SystemExit(
            f"corpus has {n_out} label column(s), validation has {v_out}. A student cannot be "
            f"selected on conditions it was not trained on."
        )

    src, build = load_arch(arch, n_out=n_out, seq_len=INPUT_LEN)

    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = build().to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    # One forward pass on two rows, before the optimiser exists. A model whose output width
    # is wrong fails here in a line that names both shapes, instead of on epoch 1 as
    # `shape '[512, 2]' is invalid for input of size 512` -- which is what the hard-coded
    # one-output reference architectures actually did to the first two-condition run.
    with torch.no_grad():
        model.eval()
        _probe = model(torch.from_numpy(Xva[:2]).to(dev))
        _w = 1 if _probe.ndim == 1 else int(_probe.shape[-1])
    if _w != n_out:
        raise RuntimeError(
            f"{arch} returns {tuple(_probe.shape)} for 2 inputs, i.e. {_w} condition(s), but "
            f"the labels have {n_out}. A {n_out}-condition model must return (batch,{n_out})."
        )

    # Inputs stay on the HOST and move a batch at a time. Holding them resident was the
    # obvious thing and does not survive contact with the sizes this study runs: 6M x 4 x 150
    # float32 is 14 GB before the model allocates anything, and on a 12 GB MIG slice even the
    # eval panel does not fit (snv alone is 46,641 sequences, and a BiLSTM's activations over
    # them wanted 11 GB in one go). Per-batch transfer costs a few percent and removes the
    # size ceiling entirely.
    xtr = torch.from_numpy(Xtr)
    ytr_t = torch.from_numpy(ytr)
    xva = torch.from_numpy(Xva)

    # Per-condition loss weights, measured on the TRAINING labels only. The two columns a
    # two-condition yeast corpus carries have variances of about 17.2 and 18.1 while their
    # DIFFERENCE -- the quantity the library is bought for -- has 7.77, so an MSE averaged
    # over the columns spends itself on whichever level has the larger spread. None when
    # there is nothing to balance, and then the loss below is exactly the old one.
    cw = condition_weights(ytr, mode=loss_standardize, n_out=n_out)
    cw_t = cw.torch_weights(dev)
    log(f"{name}: {cw.describe()}")

    bs, epochs = recipe["batch"], recipe["epochs"]
    n_tr = len(train_seqs)
    steps_pe = max(1, -(-n_tr // bs))
    opt = torch.optim.AdamW(
        model.parameters(), lr=recipe["max_lr"] / 25, weight_decay=recipe.get("wd", 0.1)
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=recipe["max_lr"],
        three_phase=False,
        total_steps=epochs * steps_pe,
        pct_start=0.3,
        cycle_momentum=False,
    )
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    @torch.no_grad()
    def predict(x, rc: bool, chunk: int = int(os.environ.get("YEAST_EVAL_CHUNK", 512))):
        model.eval()
        out = []
        for i in range(0, len(x), chunk):
            xb = x[i : i + chunk]
            if rc:
                xb = torch.from_numpy(reverse_complement(xb.numpy()))
            out.append(model(xb.to(dev)).float().cpu())
        return torch.cat(out).numpy() if out else np.zeros(0, np.float32)

    best, best_state, best_ep, hist, stopped = -2.0, None, -1, [], False
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        tl = []
        for b in range(steps_pe):
            ib = perm[b * bs : (b + 1) * bs]
            if len(ib) == 0:
                continue
            xb = xtr[ib].to(dev, non_blocking=True)
            # Reverse complement with p .5, as the human harness does. There is no shift:
            # the yeast variable region sits at a fixed distance from the TATA box, so
            # sliding the window is a different construct, not an augmentation.
            rcm = torch.rand(len(ib), device=dev) > 0.5
            if rcm.any():
                sub = xb[rcm].flip(-1)
                sub[:, :4] = sub[:, :4].flip(1)
                xb = xb.clone()
                xb[rcm] = sub
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(xb).float()
                tgt = ytr_t[ib].to(dev, non_blocking=True)
                if cw_t is None:
                    loss = F.mse_loss(pred.reshape(tgt.shape), tgt)
                else:
                    loss = (((pred.reshape(tgt.shape) - tgt) ** 2) * cw_t).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl.append(float(loss.item()))
        r = pearson(predict(xva, rc=False), yva)
        hist.append({"epoch": ep + 1, "train_loss": float(np.mean(tl)), "val_pearson": r})
        if np.isfinite(r) and r > best:
            best, best_ep = r, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif recipe.get("patience") and ep - best_ep >= recipe["patience"]:
            break
        # After the best-epoch bookkeeping, so a caller that stops here still gets the best
        # weights rather than the last ones.
        if on_epoch is not None and on_epoch(ep, r, best) == "stop":
            log(f"{name}: stopped at epoch {ep + 1} by the caller; best was epoch {best_ep + 1}")
            stopped = True
            break
    if best_state is None:
        raise RuntimeError(f"{name}: no finite validation Pearson in {epochs} epochs")
    model.load_state_dict(best_state)

    preds: dict[str, np.ndarray] = {}
    f, rv = predict(xva, rc=False), predict(xva, rc=True)
    preds["val_pred"], preds["fwd_val_pred"] = (f + rv) / 2, f
    if n_out > 1 and preds["val_pred"].shape != yva.shape:
        # A model that returns (B,) or (B,1) under a two-condition target survives the
        # training loss (reshape broadcasts it) and then scores as if it had predicted both
        # conditions. Stop here, with both shapes named, rather than writing that artefact.
        raise RuntimeError(
            f"{name}: the model's validation prediction is {preds['val_pred'].shape} but the "
            f"labels are {yva.shape}. A {n_out}-condition model must return (batch,{n_out}); "
            f"do not squeeze the output."
        )
    report = {"val_pearson": pearson(preds["val_pred"], yva)}
    contrast = None
    if n_out > 1:
        # Per-condition r, and THE endpoint a two-condition library is bought for: the
        # absolute recovered contrast r2_diff x var(diff). A model can predict both columns
        # well and still predict their difference badly -- the difference has far less
        # variance than either column -- so it is not recoverable from the two column rs and
        # has to be computed here or not at all.
        report["val_pearson_per_col"] = [
            pearson(preds["val_pred"][:, j], yva[:, j]) for j in range(n_out)
        ]
        report["val_conditions"] = list(CONDITIONS[:n_out])
        if n_out == 2:
            contrast = contrast_metrics(preds["val_pred"], yva)
            report["val_contrast"] = contrast
            report["val_r_diff"] = contrast["r_diff"]
            report["val_contrast_recovered"] = contrast["recovered"]
    for k, (seqs, y) in panel.items():
        xk = torch.from_numpy(onehot(seqs, channels))
        f, rv = predict(xk, rc=False), predict(xk, rc=True)
        preds[f"test_pred_{k}"], preds[f"fwd_test_pred_{k}"] = (f + rv) / 2, f
        # The DREAM eval panel is measured in ONE condition (glucose), so a two-condition
        # student is scored on it through that column, and the meta records which one. Left
        # implicit, this is the shape mismatch that killed the human multi-condition arm for
        # a week; ravelled, it is a plausible number for a comparison nobody made.
        report[f"test_{k}"] = pearson(_col(preds[f"test_pred_{k}"], PANEL_CONDITION_COLUMN), y)
    # `test_pred` without a suffix is what the shared analysis tools read as "the" test set.
    if "random" in panel:
        preds["test_pred"] = preds["test_pred_random"]
        preds["fwd_test_pred"] = preds["fwd_test_pred_random"]

    meta = {
        "arm": f"yeast_{arch}",
        "task": "yeast",
        "arch": arch,
        "cfg": recipe.get("name", ""),
        "D": n_tr,
        "seed": seed,
        "seed_index": seed_index,
        "n_train": n_tr,
        "n_params": n_params,
        "n_out": n_out,
        # Which condition column the single-condition DREAM eval panel scored, and the two
        # numbers a two-condition run is judged on. Stamped rather than implied, so a
        # two-column run can never be read later as if both columns had been tested.
        "conditions": list(CONDITIONS[:n_out]) if n_out > 1 else [PANEL_CONDITION],
        "panel_condition": PANEL_CONDITION,
        "panel_scored_column": PANEL_CONDITION_COLUMN if n_out > 1 else None,
        "val_pearson_per_col": report.get("val_pearson_per_col"),
        "val_r_diff": None if contrast is None else contrast["r_diff"],
        "val_contrast_recovered": None if contrast is None else contrast["recovered"],
        "val_contrast": contrast,
        # Which KIND of labels this student was trained and selected on. Measured de Boer /
        # DREAM expression, or the ye43 oracle's predictions. Both are legitimate and they
        # are not comparable with each other, so the artefact says which, at the top level
        # where a reader and `ar195_verify` will find it rather than only inside `corpus`.
        "label_source": run_label_source(
            corpus_meta.get("label_source", "unknown"), val_meta.get("label_source", "unknown")
        ),
        "corpus_label_source": corpus_meta.get("label_source"),
        "corpus_label_id": corpus_meta.get("label_id"),
        "val_label_source": val_meta.get("label_source"),
        "val_label_id": val_meta.get("label_id"),
        # Whether the loss was balanced across conditions, and with what weights.
        "loss_standardization": cw.as_meta(),
        "pool": corpus_meta.get("path", ""),
        "corpus": corpus_meta,
        "val_cache": val_meta,
        "best_epoch": best_ep + 1,
        "cap_hit": False,
        # A run an outer search ended early is NOT a converged run, and §1.5 of the yeast
        # handoff is a whole section about comparing one with the other by accident.
        "stopped_by_caller": stopped,
        "epochs_run": len(hist),
        "val_pearson": report["val_pearson"],
        "val_pearson_forward_only": pearson(preds["fwd_val_pred"], yva),
        "report": report,
        "history": hist,
        "train_time_sec": time.time() - t0,
        "gpu": gpu,
        "model_id": name,
        "hparams": {
            "architecture": arch,
            "optimizer": "AdamW",
            "weight_decay": recipe.get("wd", 0.1),
            "max_lr": recipe["max_lr"],
            "schedule": "OneCycleLR pct_start 0.3",
            "batch_size": bs,
            "epochs": epochs,
            "loss": (
                "mse"
                if not cw.applied
                else "mse, per-condition weights "
                + ", ".join(f"{w:.4f}" for w in cw.weights)
                + " (1/var of the training column, mean 1)"
            ),
            "precision": "fp16 autocast + GradScaler" if use_amp else "fp32",
            "grad_clip": 1.0,
            "augmentation": "reverse complement p .5 (no shift: see albench/yeast/standard.py)",
            # The same fact as a number a readout can compare. Until 2026-12-24 the yeast
            # ARCHITECTURE SEARCH silently trained at 10 while this path trained at 0, and
            # nothing in either artefact let the two be put side by side and told apart.
            "shift_max": SHIFT_MAX,
            "input_length": INPUT_LEN,
            "input_channels": channels,
            "flank_ctx": "n/a (yeast standard: the 150 bp DREAM window)",
            "selection": "best epoch by yeast validation Pearson (forward only)",
        },
        "arch_source_sha1": __import__("hashlib").sha1(src.encode()).hexdigest()[:16],
        "pearson_note": "val/test_pred are reverse-complement averaged; fwd_* are forward only",
        "saved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    bad = [k for k, v in preds.items() if not np.isfinite(v).all() or float(np.abs(v).max()) > 1e3]
    if bad:
        raise RuntimeError(f"non-finite or exploded predictions on {bad[:3]}; not saved")
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_savez(
        out_dir / f"{name}.npz", **{k: np.asarray(v, np.float32) for k, v in preds.items()}
    )
    if save_weights:
        import torch as _t

        _t.save({k: v.cpu() for k, v in best_state.items()}, out_dir / f"{name}.pt")
    tmp = out_dir / f"{name}_meta.json.tmp{os.getpid()}"
    tmp.write_text(json.dumps(meta, indent=2, default=str))
    os.replace(tmp, out_dir / f"{name}_meta.json")
    log(
        f"{name} arch={arch} D={n_tr:,} seed={seed}: best epoch {best_ep + 1} "
        f"val {report['val_pearson']:.4f} "
        + " ".join(f"{k}={report.get(f'test_{k}', float('nan')):.4f}" for k in panel)
        + f" ({time.time() - t0:.0f}s, {gpu}, {n_params:,} params)"
    )
    if contrast is not None:
        cols = report.get("val_pearson_per_col") or []
        log(
            f"{name} contrast ({'/'.join(CONDITIONS[:n_out])}): "
            + " ".join(f"r_{c}={v:.4f}" for c, v in zip(CONDITIONS, cols))
            + "  "
            + format_contrast(contrast)
        )
    return meta
