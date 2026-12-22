"""A ``SequenceModel`` backed by a directory of trained tuned-LegNet checkpoints.

Acquisition needs a student that can be asked three different things -- a prediction, how
much the ensemble disagrees, and a last-layer embedding -- and the study's students are
written to disk by the canonical trainer as bare ``state_dict`` files. This wraps a
directory of them so the existing acquisition functions can drive the study's actual
student rather than a reimplementation of it.

Two things it is careful about, because both have bitten this codebase before.

*The input standard.* Every student sees the 200-bp insert inside 20 real plasmid bases per
side, and predictions are averaged over both strands. That is worth about +0.07 test r, so
a scorer that quietly used the bare insert would select against a different model than the
one being trained. The one-hot and flank construction here is imported from the trainer's
own helpers rather than rewritten, so the two cannot drift.

*Epistemic vs total uncertainty.* ``epistemic_uncertainty`` is the spread ACROSS ensemble
members, which is the part that shrinks as we label more and the part acquisition should
chase. A single-member bank cannot separate the two, so it reports
``separates_uncertainty = False`` instead of silently returning zeros -- a zero epistemic
score would make every candidate look equally informative and turn BADGE into k-means++ on
identical vectors, which is exactly the failure mode its controls exist to detect.
"""

from __future__ import annotations

import glob
import importlib.util
import os

import numpy as np

from albench.arch_search.harness_standard import FLANK_CTX
from albench.model import SequenceModel

ARCH = dict(
    in_ch=4,
    stem_ch=64,
    stem_ks=11,
    ef_ks=9,
    ef_block_sizes=[80, 96, 112, 128],
    pool_sizes=[2, 2, 2, 2],
    resize_factor=4,
)
# FLANK_CTX comes from harness_standard, which AGENTS.md names as the ONE place the
# input standard is edited. It used to be re-declared here as a literal 20, so a sweep
# that moved the standard would have left this scorer building the old window: LegNet
# ends in adaptive_avg_pool1d, so a wrong input length does not raise, it just pools a
# different span and returns plausible numbers for a model trained on another one.


def _bench_common():
    """The trainer's own input helpers, imported rather than reimplemented."""
    from albench.paths import REPO_ROOT

    root = str(REPO_ROOT)
    for p in (root, os.path.join(root, "scripts/program_oct22"), os.path.join(root, "experiments")):
        if p not in __import__("sys").path:
            __import__("sys").path.insert(0, p)
    import bench33_common as C  # type: ignore

    return C


def _legnet_module():
    from albench.paths import REPO_ROOT

    path = os.path.join(str(REPO_ROOT), "external/human_legnet/model.py")
    spec = importlib.util.spec_from_file_location("human_legnet_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class LegNetBank(SequenceModel):
    """Ensemble of tuned-LegNet checkpoints from one output directory."""

    def __init__(self, bank_dir: str, *, device: str | None = None, batch: int = 2048):
        import torch

        self.paths = sorted(glob.glob(os.path.join(bank_dir, "*.pt")))
        if not self.paths:
            raise FileNotFoundError(
                f"no .pt checkpoints in {bank_dir}; the trainer needs --save-weights"
            )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch = batch
        mod = _legnet_module()
        self.models = []
        for p in self.paths:
            m = mod.LegNet(**ARCH).to(self.device)
            sd = torch.load(p, map_location=self.device)
            # A two-headed K562/HepG2 student's final Linear emits 2 (or 3, with an
            # explicit difference output) where the single-cell architecture emits 1, so
            # load_state_dict would fail on a size mismatch. Resize the read-out to match
            # the checkpoint rather than refuse it; `head` then says which scalar the
            # acquisition rule scores.
            import re as _re

            idx = [int(x) for k in sd for x in _re.findall(r"^head\.(\d+)\.weight$", k)]
            if idx:
                key = f"head.{max(idx)}.weight"
                last = m.head[-1]
                n_out = int(sd[key].shape[0])
                if getattr(last, "out_features", n_out) != n_out:
                    m.head[-1] = torch.nn.Linear(last.in_features, n_out).to(self.device)
            elif any(k.startswith("head.k.") or k.startswith("head.h.") for k in sd):
                # A `split` two-headed student keeps a whole head per cell, which is a
                # different module tree than LegNet(**ARCH) builds. Say so plainly rather
                # than fail inside load_state_dict with a wall of missing keys.
                raise RuntimeError(
                    f"{p} is a split-head two-cell student; LegNetBank builds the "
                    "single-trunk architecture and cannot load it. Use a shared or "
                    "plus_diff bank for acquisition."
                )
            m.load_state_dict(sd)
            m.eval()
            self.models.append(m)
        C = _bench_common()
        self._onehot = C.onehot_core200
        self._f5, self._f3 = C.mpra_flanks(FLANK_CTX)

    def __len__(self) -> int:
        return len(self.models)

    @property
    def separates_uncertainty(self) -> bool:
        return len(self.models) > 1

    def _to_x(self, seqs):
        import torch

        core = torch.from_numpy(self._onehot(list(seqs))).to(self.device)  # (N, 200, 4)
        n = len(core)
        core = torch.cat(
            [
                torch.from_numpy(self._f5).to(self.device).expand(n, FLANK_CTX, 4),
                core,
                torch.from_numpy(self._f3).to(self.device).expand(n, FLANK_CTX, 4),
            ],
            dim=1,
        )
        return core.permute(0, 2, 1).contiguous()

    # Which scalar a multi-output model contributes. A two-headed K562/HepG2 student emits
    # (B, 2), and `p.reshape(-1)` would silently produce 2B values for a B-row batch -- so
    # the reduction is explicit and the default refuses rather than guesses.
    HEADS = {"k562": 0, "hepg2": 1, "mean": None, "diff": None, "sum": None}

    def _reduce(self, p):
        """(B, k) model output -> (B,), per `self.head`."""
        if p.dim() == 1 or p.shape[-1] == 1:
            return p.reshape(-1)
        head = getattr(self, "head", None)
        if head is None:
            raise RuntimeError(
                f"this bank's models emit {p.shape[-1]} values per sequence; set "
                f"bank.head to one of {sorted(self.HEADS)} to say which scalar the "
                "acquisition rule should score"
            )
        if head == "mean":
            return p.mean(dim=-1)
        if head == "sum":
            return p.sum(dim=-1)
        if head == "diff":
            # The cell-specificity axis: acquiring where the two cells DISAGREE is a
            # different experiment from acquiring where either is uncertain.
            return p[..., 0] - p[..., 1]
        idx = self.HEADS.get(head)
        if idx is None:
            raise RuntimeError(f"unknown head {head!r}; have {sorted(self.HEADS)}")
        return p[..., idx]

    def _member_predictions(self, sequences) -> np.ndarray:
        """(n_members, N) reverse-complement-averaged predictions."""
        import torch

        seqs = list(sequences)
        out = np.zeros((len(self.models), len(seqs)), np.float32)
        with torch.no_grad():
            for s in range(0, len(seqs), self.batch):
                x = self._to_x(seqs[s : s + self.batch])
                xr = x.flip(1).flip(2)
                for mi, m in enumerate(self.models):
                    p = (m(x).float() + m(xr).float()) / 2
                    out[mi, s : s + self.batch] = self._reduce(p).cpu().numpy()
        return out

    def predict(self, sequences) -> np.ndarray:
        return self._member_predictions(sequences).mean(0)

    def uncertainty(self, sequences) -> np.ndarray:
        return self._member_predictions(sequences).std(0)

    def epistemic_uncertainty(self, sequences) -> np.ndarray:
        if not self.separates_uncertainty:
            raise RuntimeError(
                "a one-member bank has no ensemble spread; epistemic acquisition on it "
                "would score every candidate identically"
            )
        return self._member_predictions(sequences).std(0, ddof=1)

    def aleatoric_uncertainty(self, sequences) -> np.ndarray:
        """Oracle labels carry no per-sequence standard error, so this is genuinely flat.

        Returning ones is not a stand-in for a measurement: these students are trained on
        oracle PREDICTIONS, which have no replicate-derived error term. Anything dividing by
        it is therefore using epistemic alone, which is what we want here and what the
        caller should know it is getting.
        """
        return np.ones(len(list(sequences)), dtype=float)

    def embed(self, sequences) -> np.ndarray:
        """Features of the FIRST member, for the diversity and k-means++ rules.

        The default is the penultimate layer -- the input to the final Linear -- and that
        default is a poor place to measure diversity, which is why `embed_layer` exists.
        Probed on a trained 30k bank over 3,000 candidates, the penultimate layer recovers
        the model's own prediction with R^2 = 1.000, its first principal component
        correlates 0.998 with that prediction, and it carries 1.13 effective dimensions.
        A distance-based rule in that space is ranking by predicted activity with extra
        steps. The convolutional blocks keep real geometry (main.0: R^2 0.36, 25.4
        effective dimensions), and selections made there overlap the penultimate ones by
        0.16 against a chance level of 0.10 -- so the layer is a real choice, not a detail.

        Set ``bank.embed_layer = "main.1"`` (any name from ``named_modules``) to use it.
        Spatial activations are mean-pooled over position, which does discard the
        positional structure a motif-syntax rule would want; that is a known cost of
        putting every layer on the same footing.
        """
        import torch

        m = self.models[0]
        target, pre = None, True
        if getattr(self, "embed_layer", ""):
            mods = dict(m.named_modules())
            if self.embed_layer not in mods:
                raise RuntimeError(
                    f"no layer {self.embed_layer!r} in this model; have "
                    f"{[k for k in mods if k and k.count('.') <= 1][:12]}"
                )
            target, pre = mods[self.embed_layer], False
        else:
            for mod_ in m.modules():
                if isinstance(mod_, torch.nn.Linear):
                    target = mod_
            if target is None:
                raise RuntimeError("no Linear layer found; cannot take a penultimate embedding")

        feats: list[np.ndarray] = []

        def _grab(t):
            o = t[0] if isinstance(t, (tuple, list)) else t
            if o.dim() == 3:  # (B, C, L) -> mean over position
                o = o.mean(dim=2)
            feats.append(o.detach().float().cpu().numpy())

        hook = (
            target.register_forward_pre_hook(lambda _m, inp: _grab(inp))
            if pre
            else target.register_forward_hook(lambda _m, _i, out: _grab(out))
        )
        try:
            seqs = list(sequences)
            with torch.no_grad():
                for s in range(0, len(seqs), self.batch):
                    m(self._to_x(seqs[s : s + self.batch]))
        finally:
            hook.remove()
        return np.concatenate(feats, 0)
