"""The 2D pseudo-image CNN: network, training, hazards, and Expected Gradients.

Owned by src/data_analysis/02_pseudo_image_cnn.ipynb and run by the job beside it.
This is the spec's headline comparator (§2): a 2D CNN over the ``C x T`` array with
4x5 kernels, which treats channel order as spatial -- the property the permutation
experiment (§6) exists to test.

Two choices the spec leaves open are fixed here, both for the same reason: a
discrete-time hazard for bin ``t`` may only depend on what was known by bin ``t``.

* **Convolutions are causal in time.** Each layer pads only on the left of the time
  axis, so the output at bin ``t`` sees bins ``<= t``. The DGP keeps every channel
  observed after an event, and the mask is informative (attrition stops at the
  event), so a non-causal CNN would read the outcome off the future. Causal is the
  default; ``causal: false`` exists to measure that leak, as ablation (e) does for
  the proposed model. The channel axis is padded symmetrically: there, a 4-tall
  kernel straddling two streams is the architecture, not a leak.
* **The head is per bin.** After the convolutions the channel axis is flattened
  (position-specific, as an image model is), static covariates are appended, and a
  1x1 head gives two logits per bin -- disease and death against "neither" -- plus a
  learnt per-bin baseline. That is the same competing-risks head and per-interval
  multinomial NLL the spec prescribes for the proposed model, so the two differ in
  their encoders only.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from utils.shared_model_input import DEATH, DISEASE, ModelInput, Standardiser

N_PLANES = 3  # standardised values, observation mask, bins since last observation


def resolve_device(name: str) -> torch.device:
    """``auto`` picks Apple's GPU when present: ~8x faster than CPU on these convs.

    MPS kernels are not bit-reproducible run to run, so a shard records the device it
    used; ``cpu`` is the choice when a rerun must match to the last digit.
    """
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


# --- inputs -----------------------------------------------------------------
def image_tensor(data: ModelInput, standardiser: Standardiser) -> torch.Tensor:
    """``(n, 3, C, T)``: values, mask, and Delta scaled to [0, 1] by the panel length."""
    T = data.X.shape[2]
    planes = np.stack(
        [
            standardiser.transform(data.X),
            data.M.astype(np.float32),
            data.Delta.astype(np.float32) / T,
        ],
        axis=1,
    )
    return torch.from_numpy(planes)


def interval_targets(
    obs_time: np.ndarray, obs_type: np.ndarray, n_bins: int, entry_time: np.ndarray | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-(person, bin) class 0/1/2 and an at-risk mask (``entry_time..obs_time``), for the NLL."""
    bins = np.arange(1, n_bins + 1)[None, :]
    entry = np.ones_like(obs_time) if entry_time is None else entry_time
    at_risk = (bins <= obs_time[:, None]) & (bins >= entry[:, None])
    target = np.where(bins == obs_time[:, None], obs_type[:, None], 0)
    return torch.from_numpy(target.astype(np.int64)), torch.from_numpy(at_risk)


# --- network ----------------------------------------------------------------
class ConvEncoder(nn.Module):
    """Stacked 2D convolutions over ``C x T`` that keep the ``C x T`` grid.

    Each layer applies every kernel in ``kernels`` in parallel, each followed by its own
    ReLU, and concatenates the branches; layer ``i`` dilates the time axis by
    ``dilations[i]``. Parallel branches summed *before* a nonlinearity would be one
    large kernel; concatenated after it they are features at several temporal scales.
    Padding keeps every feature map on the input's cells, so a map over the last
    layer (Grad-CAM) lines up with the image cell for cell.
    """

    def __init__(
        self,
        width: int,
        kernels: tuple[tuple[int, int], ...],
        dilations: tuple[int, ...],
        dropout: float,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.kernels = tuple(tuple(k) for k in kernels)
        self.dilations = tuple(dilations)
        self.causal = causal
        self.out_planes = width * len(self.kernels)
        self.layers = nn.ModuleList(
            nn.ModuleList(
                nn.Conv2d(N_PLANES if i == 0 else self.out_planes, width, kernel, dilation=(1, d))
                for kernel in self.kernels
            )
            for i, d in enumerate(self.dilations)
        )
        self.dropout = nn.Dropout(dropout)

    @property
    def receptive_field(self) -> int:
        """Bins of history, the current one included, that the output at a bin can read."""
        longest = max(kt for _, kt in self.kernels)
        return 1 + sum(d * (longest - 1) for d in self.dilations)

    def _pad(self, h: torch.Tensor, kernel: tuple[int, int], dilation: int) -> torch.Tensor:
        kc, kt = kernel
        span = dilation * (kt - 1)
        top = (kc - 1) // 2
        left = span if self.causal else span // 2
        return F.pad(h, (left, span - left, top, kc - 1 - top))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """``(B, 3, C, T)`` -> ``(B, out_planes, C, T)``."""
        h = image
        for convs, d in zip(self.layers, self.dilations):
            h = self.dropout(
                torch.cat([F.relu(conv(self._pad(h, k, d))) for conv, k in zip(convs, self.kernels)], dim=1)
            )
        return h


class PseudoImageCNN(nn.Module):
    """A :class:`ConvEncoder`, then a per-bin competing-risks head."""

    def __init__(
        self,
        n_channels: int,
        n_bins: int,
        n_static: int,
        width: int,
        kernels: tuple[tuple[int, int], ...],
        dilations: tuple[int, ...],
        hidden: int,
        dropout: float,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = ConvEncoder(width, kernels, dilations, dropout, causal)
        self.collapse = nn.Conv1d(self.encoder.out_planes * n_channels, hidden, 1)
        self.head = nn.Sequential(
            nn.Conv1d(hidden + n_static, hidden, 1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, 2, 1),
        )
        self.baseline = nn.Parameter(torch.zeros(2, n_bins))

    @property
    def receptive_field(self) -> int:
        return self.encoder.receptive_field

    def forward(self, image: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        """``(B, 3, C, T)``, ``(B, P)`` -> logits ``(B, 3, T)``, class 0 fixed at 0."""
        h = self.encoder(image)
        B, width, C, T = h.shape
        h = F.relu(self.collapse(h.reshape(B, width * C, T)))
        h = torch.cat([h, static[:, :, None].expand(-1, -1, T)], dim=1)
        events = self.head(h) + self.baseline
        return torch.cat([torch.zeros_like(events[:, :1]), events], dim=1)


def build_model(
    architecture: dict[str, Any], n_channels: int, n_bins: int, n_static: int, hyper: dict[str, Any]
) -> PseudoImageCNN:
    """The network a config describes. Refuses one that cannot see the whole panel.

    With too short a receptive field the hazard late in the panel cannot read the
    early bins at all: at 9 bins (two 5-wide layers, D09), the critical window 5-8
    drops out of view from bin 17 on, and a chain from bins 1-6 to 10-14 never fits
    in one view after bin 14 (D13).
    """
    model = PseudoImageCNN(
        n_channels=n_channels,
        n_bins=n_bins,
        n_static=n_static,
        width=hyper["width"],
        kernels=tuple(tuple(k) for k in architecture["kernels"]),
        dilations=tuple(architecture["dilations"]),
        hidden=architecture["hidden"],
        dropout=hyper["dropout"],
        causal=architecture["causal"],
    )
    if architecture.get("require_full_history", True) and model.receptive_field < n_bins:
        raise ValueError(
            f"receptive field {model.receptive_field} < {n_bins} bins; set "
            "require_full_history: false only to reproduce the short-sighted D09 network"
        )
    return model


def disease_cif_at_end(logits: torch.Tensor) -> torch.Tensor:
    """Predicted disease CIF at bin T, per person: the scalar attribution explains."""
    p = torch.softmax(logits, dim=1)
    survival = torch.cumprod(p[:, 0], dim=1)
    before = torch.cat([torch.ones_like(survival[:, :1]), survival[:, :-1]], dim=1)
    return (before * p[:, DISEASE]).sum(dim=1)


# --- training ---------------------------------------------------------------
@dataclass(frozen=True)
class FitResult:
    model: PseudoImageCNN
    epochs: int
    best_val_nll: float
    seconds: float
    history: tuple[float, ...]  # validation NLL after each epoch


def _nll(logits: torch.Tensor, target: torch.Tensor, at_risk: torch.Tensor) -> torch.Tensor:
    log_p = torch.log_softmax(logits, dim=1)
    picked = log_p.gather(1, target[:, None, :]).squeeze(1)
    return -(picked * at_risk).sum() / at_risk.sum().clamp(min=1)


def fit(
    train: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    val: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    architecture: dict[str, Any],
    hyper: dict[str, Any],
    training: dict[str, Any],
    seed: int,
    device: torch.device = torch.device("cpu"),
) -> FitResult:
    """Adam with early stopping on ``val``; returns the best-on-``val`` weights.

    Each of ``train`` / ``val`` is ``(image, static, target, at_risk)``.
    """
    start = time.perf_counter()
    torch.manual_seed(seed)
    train = tuple(t.to(device) for t in train)
    val = tuple(t.to(device) for t in val)
    image, static, target, at_risk = train
    model = build_model(architecture, image.shape[2], image.shape[3], static.shape[1], hyper).to(device)
    with torch.no_grad():
        # Start the per-bin baseline at the pooled log-odds of each event against
        # "neither" (~1% a bin). From zero -- a one-in-three hazard -- Adam spends the
        # first epochs walking the baseline down, early stopping fires before any
        # history is learnt, and the CIF comes out several-fold too high.
        counts = torch.bincount(target[at_risk].cpu(), minlength=3).double().clamp(min=1)
        log_odds = torch.log(counts[1:] / counts[0]).float().to(device)
        model.baseline.copy_(log_odds[:, None].expand_as(model.baseline))
    optimiser = torch.optim.Adam(model.parameters(), lr=hyper["lr"], weight_decay=hyper["weight_decay"])
    generator = torch.Generator().manual_seed(seed)

    best_nll, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history: list[float] = []
    for epoch in range(1, training["max_epochs"] + 1):
        model.train()
        order = torch.randperm(image.shape[0], generator=generator).to(device)
        for batch in order.split(training["batch_size"]):
            optimiser.zero_grad()
            loss = _nll(model(image[batch], static[batch]), target[batch], at_risk[batch])
            loss.backward()
            optimiser.step()
        model.eval()
        with torch.no_grad():
            val_nll = float(_nll(model(val[0], val[1]), val[2], val[3]))
        history.append(val_nll)
        if val_nll < best_nll - 1e-6:
            best_nll, best_state, best_epoch, stale = val_nll, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
            if stale >= training["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return FitResult(model, best_epoch, best_nll, time.perf_counter() - start, tuple(history))


@torch.no_grad()
def predict_hazards(model: PseudoImageCNN, image: torch.Tensor, static: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Per-bin disease and death hazards, each ``(n, T)``."""
    model.eval()
    device = next(model.parameters()).device
    p = torch.softmax(model(image.to(device), static.to(device)), dim=1).cpu().numpy().astype(np.float64)
    return p[:, DISEASE], p[:, DEATH]


def randomised_copy(model: PseudoImageCNN, seed: int) -> PseudoImageCNN:
    """Adebayo model-parameter randomisation: every weight that reads the input re-drawn.

    The per-bin baseline is kept. It is an intercept, not a weight on any cell, and
    re-drawing it at random puts the hazard near one-in-three a bin -- everyone then
    has an event within a few bins, the CIF depends on bin 1 alone, and the control
    map is an artefact of the hazard scale rather than of the weights.
    """
    torch.manual_seed(seed)
    clone = copy.deepcopy(model)
    for module in clone.modules():
        if hasattr(module, "reset_parameters") and module is not clone:
            module.reset_parameters()
    clone.eval()
    return clone


# --- attribution ------------------------------------------------------------
def expected_gradients(
    model: PseudoImageCNN,
    image: torch.Tensor,
    static: torch.Tensor,
    baselines: torch.Tensor,
    n_samples: int,
    seed: int,
    chunk: int = 64,
    target: Callable[[torch.Tensor], torch.Tensor] | None = None,
    observed_reference: bool = False,
    static_baselines: torch.Tensor | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Per-person Expected Gradients on the value plane, ``(n, C, T)``.

    Integrated Gradients averaged over baselines drawn from the training set, one
    random path position per draw (Erion et al.), explaining ``target(model output)``,
    one scalar per person: by default the predicted disease CIF at bin T, the hazard
    models' quantity. Only the value plane moves along the path; the mask and Delta stay
    the explicand's own. A cell the explicand never observed is held at its own
    value too, so (x - x') is zero there and it receives no attribution: a model
    cannot be credited for reading a value nobody measured.

    ``observed_reference`` (analysis 04/05): each cell's reference is drawn from the
    baselines who *observed* that cell, uniformly and separately per cell, so a sparse
    row is not compared with the imputed value of baselines who never answered it,
    which shrinks ``x - x'`` there. A cell no baseline observed keeps the default draw
    (plane 1 is the mask). False is every earlier map, analyses 02 and 03 included.

    ``static_baselines`` (D61), ``(B, P)`` rows matching ``baselines``: the static covariates move along the
    same path too, each draw's reference being the static vector of the baseline drawn for it (the same row as
    the cells' default draw, so no extra random numbers are drawn), and the result is ``(cells (n, C, T),
    statics (n, P))``. Cells and statics then share one total. Without it the statics stay the explicand's own,
    as in every map before D61. The mask and Delta planes never move.
    """
    model.eval()
    device = next(model.parameters()).device
    image, static, baselines = image.to(device), static.to(device), baselines.to(device)
    rng = np.random.default_rng(seed)
    out = np.empty((image.shape[0],) + tuple(image.shape[2:]), dtype=np.float32)
    with_statics = static_baselines is not None
    if with_statics:
        static_baselines = static_baselines.to(device)
        if static_baselines.shape != (baselines.shape[0], static.shape[1]):
            raise ValueError(f"static_baselines must be (baselines, statics) = {(baselines.shape[0], static.shape[1])}, "
                             f"got {tuple(static_baselines.shape)}")
        out_static = np.empty((image.shape[0], static.shape[1]), dtype=np.float32)
    if observed_reference:
        seen = baselines[:, 1] > 0.5                                     # (B, C, T)
        n_seen = seen.sum(dim=0)                                         # observers per cell
        observers = torch.argsort((~seen).to(torch.int8), dim=0, stable=True)  # observers first, per cell
    for start in range(0, image.shape[0], chunk):
        x = image[start : start + chunk]
        b = x.shape[0]
        pick = torch.from_numpy(rng.integers(baselines.shape[0], size=b * n_samples)).to(device)
        alpha = torch.from_numpy(rng.random(b * n_samples).astype(np.float32))[:, None, None].to(device)

        x_rep = x.repeat_interleave(n_samples, dim=0)
        values = x_rep[:, 0]
        drawn = baselines[pick, 0]
        if observed_reference:
            u = torch.from_numpy(rng.random((b * n_samples, *values.shape[1:])).astype(np.float32)).to(device)
            k = torch.minimum((u * n_seen).long(), (n_seen - 1).clamp(min=0))  # the k-th observer of each cell
            who = torch.gather(observers, 0, k)
            observed_draw = torch.gather(baselines[:, 0], 0, who)
            drawn = torch.where(n_seen > 0, observed_draw, drawn)
        reference = torch.where(x_rep[:, 1] > 0.5, drawn, values)
        point = (reference + alpha * (values - reference)).requires_grad_(True)
        path = torch.cat([point[:, None], x_rep[:, 1:]], dim=1)

        s_rep = static[start : start + b].repeat_interleave(n_samples, dim=0)
        if with_statics:
            s_reference = static_baselines[pick]
            s_point = (s_reference + alpha[:, :, 0] * (s_rep - s_reference)).requires_grad_(True)
            cif = (target or disease_cif_at_end)(model(path, s_point))
            grad, s_grad = torch.autograd.grad(cif.sum(), (point, s_point), allow_unused=True)
            if s_grad is None:
                s_grad = torch.zeros_like(s_point)
            s_attribution = ((s_rep - s_reference) * s_grad).reshape(b, n_samples, -1)
            out_static[start : start + b] = s_attribution.mean(dim=1).detach().cpu().numpy()
        else:
            cif = (target or disease_cif_at_end)(model(path, s_rep))
            # A model that never reads the values (an oracle with no history term) gets
            # no gradient at all, and that is zero attribution, not an error.
            (grad,) = torch.autograd.grad(cif.sum(), point, allow_unused=True)
        if grad is None:
            grad = torch.zeros_like(point)
        attribution = ((values - reference) * grad).reshape(b, n_samples, *values.shape[1:])
        out[start : start + b] = attribution.mean(dim=1).detach().cpu().numpy()
    return (out, out_static) if with_statics else out
