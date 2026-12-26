"""Analysis 04: which cells of the HRS life image a CNN and an RNN use to classify an outcome.

Owned by src/data_analysis/04_hrs_chronic_cnn.py. HRS is blind (D07), so everything
here runs on the user's machine and returns only what ``shared_secure_report`` lets
through: metrics and per-cell means over at least ``min_cell`` people (D22).

* **Task** (D23, D25, ``shared_hrs_chronic``): a chronic condition at the status
  interview at age A, or death within a horizon after it, from the life image at ages
  50 to A.
* **Models.** Two networks on the same image tensor: the pseudo-image CNN -- the
  analysis 02 encoder, uncausal because every cell precedes the status interview, then
  a per-bin collapse averaged over time and a logistic head -- and a GRU reading the
  image bin by bin (D24). The benchmarks they must beat -- static, summary, age-window
  and elastic-net logistic regressions, and tuned LightGBM on a snapshot, summaries
  and every cell -- live in ``data_analysis_04_hrs_chronic_cnn_benchmarks`` (D29).
* **Fits** (D56). Each network is a K-fold ensemble (``training.ensemble_folds``): K members,
  each trained on all but one household fold of the training set and early-stopped on that
  fold, P(case) their mean; so every training household is learnt from, as the benchmarks'
  final refits use all of it. Each member is also scored alone. ``ensemble_folds: 1`` is
  the single network, early-stopped on a held-out 20%, of every run before D56.
* **Attribution maps.** Expected Gradients (analysis 02's), for every network, explains
  the predicted probability on the input values themselves, signed; with
  ``attribution.reference: observed`` each cell's reference comes from training people who
  observed it (D58). It is averaged per cell over the test people who *observed* that cell
  (as ``population_map``), separately for cases and controls. Grad-CAM was dropped (D58):
  the 1x1 collapse weights each row separately, so one weight per feature map does not fit
  it, even kernel heights shift its rows, and it failed the randomisation check.
* **Controls.** Every fold: the same network with re-drawn weights. Chosen folds: the
  network refitted on shuffled labels. Each reported as Spearman similarity to the
  model's map *and* the ratio of attribution mass -- similarity alone is blind to scale
  and fails a correct model (D14).
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import time
import warnings
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from utils.data_analysis_02_pseudo_image_cnn_model import (
    N_PLANES,
    ConvEncoder,
    expected_gradients,
    randomised_copy,
    resolve_device,
)
from utils.data_analysis_04_hrs_chronic_cnn_benchmarks import BENCHMARKS, fit_benchmarks
from utils.shared_dgp import MASTER_SEED
from utils.shared_evaluation import map_similarity, population_map
from utils.shared_hrs_chronic import ChronicDataset
from utils.shared_model_input import fit_standardiser
from utils.shared_reproducibility import stable_seed
from utils.shared_runtime import configure_torch



def seed_for(condition: str, status_bin: int, tag: str) -> int:
    """Seeds depend on the dataset and a tag, never on the model, so folds are shared."""
    return stable_seed(MASTER_SEED, f"hrs_chronic|{condition}|{tag}", status_bin, 0)


def network_seed(seed: int, network: str, tag: str = "run") -> int:
    """A network's seed in a fold, from its name and not its place in ``networks`` (D59), so adding,
    dropping or reordering an arm leaves every other arm's fits unchanged. Every command that refits
    the run's networks (comparisons, subgroups, pathways, learning curve) uses the default tag and so
    repeats the run's fits; stability's own refits use their own tag. Below 2**31, so the strides
    added to it (members, replicates) stay inside uint32."""
    h = int.from_bytes(hashlib.sha256(f"{tag}|{network}".encode()).digest()[:4], "little") % 1_000_000
    return (seed + 1000 * (1 + h)) % 2**31


# --- folds ----------------------------------------------------------------------
def household_folds(y: np.ndarray, household: np.ndarray, k: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """``k`` (train, test) pairs stratified on ``y``, never splitting a household.

    Spouses share every household channel (income, wealth, poverty) exactly; split
    apart, one would be scored on the other's numbers.
    """
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed % 2**31)
    return list(splitter.split(np.zeros_like(y), y, household))


# --- inputs -----------------------------------------------------------------------
@dataclass(frozen=True)
class Scaler:
    """Per-fold standardisation of the image values and the static covariates.

    A static covariate missing in the training fold (parents' education often is) is
    filled with the training mean and gets a 0/1 missing indicator after the values,
    so the networks see the same inputs a logistic regression with indicators would.
    """

    image: Any
    static_mean: np.ndarray
    static_sd: np.ndarray
    flagged: np.ndarray  # columns that get a missing indicator

    def static(self, raw: np.ndarray) -> np.ndarray:
        missing = np.isnan(raw)
        filled = np.where(missing, self.static_mean, raw)
        scaled = (filled - self.static_mean) / self.static_sd
        return np.column_stack([scaled, missing[:, self.flagged].astype(float)]).astype(np.float32)


def image_scaling(config: dict[str, Any], network: str) -> dict[str, Any]:
    """A network's image scaling: its own ``image_scaling`` if it has one, else the config's (D33)."""
    return {"method": "cell_z", **config.get("image_scaling", {}), **config["networks"][network].get("image_scaling", {})}


def fit_scaler(data: ChronicDataset, rows: np.ndarray, scaling: dict[str, Any] | None = None) -> Scaler:
    """``scaling`` is ``{method, quantiles}`` for ``fit_standardiser``; the static covariates are always z-scored."""
    scaling = scaling or {"method": "cell_z"}
    static = _static_raw(data)[rows]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a covariate nobody in the fold has
        mean = np.nan_to_num(np.nanmean(static, axis=0))
        sd = np.nan_to_num(np.nanstd(static, axis=0))
    image = fit_standardiser(data.X[rows], scaling["method"], tuple(scaling.get("quantiles", (0.01, 0.99))))
    return Scaler(image, mean, np.where(sd > 0, sd, 1.0), np.isnan(static).any(axis=0))


def _static_raw(data: ChronicDataset) -> np.ndarray:
    return data.static.astype(np.float64)


def tensors(data: ChronicDataset, rows: np.ndarray, scaler: Scaler) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(image (n, 3, C, K), static (n, P'), y (n,))`` for ``rows``; P' adds missing indicators."""
    K = data.X.shape[2]
    image = np.stack(
        [scaler.image.transform(data.X[rows]), data.M[rows].astype(np.float32), data.Delta[rows].astype(np.float32) / K],
        axis=1,
    )
    static = scaler.static(_static_raw(data)[rows])
    return torch.from_numpy(image), torch.from_numpy(static), torch.from_numpy(data.y[rows].astype(np.float32))


# --- the networks --------------------------------------------------------------------
POOLINGS = ("mean", "masked_mean", "attention")


def bins_seen(image: torch.Tensor) -> torch.Tensor:
    """``(B, K)``: bins where the person observed any row (the mask plane, ``image[:, 1]``)."""
    return image[:, 1].amax(dim=1) > 0.5


def seen_bins(seen: torch.Tensor | None) -> int | None:
    return None if seen is None else seen.shape[1]


class BinPool(nn.Module):
    """Per-bin collapsed features ``(B, H, K)``, before their ReLU, to one vector per person (D57).

    * ``mean`` -- every bin weighted equally, observed or not (every run before D57).
    * ``masked_mean`` -- the mean over the bins the person observed.
    * ``attention`` -- a learnt score per bin, softmax over the observed bins, so the head can
      weight bins by what they hold and, with ``age``, by when.

    ``age`` adds a learnt vector times each bin's age (0-1 over the image's span) to its features
    before the ReLU, so a bin's features say when it is. A person with no observed bin, or a
    ``seen`` of None (a KernelNet group whose time axis a kernel collapsed), is pooled over all bins. ``mean`` without ``age`` has no parameters and is the old pooling exactly.
    """

    def __init__(self, hidden: int, n_bins: int, pooling: str = "mean", age: bool = False, times=None) -> None:
        super().__init__()
        if pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}, got {pooling!r}")
        self.pooling = pooling
        self.age = nn.Linear(1, hidden, bias=False) if age else None
        if age:
            t = torch.as_tensor(np.asarray(np.arange(n_bins) if times is None else times, dtype=np.float64),
                                dtype=torch.float32)
            if len(t) != n_bins:
                raise ValueError(f"age: {len(t)} bin times for {n_bins} bins")
            self.register_buffer("times", (t - t.min()) / (t.max() - t.min()).clamp_min(1e-6))
        self.score = nn.Linear(hidden, 1) if pooling == "attention" else None

    def forward(self, z: torch.Tensor, seen: torch.Tensor | None) -> torch.Tensor:
        if self.age is not None:
            z = z + self.age(self.times[:, None]).T[None]  # (1, H, K)
        h = F.relu(z)
        if self.pooling == "mean":
            return h.mean(dim=2)
        w = torch.ones(h.shape[0], h.shape[2], device=h.device, dtype=h.dtype) if seen is None else seen.to(h.dtype)
        w = torch.where(w.sum(dim=1, keepdim=True) > 0, w, torch.ones_like(w))
        if self.pooling == "masked_mean":
            return (h * w[:, None]).sum(dim=2) / w.sum(dim=1, keepdim=True)
        scores = self.score(h.transpose(1, 2)).squeeze(2).masked_fill(w == 0, float("-inf"))
        return (h * torch.softmax(scores, dim=1)[:, None]).sum(dim=2)


class PseudoImageClassifier(nn.Module):
    """:class:`ConvEncoder`, a per-bin collapse pooled over bins (:class:`BinPool`), then a logistic head."""

    def __init__(
        self, n_channels: int, n_static: int, width: int, kernels, dilations, hidden: int, dropout: float,
        causal: bool = False, n_bins: int = 1, pooling: str = "mean", age: bool = False, times=None,
    ) -> None:
        super().__init__()
        self.encoder = ConvEncoder(width, kernels, dilations, dropout, causal)
        self.collapse = nn.Conv1d(self.encoder.out_planes * n_channels, hidden, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden + n_static, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )
        self.pool = BinPool(hidden, n_bins, pooling, age, times)  # last, so the old layers draw the same weights

    def features(self, image: torch.Tensor) -> list[torch.Tensor]:
        """The last conv layer's feature maps, as a one-element list (see :class:`KernelNet`)."""
        return [self.encoder(image)]

    def head_from(self, features: torch.Tensor | list[torch.Tensor], static: torch.Tensor,
                  seen: torch.Tensor | None = None) -> torch.Tensor:
        """Last-layer feature maps ``(B, F, C, K)`` -> logits ``(B,)``; ``seen`` is :func:`bins_seen`."""
        if isinstance(features, list):
            (features,) = features
        B, planes, C, K = features.shape
        pooled = self.pool(self.collapse(features.reshape(B, planes * C, K)), seen)
        return self.head(torch.cat([pooled, static], dim=1)).squeeze(1)

    def forward(self, image: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        return self.head_from(self.encoder(image), static, bins_seen(image))


class RecurrentClassifier(nn.Module):
    """A GRU over the bins, then the same logistic head as the CNN (D24).

    Each bin's input is every channel's standardised value, mask and Delta (``3C``
    numbers): the image read as a sequence, so the channels have no spatial order and
    no kernel can straddle two streams. Missingness enters as inputs, as in GRU-D's
    simplest form, without its learnt decay. Bidirectional by default: every bin
    precedes the status interview, as for the uncausal CNN.

    D60's search adds two choices (defaults: every run before it). ``pooling``: ``final``, the last
    state of each direction; ``attention``, a learnt softmax over the observed bins' outputs.
    ``statics``: ``head``, the statics join after the GRU; ``steps``, they are also in every bin's input.
    """

    def __init__(
        self, n_channels: int, n_static: int, hidden: int, layers: int, dropout: float, bidirectional: bool = True,
        pooling: str = "final", statics: str = "head",
    ) -> None:
        super().__init__()
        _check_sequence_options(pooling, statics)
        self.bidirectional, self.pooling, self.statics = bidirectional, pooling, statics
        self.gru = nn.GRU(
            3 * n_channels + (n_static if statics == "steps" else 0), hidden, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0, bidirectional=bidirectional,
        )
        out = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(out + n_static, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )
        self.score = nn.Linear(out, 1) if pooling == "attention" else None  # last, so the layers above keep their draws

    def forward(self, image: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        B, planes, C, K = image.shape
        steps = image.permute(0, 3, 1, 2).reshape(B, K, planes * C)
        if self.statics == "steps":
            steps = torch.cat([steps, static[:, None, :].expand(B, K, static.shape[1])], dim=2)
        out, last = self.gru(steps)
        if self.score is None:
            summary = torch.cat([last[-2], last[-1]], dim=1) if self.bidirectional else last[-1]
        else:
            summary = _attend(self.score, out, bins_seen(image))
        return self.head(torch.cat([summary, static], dim=1)).squeeze(1)


SEQUENCE_POOLINGS = ("final", "attention")
STATIC_PLACES = ("head", "steps")


def _check_sequence_options(pooling: str, statics: str) -> None:
    if pooling not in SEQUENCE_POOLINGS:
        raise ValueError(f"a GRU's pooling must be one of {SEQUENCE_POOLINGS}, got {pooling!r}")
    if statics not in STATIC_PLACES:
        raise ValueError(f"statics must be one of {STATIC_PLACES}, got {statics!r}")


def _attend(score: nn.Linear, out: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Softmax-weighted sum of ``out`` (B, K, H) over the steps ``valid`` (B, K) marks; all steps if none is."""
    valid = torch.where(valid.any(dim=1, keepdim=True), valid, torch.ones_like(valid))
    weights = torch.softmax(score(out).squeeze(2).masked_fill(~valid, float("-inf")), dim=1)
    return (out * weights[:, :, None]).sum(dim=1)


# --- the same information in other formats (D53) ------------------------------------------
def _head(n_in: int, hidden: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))


class FlatClassifier(nn.Module):
    """The image's cells as one vector, an MLP: the wide table with missing indicators (D53).

    ``planes`` picks the planes flattened (0 value, 1 mask, 2 Delta; default value and mask,
    as a wide table carries them). Every cell is one input, so the network has no notion of
    row, age or adjacency: what it finds, it finds without the grid.
    """

    def __init__(self, n_channels: int, n_bins: int, n_static: int, hidden: int, layers: int, dropout: float,
                 planes=(0, 1)) -> None:
        super().__init__()
        self.planes = [int(p) for p in planes]
        blocks, width = [], len(self.planes) * n_channels * n_bins
        for _ in range(layers):
            blocks += [nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout)]
            width = hidden
        self.body = nn.Sequential(*blocks)
        self.head = _head(width + n_static, hidden, dropout)

    def forward(self, image: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.body(image[:, self.planes].flatten(1)), static], dim=1)).squeeze(1)


class RecordsClassifier(nn.Module):
    """A GRU over the person's observed records only: the long panel, no grid (D53).

    A record is a bin where any row was observed; its input is every row's standardised value
    and mask (item missingness within the record) plus the record's age and the gap since the
    previous record, both on a 0-1 scale over the image's span. Empty bins (not yet entered,
    skipped, after the last interview) are not steps, so neither the mask of whole bins nor
    Delta is given: the time stamps carry when. People with no record get one empty step.
    Bidirectional as two GRUs, each read at the person's last record, so padding never
    enters a state (packed sequences are avoided for the Apple GPU). ``pooling`` and ``statics`` as
    :class:`RecurrentClassifier`'s (D60); attention runs over each direction's records.
    """

    def __init__(self, n_channels: int, n_static: int, hidden: int, layers: int, dropout: float,
                 bidirectional: bool, times, pooling: str = "final", statics: str = "head") -> None:
        super().__init__()
        _check_sequence_options(pooling, statics)
        self.statics = statics
        t = torch.as_tensor(np.asarray(times, dtype=np.float64), dtype=torch.float32)
        self.register_buffer("times", (t - t.min()) / (t.max() - t.min()).clamp_min(1.0))
        n_in = 2 * n_channels + 2 + (n_static if statics == "steps" else 0)
        kwargs = dict(num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.forward_gru = nn.GRU(n_in, hidden, **kwargs)
        self.backward_gru = nn.GRU(n_in, hidden, **kwargs) if bidirectional else None
        self.head = _head(hidden * (2 if bidirectional else 1) + n_static, hidden, dropout)
        self.scores = (nn.ModuleList(nn.Linear(hidden, 1) for _ in range(2 if bidirectional else 1))
                       if pooling == "attention" else None)  # last, so the layers above keep their draws

    def _read(self, gru: nn.GRU, steps: torch.Tensor, seen: torch.Tensor, reverse: bool,
              score: nn.Linear | None = None, static: torch.Tensor | None = None) -> torch.Tensor:
        B, K, D = steps.shape
        rank = torch.arange(K, device=steps.device)
        order = ((~seen).long() * K + (K - 1 - rank if reverse else rank)).argsort(dim=1)  # observed first, in order
        x = steps.gather(1, order[:, :, None].expand(B, K, D))
        t = self.times[order]
        gap = (t - torch.cat([t[:, :1], t[:, :-1]], dim=1)).abs()
        inputs = [x, t[:, :, None], gap[:, :, None]]
        if static is not None:
            inputs.append(static[:, None, :].expand(B, K, static.shape[1]))
        out, _ = gru(torch.cat(inputs, dim=2))
        n_records = seen.sum(dim=1).clamp_min(1)
        if score is not None:
            return _attend(score, out, rank[None, :] < n_records[:, None])
        last = (n_records - 1)[:, None, None].expand(B, 1, out.shape[2])
        return out.gather(1, last).squeeze(1)

    def forward(self, image: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        values, mask = image[:, 0], image[:, 1]  # (B, C, K)
        seen = mask.amax(dim=1) > 0  # (B, K): any row observed in the bin
        steps = torch.cat([values, mask], dim=1).permute(0, 2, 1)  # (B, K, 2C)
        at_steps = static if self.statics == "steps" else None
        scores = list(self.scores) if self.scores is not None else [None, None]
        summary = [self._read(self.forward_gru, steps, seen, False, scores[0], at_steps)]
        if self.backward_gru is not None:
            summary.append(self._read(self.backward_gru, steps, seen, True, scores[1], at_steps))
        return self.head(torch.cat([*summary, static], dim=1)).squeeze(1)


class KernelNet(nn.Module):
    """Convolution stages with any kernels, then the CNN's collapse and head (D30).

    ``stages`` is a list of stages; a stage is a list of branches, each a dict with
    ``kernel: [rows, bins]`` (either may be ``"all"``, the whole axis), ``dilation`` along
    time (default 1) and ``padding`` ``"same"`` (default; zeros, the output keeps the input's
    rows x bins) or ``"valid"`` (none; a whole-axis kernel then collapses that axis to 1).
    Branches of one stage read the same input in parallel, each with its own ReLU; outputs
    of equal shape are concatenated along features and feed the next stage. A last stage
    whose branches end in different shapes (the two-view mix) keeps them apart: each gets
    its own per-bin collapse and bin average, and the vectors meet at the head.

    With ``split_width`` a stage's ``width`` filters are shared out among its branches, so a
    mix has about the parameters of a single-kernel network rather than a multiple.
    """

    def __init__(self, n_channels: int, n_bins: int, n_static: int, width: int, stages: list, hidden: int,
                 dropout: float, split_width: bool = True, pooling: str = "mean", age: bool = False,
                 times=None) -> None:
        super().__init__()
        self.spec: list[list[tuple[tuple[int, int], int, str]]] = []
        self.stages = nn.ModuleList()
        planes, shape = N_PLANES, (n_channels, n_bins)
        out_shapes: list[tuple[int, int, int]] = []
        for s, stage in enumerate(stages):
            branch_width = max(1, round(width / len(stage))) if split_width else width
            convs, specs, out_shapes = nn.ModuleList(), [], []
            for branch in stage:
                rows, bins = (axis if k == "all" else int(k) for k, axis in zip(branch["kernel"], shape))
                dilation, padding = int(branch.get("dilation", 1)), branch.get("padding", "same")
                convs.append(nn.Conv2d(planes, branch_width, (rows, bins), dilation=(1, dilation)))
                specs.append(((rows, bins), dilation, padding))
                if padding == "same":
                    out = shape
                else:
                    out = (shape[0] - rows + 1, shape[1] - dilation * (bins - 1))
                if min(out) < 1:
                    raise ValueError(f"stage {s}: kernel {rows}x{bins} does not fit a {shape[0]}x{shape[1]} input")
                out_shapes.append((branch_width, *out))
            self.stages.append(convs)
            self.spec.append(specs)
            if s < len(stages) - 1:
                if len({o[1:] for o in out_shapes}) != 1:
                    raise ValueError(f"stage {s}: branches end in different shapes, so only a last stage may differ")
                planes, shape = sum(o[0] for o in out_shapes), out_shapes[0][1:]
        # The last stage's outputs, grouped: one group if every branch keeps the same shape.
        same = len({o[1:] for o in out_shapes}) == 1
        self.groups = [list(range(len(out_shapes)))] if same else [[i] for i in range(len(out_shapes))]
        self.collapses = nn.ModuleList(
            nn.Conv1d(sum(out_shapes[i][0] for i in g) * out_shapes[g[0]][1], hidden, 1) for g in self.groups
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden * len(self.groups) + n_static, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )
        self.time_reach = 1 + sum(max(d * (b - 1) for (_, b), d, _ in specs) for specs in self.spec)
        # D57: one pooling per group, created last so the layers above draw the same weights as before.
        self.pools = nn.ModuleList(BinPool(hidden, out_shapes[g[0]][2], pooling, age, times
                                           if out_shapes[g[0]][2] == n_bins else None) for g in self.groups)

    @staticmethod
    def _pad(h: torch.Tensor, kernel: tuple[int, int], dilation: int, padding: str) -> torch.Tensor:
        if padding == "valid":
            return h
        rows, bins = kernel
        span = dilation * (bins - 1)
        top = (rows - 1) // 2
        return F.pad(h, (span // 2, span - span // 2, top, rows - 1 - top))

    def features(self, image: torch.Tensor) -> list[torch.Tensor]:
        """The last stage's feature maps, one tensor per group (see the class docstring)."""
        h = image
        for convs, specs in zip(self.stages, self.spec):
            outs = [self.dropout(F.relu(conv(self._pad(h, *spec)))) for conv, spec in zip(convs, specs)]
            h = torch.cat(outs, dim=1) if len({o.shape[2:] for o in outs}) == 1 else outs
        if isinstance(h, torch.Tensor):
            return [h]
        return [torch.cat([h[i] for i in g], dim=1) for g in self.groups]

    def head_from(self, features: list[torch.Tensor], static: torch.Tensor,
                  seen: torch.Tensor | None = None) -> torch.Tensor:
        pooled = []
        for collapse, pool, f in zip(self.collapses, self.pools, features):
            B, planes, rows, bins = f.shape
            # a group collapsed to one bin (a whole-axis time kernel) has no bins to choose between
            pooled.append(pool(collapse(f.reshape(B, planes * rows, bins)), seen if bins == seen_bins(seen) else None))
        return self.head(torch.cat([*pooled, static], dim=1)).squeeze(1)

    def forward(self, image: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        return self.head_from(self.features(image), static, bins_seen(image))


NETWORKS = ("cnn", "rnn", "kernel_cnn", "flat", "records")


def _pooling(architecture: dict[str, Any]) -> dict[str, Any]:
    """A convolutional network's pooling over bins (D57); the defaults are the pooling of every run before it."""
    return {"pooling": architecture.get("pooling", "mean"), "age": bool(architecture.get("age", False)),
            "times": architecture.get("times")}


def build_network(
    network: str, architecture: dict[str, Any], n_channels: int, n_bins: int, hyper: dict[str, Any], n_static: int = 2
) -> nn.Module:
    kind = architecture.get("type", network)  # a profile may name arms freely and give their type
    # D60: a searched value of an architectural choice (GRU layers, pooling, where statics enter) wins.
    architecture = {**architecture, **{k: hyper[k] for k in ARCHITECTURE_HYPER if k in hyper}}
    if kind == "flat":
        return FlatClassifier(n_channels, n_bins, n_static, hyper["hidden"], architecture.get("layers", 2),
                              hyper["dropout"], architecture.get("planes", (0, 1)))
    if kind == "records":
        times = architecture.get("times", np.arange(n_bins))  # the bins' ages; equal steps on the HRS clock
        if len(times) != n_bins:
            raise ValueError(f"records: {len(times)} bin times for {n_bins} bins")
        return RecordsClassifier(n_channels, n_static, hyper["hidden"], architecture.get("layers", 1), hyper["dropout"],
                                 architecture.get("bidirectional", True), times, architecture.get("pooling", "final"),
                                 architecture.get("statics", "head"))
    if kind == "rnn":
        return RecurrentClassifier(
            n_channels, n_static, hyper["hidden"], architecture["layers"], hyper["dropout"], architecture["bidirectional"],
            architecture.get("pooling", "final"), architecture.get("statics", "head"),
        )
    if kind == "kernel_cnn":
        model = KernelNet(n_channels, n_bins, n_static, hyper["width"], architecture["stages"], architecture["hidden"],
                          hyper["dropout"], architecture.get("split_width", True), **_pooling(architecture))
        # Uncausal and pooled over bins, so the whole image is in view if the reach spans it.
        if architecture.get("require_full_history", True) and model.time_reach < n_bins:
            raise ValueError(f"time reach {model.time_reach} < {n_bins} bins (D13); set require_full_history: false "
                             "only for an arm that is meant not to look across ages")
        return model
    if kind != "cnn":
        raise ValueError(f"network must be one of {NETWORKS}, got {network!r}")
    model = PseudoImageClassifier(
        n_channels, n_static, hyper["width"], tuple(tuple(k) for k in architecture["kernels"]),
        tuple(architecture["dilations"]), architecture["hidden"], hyper["dropout"], architecture["causal"],
        n_bins=n_bins, **_pooling(architecture),
    )
    reach = model.encoder.receptive_field if architecture["causal"] else (model.encoder.receptive_field + 1) // 2
    if reach < n_bins:
        raise ValueError(f"receptive field reaches {reach} bins, the image has {n_bins} (D13)")
    return model


ARCHITECTURE_HYPER = ("layers", "pooling", "statics")  # architecture keys a search may set (D60)


def build_classifier(architecture: dict[str, Any], n_channels: int, n_bins: int, hyper: dict[str, Any]) -> PseudoImageClassifier:
    return build_network("cnn", architecture, n_channels, n_bins, hyper)


OPTIMISERS = ("adam", "adamw")


def make_optimiser(model: nn.Module, hyper: dict[str, Any], training: dict[str, Any]) -> torch.optim.Optimizer:
    """``training.optimizer``: ``adam`` (default, every run so far) or ``adamw``.

    * ``adam`` -- weight decay as an L2 term in the gradient (coupled), on every parameter, so
      Adam's per-parameter scaling weakens it where gradients are large.
    * ``adamw`` -- decoupled weight decay, on weights only: biases and the prevalence intercept
      are not shrunk. Its useful ``weight_decay`` is far larger (~1e-3 to 1e-1) than Adam's.
    """
    kind = training.get("optimizer", "adam")
    if kind not in OPTIMISERS:
        raise ValueError(f"training.optimizer must be one of {OPTIMISERS}, got {kind!r}")
    if kind == "adam":
        return torch.optim.Adam(model.parameters(), lr=hyper["lr"], weight_decay=hyper["weight_decay"])
    decay = [p for p in model.parameters() if p.ndim > 1]
    keep = [p for p in model.parameters() if p.ndim <= 1]
    return torch.optim.AdamW([{"params": decay, "weight_decay": hyper["weight_decay"]},
                              {"params": keep, "weight_decay": 0.0}], lr=hyper["lr"])


SCHEDULES = ("constant", "cosine")


def mask_cells(image: torch.Tensor, share: float, generator: torch.Generator, fill: torch.Tensor) -> torch.Tensor:
    """D60's random cell masking, a training-only augmentation: each observed cell is dropped with probability
    ``share`` -- its value set to the fill (the training mean on the scaled axis), its mask to 0 -- and Delta is
    recounted, so the image is one the person could have had with fewer answers."""
    values, mask = image[:, 0], image[:, 1]
    drop = (torch.rand(mask.shape, generator=generator) < share).to(mask.device) & (mask > 0.5)
    mask = mask.masked_fill(drop, 0.0)
    values = torch.where(drop, fill.to(values.device).expand_as(values), values)
    K = mask.shape[2]
    elapsed = torch.zeros(mask.shape[:2], device=mask.device)
    delta = []
    for t in range(K):  # as shared_hrs_ingest._delta, scaled by K as ``tensors`` scales it
        elapsed = torch.where(mask[:, :, t] > 0.5, torch.zeros_like(elapsed), elapsed + 1)
        delta.append(elapsed)
    return torch.stack([values, mask, torch.stack(delta, dim=2) / K], dim=1)


def fit_classifier(
    train: tuple[torch.Tensor, ...], val: tuple[torch.Tensor, ...], network: str, architecture: dict[str, Any],
    hyper: dict[str, Any], training: dict[str, Any], seed: int, device: torch.device, fill: torch.Tensor | None = None,
) -> tuple[nn.Module, int, float]:
    """Adam (or AdamW, :func:`make_optimiser`) on binary cross-entropy, early stopping on ``val``; best-on-``val`` weights.

    ``batch_size``, ``schedule`` (constant or cosine over ``max_epochs``) and ``cell_mask`` (:func:`mask_cells`) come
    from ``hyper`` when a search sets them (D60), else from ``training``; their defaults are every earlier run's.
    ``fill`` (C, K): an unobserved cell's scaled value, for masking (default 0, the cell_z fill).
    """
    torch.manual_seed(seed)
    train = tuple(t.to(device) for t in train)
    val = tuple(t.to(device) for t in val)
    image, static, y = train
    model = build_network(network, architecture, image.shape[2], image.shape[3], hyper, static.shape[1]).to(device)
    with torch.no_grad():  # start at the prevalence, as the hazard CNN starts at the pooled log-odds (D09)
        prevalence = y.mean().clamp(1e-4, 1 - 1e-4)
        model.head[-1].bias.fill_(float(torch.log(prevalence / (1 - prevalence))))
    optimiser = make_optimiser(model, hyper, training)
    batch_size = int(hyper.get("batch_size", training["batch_size"]))
    schedule = hyper.get("schedule", training.get("schedule", "constant"))
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=training["max_epochs"])
                 if schedule == "cosine" else None)
    share = float(hyper.get("cell_mask", training.get("cell_mask", 0.0)))
    fill = torch.zeros(image.shape[2:]) if fill is None else fill
    masking = torch.Generator().manual_seed(seed + 1)  # its own stream: the batch order is the unmasked run's
    generator = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, stale = float("inf"), None, 0, 0
    for epoch in range(1, training["max_epochs"] + 1):
        model.train()
        for batch in torch.randperm(image.shape[0], generator=generator).to(device).split(batch_size):
            optimiser.zero_grad()
            inputs = mask_cells(image[batch], share, masking, fill) if share > 0 else image[batch]
            F.binary_cross_entropy_with_logits(model(inputs, static[batch]), y[batch]).backward()
            optimiser.step()
        if scheduler is not None:
            scheduler.step()
        model.eval()
        with torch.no_grad():
            loss = float(F.binary_cross_entropy_with_logits(model(val[0], val[1]), val[2]))
        if loss < best - 1e-6:
            best, best_state, best_epoch, stale = loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
            if stale >= training["patience"]:
                break
    model.load_state_dict(best_state)
    return model.eval(), best_epoch, best


@torch.no_grad()
def predict(model: nn.Module, image: torch.Tensor, static: torch.Tensor) -> np.ndarray:
    device = next(model.parameters()).device
    return torch.sigmoid(model(image.to(device), static.to(device))).cpu().numpy().astype(np.float64)


# --- metrics --------------------------------------------------------------------------
def _calibration(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """(calibration-in-the-large, calibration slope) of ``p`` against ``y`` on the logit scale.

    The intercept is the shift ``a`` that makes ``mean(sigmoid(a + logit p))`` equal the observed rate (0 when the
    mean risk is right); the slope is ``b`` in the logistic fit ``y ~ c + b logit p`` (1 when the spread is right,
    under 1 when risks are too extreme). Newton steps on one and two parameters; NaN if they do not settle.
    """
    from scipy.special import expit

    z = np.log(p) - np.log1p(-p)
    a = 0.0
    for _ in range(100):
        q = expit(a + z)
        step = (q.mean() - y.mean()) / max((q * (1 - q)).mean(), 1e-12)
        a -= step
        if abs(step) < 1e-10:
            break
    else:
        a = float("nan")
    beta = np.array([0.0, 1.0])
    design = np.column_stack([np.ones_like(z), z])
    for _ in range(100):
        q = expit(design @ beta)
        hessian = design.T @ (design * (q * (1 - q))[:, None])
        try:
            step = np.linalg.solve(hessian, design.T @ (y - q))
        except np.linalg.LinAlgError:
            return float(a), float("nan")
        beta += step
        if np.abs(step).max() < 1e-10:
            return float(a), float(beta[1])
    return float(a), float("nan")


def classification_metrics(y: np.ndarray, p: np.ndarray, groups: int = 10,
                           flag_share: float | None = None) -> dict[str, float]:
    """Discrimination, accuracy and calibration of ``p``. With ``flag_share`` (D60: the training fold's
    prevalence), also F1 / precision / recall of flagging the top ``flag_share`` of predicted risk, as D55."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    edges = np.quantile(p, np.linspace(0, 1, groups + 1))
    group = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, groups - 1)
    gaps = [(abs(p[group == g].mean() - y[group == g].mean()), (group == g).sum()) for g in range(groups) if (group == g).any()]
    intercept, slope = _calibration(y.astype(float), p)
    out = {
        "auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "ici_decile": float(np.average([g for g, _ in gaps], weights=[w for _, w in gaps])),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "prevalence": float(y.mean()),
    }
    if flag_share is not None:
        flag = p >= np.quantile(p, 1 - flag_share)
        hits = int((flag & (y == 1)).sum())
        precision = hits / max(int(flag.sum()), 1)
        recall = hits / max(int((y == 1).sum()), 1)
        out.update({"f1_flag": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                    "precision_flag": precision, "recall_flag": recall, "flag_share": float(flag_share)})
    return out


# --- one outer fold -------------------------------------------------------------------
@dataclass
class MapTotals:
    """Per-cell sums and observer counts, per map and group, summed over folds."""

    sums: dict[str, np.ndarray]
    counts: dict[str, np.ndarray]

    @classmethod
    def empty(cls) -> MapTotals:
        return cls({}, {})

    def add(self, name: str, per_person: np.ndarray, observed: np.ndarray) -> None:
        total = (per_person * observed).sum(axis=0)
        count = observed.sum(axis=0)
        self.sums[name] = self.sums.get(name, 0) + total
        self.counts[name] = self.counts.get(name, 0) + count


def _grid(grid: dict[str, list]) -> list[dict[str, Any]]:
    return [dict(zip(grid, v)) for v in itertools.product(*grid.values())]


def _split_for_stopping(data: ChronicDataset, rows: np.ndarray, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """About ``fraction`` of the households in ``rows``, held out for early stopping only."""
    fit_idx, stop_idx = household_folds(data.y[rows], data.household[rows], max(2, round(1 / fraction)), seed)[0]
    return rows[fit_idx], rows[stop_idx]


def _train(data: ChronicDataset, fit_rows: np.ndarray, stop_rows: np.ndarray, scaler: Scaler, network: str,
           hyper: dict[str, Any], config: dict[str, Any], seed: int, labels: np.ndarray | None = None):
    """Train on ``fit_rows``, early-stop on ``stop_rows``; ``labels`` (length ``data.n``) replaces ``data.y``."""
    train_t, stop_t = tensors(data, fit_rows, scaler), tensors(data, stop_rows, scaler)
    if labels is not None:
        train_t = (*train_t[:2], torch.from_numpy(labels[fit_rows].astype(np.float32)))
        stop_t = (*stop_t[:2], torch.from_numpy(labels[stop_rows].astype(np.float32)))
    architecture = resolved_architecture(config, network, data)
    configure_torch(config)  # D60: the run's thread count, deterministic kernels
    fill = torch.from_numpy(np.nan_to_num(np.broadcast_to(scaler.image.fill, data.X.shape[1:])).astype(np.float32))
    model, epochs, _ = fit_classifier(
        train_t, stop_t, network, architecture, hyper, config["training"], seed, resolve_device(config["device"]), fill,
    )
    return model, epochs


def resolved_architecture(config: dict[str, Any], network: str, data: ChronicDataset) -> dict[str, Any]:
    """A network's architecture as built: with the bins' ages (``times``) where it reads age and the cohort has
    them (BCS70's sweeps; D53, D57)."""
    architecture = config["networks"][network]["architecture"]
    reads_age = architecture.get("type", network) == "records" or architecture.get("age")
    if reads_age and data.bin_ages is not None:
        architecture = {**architecture, "times": [float(a) for a in data.bin_ages]}
    return architecture


def _labels(data: ChronicDataset, rows: np.ndarray, y_override: np.ndarray | None) -> np.ndarray | None:
    """``data.y`` with ``rows`` set to ``y_override`` (aligned to ``rows``); None when there is none."""
    if y_override is None:
        return None
    labels = data.y.astype(np.float32)
    labels[rows] = y_override
    return labels


def _fit_network(data: ChronicDataset, rows: np.ndarray, network: str, hyper: dict[str, Any], config: dict[str, Any],
                 seed: int, y_override: np.ndarray | None = None, split_seed: int | None = None):
    """One network: scale on ``rows``, hold out ``early_stop_fraction`` of its households for early
    stopping, train on the rest. ``split_seed`` (default ``seed``) draws the held-out households and
    ``seed`` the weights, so a seed refit can keep the split (D31, D56)."""
    scaler = fit_scaler(data, rows, image_scaling(config, network))
    fit_rows, stop_rows = _split_for_stopping(data, rows, config["training"]["early_stop_fraction"],
                                              seed if split_seed is None else split_seed)
    model, epochs = _train(data, fit_rows, stop_rows, scaler, network, hyper, config, seed, _labels(data, rows, y_override))
    return model, scaler, epochs


# --- the K-fold ensemble (D56) ------------------------------------------------------------
MEMBER_STRIDE = 104_729  # member k's seed is seed + k * MEMBER_STRIDE, so member 0 keeps the single fit's seed


def ensemble_size(config: dict[str, Any]) -> int:
    """Members per network fit: ``training.ensemble_folds``; 1 is the single network of every run before D56."""
    return int(config["training"].get("ensemble_folds", 1))


def ensemble_splits(data: ChronicDataset, rows: np.ndarray, k: int, seed: int,
                    y: np.ndarray | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """``k`` household folds of ``rows``, stratified on the outcome, as (fit, stop) row pairs: every household
    is in exactly one stop part and in the other ``k - 1`` fit parts.

    ``k`` is capped at the households holding the rarer class (at least 2), so a small learning-curve
    share keeps a case in every stop part where it can. ``y`` (one per row of ``rows``) replaces the
    outcome, so the shuffled-label control stratifies on the labels it trains on.
    """
    y, house = (data.y[rows] if y is None else np.asarray(y)), data.household[rows]
    rarer = min(np.unique(house[y == c]).size for c in (0, 1))
    k = max(2, min(k, rarer, np.unique(house).size))
    return [(rows[f], rows[s]) for f, s in household_folds(y, house, k, seed)]


@dataclass
class Ensemble:
    """One network fitted ``len(members)`` times on one shared scaler; P(case) is the members' mean.

    Expected Gradients is linear in the explained output, so the ensemble's map is the mean of
    its members' maps when every member uses the same baselines and path samples (same seed).
    """

    members: list[nn.Module]
    scaler: Scaler
    epochs: list[int]

    def member_predictions(self, image: torch.Tensor, static: torch.Tensor) -> np.ndarray:
        """``(members, n)`` P(case)."""
        return np.stack([predict(m, image, static) for m in self.members])

    def predict(self, image: torch.Tensor, static: torch.Tensor) -> np.ndarray:
        return self.member_predictions(image, static).mean(axis=0)

    def expected_gradients(self, image: torch.Tensor, static: torch.Tensor, baselines: torch.Tensor, n_samples: int,
                           seed: int, observed_reference: bool = False,
                           static_baselines: torch.Tensor | None = None) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """EG of the ensemble's P(case): the mean of the members' maps, one member in memory at a time. With
        ``static_baselines`` (D61) the statics move along the path too and ``(cells, statics)`` is returned."""
        cells, statics = 0, 0
        for m in self.members:
            found = expected_gradients(m, image, static, baselines, n_samples, seed, target=torch.sigmoid,
                                       observed_reference=observed_reference, static_baselines=static_baselines)
            if static_baselines is None:
                cells = cells + found
            else:
                cells, statics = cells + found[0], statics + found[1]
        cells = (cells / len(self.members)).astype(np.float32)
        if static_baselines is None:
            return cells
        return cells, (statics / len(self.members)).astype(np.float32)

    def randomised(self, seed: int) -> Ensemble:
        """Every member's weights re-drawn (:func:`randomised_classifier`), each with its own seed."""
        return Ensemble([randomised_classifier(m, seed + k * MEMBER_STRIDE) for k, m in enumerate(self.members)],
                        self.scaler, self.epochs)


def randomised_classifier(model: nn.Module, seed: int) -> nn.Module:
    """Adebayo parameter randomisation (``randomised_copy``), keeping the output bias.

    That bias is the prevalence intercept (``fit_classifier`` starts it at the training log-odds):
    not a weight on any cell, as analysis 02's per-bin baseline, which ``randomised_copy`` keeps
    (D09). Re-drawn, it moves every P(case) toward 0.5 on a rare outcome (new depression 9%,
    dementia 4%), and the control map then shows the probability scale, not the weights (D58).
    """
    clone = randomised_copy(model, seed)
    with torch.no_grad():
        clone.head[-1].bias.copy_(model.head[-1].bias)
    return clone


def check_model_names(config: dict[str, Any], command: str) -> None:
    """Every model a command's settings name is one it fits, checked before any data is read.

    Settings name models by key (``subgroups.consensus``, ``comparisons.ensemble.stacks``,
    ``patterns.gap_models``, ...); a profile whose networks differ, say records in place of the
    RNN, would otherwise fail hours in, or silently drop a panel.
    """
    networks = set(config["networks"])
    problems: list[str] = []

    def need(where: str, names, available: set[str]) -> None:
        missing = sorted({n for n in names if n not in available})
        if missing:
            problems.append(f"{where} names {missing}, not among {sorted(available)}")

    if command == "subgroups":
        spec = config["subgroups"]
        available = set(spec["benchmarks"]) | networks
        need("subgroups.consensus", spec["consensus"], available)
        need("subgroups.comparators", spec["comparators"], available)
        need("subgroups.reference", [spec["reference"]], available)
    elif command == "comparisons":
        from utils.data_analysis_04_hrs_chronic_cnn_comparisons import STACKABLE_BENCHMARKS

        spec = config["comparisons"]
        if "ensemble" in spec.get("parts", ()):
            ens = spec["ensemble"]
            for kind in ("stacks", "averages"):
                for name, models in ens[kind].items():
                    need(f"comparisons.ensemble.{kind}.{name}", models, set(STACKABLE_BENCHMARKS) | networks)
    elif command == "patterns":
        from utils.data_analysis_04_hrs_chronic_cnn_patterns import pattern_networks

        spec = config["patterns"]
        available = set(spec["benchmarks"]) | set(pattern_networks(config))
        need("patterns.comparators", spec["comparators"], available)
        need("patterns.primary", [spec["primary"]], available)
        for panel, models in (spec.get("gap_models") or {}).items():
            need(f"patterns.gap_models.{panel}", models, available)
    elif command == "stability":
        need("stability.networks", config["stability"]["networks"], networks)
    if problems:
        raise ValueError("; ".join(problems))


def eg_observed_reference(config: dict[str, Any]) -> bool:
    """``attribution.reference``: ``observed`` (D58) or ``any`` (every map before D58)."""
    reference = config["attribution"].get("reference", "any")
    if reference not in ("any", "observed"):
        raise ValueError(f"attribution.reference must be 'any' or 'observed', got {reference!r}")
    return reference == "observed"


def fit_ensemble(data: ChronicDataset, rows: np.ndarray, network: str, hyper: dict[str, Any], config: dict[str, Any],
                 seed: int, y_override: np.ndarray | None = None) -> Ensemble:
    """``ensemble_size(config)`` networks, each trained on all but one household fold of ``rows`` and
    early-stopped on that fold, so every household trains ``K - 1`` members and stops one (D56).

    One scaler, fitted on all of ``rows``, serves every member, so the members read the same tensors
    and share Expected Gradients baselines. With ``ensemble_folds: 1``, the single network of every
    run before D56 (``_fit_network``), seed for seed.
    """
    if ensemble_size(config) == 1:
        model, scaler, epochs = _fit_network(data, rows, network, hyper, config, seed, y_override)
        return Ensemble([model], scaler, [epochs])
    scaler = fit_scaler(data, rows, image_scaling(config, network))
    labels = _labels(data, rows, y_override)
    members, epochs = [], []
    for k, (fit_rows, stop_rows) in enumerate(ensemble_splits(data, rows, ensemble_size(config), seed, y_override)):
        model, best = _train(data, fit_rows, stop_rows, scaler, network, hyper, config, seed + k * MEMBER_STRIDE, labels)
        members.append(model)
        epochs.append(best)
    return Ensemble(members, scaler, epochs)


def member_metrics(y: np.ndarray, member_p: np.ndarray) -> dict[str, Any]:
    """Each member scored alone on the test fold: their mean metrics, and each member's AUC (D56).

    Set against the ensemble's own metrics, this separates what averaging adds from what the
    members reach on their own.
    """
    scored = [classification_metrics(y, p) for p in member_p]
    return {"n": len(scored), "auc": [s["auc"] for s in scored],
            "metrics_mean": {m: float(np.mean([s[m] for s in scored])) for m in scored[0]}}


def members_mean(per_fold: list[dict[str, Any]], networks) -> dict[str, dict[str, float]]:
    """Over folds, each network's mean single-member metrics (``run_fold``'s ``<network>/members``)."""
    return {net: {m: float(np.mean([f[net]["members"]["metrics_mean"][m] for f in per_fold]))
                  for m in per_fold[0][net]["members"]["metrics_mean"]}
            for net in networks if "members" in per_fold[0].get(net, {})}


def tune(data: ChronicDataset, rows: np.ndarray, network: str, config: dict[str, Any], seed: int,
         progress: Callable[[str, float], None] | None = None) -> tuple[dict[str, Any], list]:
    """Pick hyperparameters by mean inner-fold log loss. Inner scores are never reported as results.

    ``progress``: as :func:`run_fold`'s, called after each search trial (D60's search only).

    Each inner fit trains on its fit part and early-stops on its validation part, as LightGBM's
    tuning does (D56). With ``ensemble_folds: 1`` the fit part is split again for early stopping,
    as in every run before D56.
    """
    if "space" in config["networks"][network]:
        return search(data, rows, network, config, seed, progress)
    grid = _grid(config["networks"][network]["grid"])
    if len(grid) == 1:
        return grid[0], []
    inner = household_folds(data.y[rows], data.household[rows], config["inner_folds"], seed)
    scores = [{**hyper, "inner_log_loss": _inner_loss(data, rows, inner, network, hyper, config, seed + 7919 * (g + 1))}
              for g, hyper in enumerate(grid)]
    best = min(range(len(grid)), key=lambda g: scores[g]["inner_log_loss"])
    return grid[best], scores


def _inner_loss(data: ChronicDataset, rows: np.ndarray, inner: list, network: str, hyper: dict[str, Any],
                config: dict[str, Any], seed: int, epochs: list[int] | None = None) -> float:
    """Mean validation log loss of ``hyper`` over the inner folds; fold ``k`` fits with seed ``seed + k``.
    ``epochs``, when given, receives each inner fit's best epoch (the ensemble path only)."""
    legacy = ensemble_size(config) == 1
    losses = []
    for k, (fit_idx, val_idx) in enumerate(inner):
        if legacy:
            model, scaler, _ = _fit_network(data, rows[fit_idx], network, hyper, config, seed + k)
        else:
            scaler = fit_scaler(data, rows[fit_idx], image_scaling(config, network))
            model, best_epoch = _train(data, rows[fit_idx], rows[val_idx], scaler, network, hyper, config, seed + k)
            if epochs is not None:
                epochs.append(best_epoch)
        val_t = tensors(data, rows[val_idx], scaler)
        losses.append(log_loss(val_t[2].numpy(), np.clip(predict(model, *val_t[:2]), 1e-6, 1 - 1e-6), labels=[0, 1]))
    return float(np.mean(losses))


def _suggest(trial, name: str, spec: Any) -> Any:
    """A list is a categorical choice; ``{low, high, log, int}`` a range."""
    if isinstance(spec, list):
        return trial.suggest_categorical(name, spec)
    if spec.get("int"):
        return trial.suggest_int(name, int(spec["low"]), int(spec["high"]), log=bool(spec.get("log", False)))
    return trial.suggest_float(name, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log", False)))


def search(data: ChronicDataset, rows: np.ndarray, network: str, config: dict[str, Any], seed: int,
           progress: Callable[[str, float], None] | None = None) -> tuple[dict[str, Any], list]:
    """D60's network search: Optuna TPE over the network's ``space``, ``search.trials`` trials, each scored by mean
    inner-fold log loss on the same household folds a grid uses. Sequential and seeded from ``seed``, so a cell
    repeats its search exactly. Returns the best trial's values and the trial log (values, loss), in trial order.
    ``progress`` gets a line per trial: its number, each inner fit's best epoch, its loss, and its seconds.
    The budget is ``search`` (``trials``, ``startup_trials``), updated by the network's own ``search`` if it has one."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    space = config["networks"][network]["space"]
    spec = {**config.get("search", {}), **config["networks"][network].get("search", {})}
    inner = household_folds(data.y[rows], data.household[rows], config["inner_folds"], seed)

    trials = int(spec.get("trials", 40))

    def objective(trial) -> float:
        hyper = {name: _suggest(trial, name, values) for name, values in space.items()}
        start, epochs = time.perf_counter(), []
        loss = _inner_loss(data, rows, inner, network, hyper, config, seed + 7919 * (trial.number + 1), epochs)
        if progress:
            progress(f"{network} trial {trial.number + 1}/{trials} epochs {','.join(map(str, epochs))} "
                     f"loss {loss:.4f}", time.perf_counter() - start)
        return loss

    sampler = optuna.samplers.TPESampler(seed=seed % 2**31, n_startup_trials=int(spec.get("startup_trials", 10)))
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=trials)
    log = [{**t.params, "inner_log_loss": t.value} for t in study.trials]
    return {name: study.best_trial.params[name] for name in space}, log


def run_fold(data: ChronicDataset, fold: int, train: np.ndarray, test: np.ndarray, config: dict[str, Any],
             maps: MapTotals, seed: int | None = None,
             predictions_out: dict[str, np.ndarray] | None = None, explain_maps: bool = True,
             progress: Callable[[str, float], None] | None = None) -> dict[str, Any]:
    """Fit every model on ``train``, score on ``test``, add each network's maps to ``maps``.

    Map names are ``<network>/<kind>/<group>``: kinds ``eg_signed`` and ``eg_abs``; groups ``cases``, ``controls`` and ``all``. Every network is
    a :func:`fit_ensemble`; its maps and its sanity controls are the ensemble's (member means). ``seed``: a D60
    cell's seed (shared_design); by default the fold's own, as every run before D60. ``predictions_out``, when
    given, receives each model's test-fold P(case) (per person: never put into a report, D22). ``explain_maps``
    False skips the maps and their sanity controls (D60, Gate 2: development repeats after the first). ``progress``,
    when given, is called with each stage's name and seconds as it ends (benchmarks, each network, its maps).
    """
    if seed is None:
        seed = seed_for(data.condition, data.status_bin, f"fold{fold}")
    y_train, y_test = data.y[train], data.y[test]
    out: dict[str, Any] = {"metrics": {}, "seconds": {}, "sanity": {}}

    if config.get("run_benchmarks", True):
        inner = household_folds(y_train, data.household[train], config["inner_folds"], seed + 7)
        predictions, out["benchmarks"], out["seconds"]["benchmarks"] = fit_benchmarks(data, train, test, config, seed, inner)
        for name, p in predictions.items():
            out["metrics"][name] = classification_metrics(y_test, p, flag_share=float(y_train.mean()))
        if progress:
            progress("benchmarks", float(sum(out["seconds"]["benchmarks"].values())))
    else:
        predictions = {}

    # The same explained people and Expected Gradients baselines for every network.
    att = config["attribution"]
    rng = np.random.default_rng(seed + 2)
    explain = np.sort(rng.choice(len(test), size=min(att["n_explain"], len(test)), replace=False))
    baseline_rows = rng.choice(len(train), size=min(att["n_baselines"], len(train)), replace=False)
    observed = data.M[test][explain]
    cases = y_test[explain] == 1

    for network in config["networks"]:
        start = time.perf_counter()
        net_seed = network_seed(seed, network)
        hyper, inner_scores = tune(data, train, network, config, net_seed, progress)
        model = fit_ensemble(data, train, network, hyper, config, net_seed + 1)
        scaler = model.scaler
        image, static_t, _ = tensors(data, test, scaler)
        member_p = model.member_predictions(image, static_t)
        predictions[network] = member_p.mean(axis=0)
        out["metrics"][network] = classification_metrics(y_test, predictions[network], flag_share=float(y_train.mean()))
        out[network] = {"hyperparameters": hyper, "best_epoch": model.epochs, "inner_scores": inner_scores,
                        "members": member_metrics(y_test, member_p)}
        if scaler.image.method != "cell_z":  # per-channel; min and max are one person's values and stay local (D22)
            out[network]["image_scaling"] = {"method": scaler.image.method, **{
                k: v for k, v in scaler.image.stats().items() if k not in ("minimum", "maximum")}}
        out["seconds"][network] = time.perf_counter() - start
        if progress:
            progress(f"{network} search and fit", out["seconds"][network])
        if not explain_maps:
            continue

        start = time.perf_counter()
        baselines = tensors(data, train, scaler)[0][baseline_rows]

        def attributions(m: Ensemble) -> dict[str, np.ndarray]:
            eg = m.expected_gradients(image[explain], static_t[explain], baselines, att["n_samples"], net_seed + 3,
                                      eg_observed_reference(config))
            return {"eg_signed": eg, "eg_abs": np.abs(eg)}

        found = attributions(model)
        for kind, per_person in found.items():
            maps.add(f"{network}/{kind}/cases", per_person[cases], observed[cases])
            maps.add(f"{network}/{kind}/controls", per_person[~cases], observed[~cases])
            maps.add(f"{network}/{kind}/all", per_person, observed)

        def compared(found: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            """Population map of |EG| (``population_map``), as ``eg``."""
            return {("eg" if k == "eg_signed" else k): population_map(v, observed)[0]
                    for k, v in found.items() if k != "eg_abs"}

        reference = compared(found)

        def compare(tag: str, m) -> None:
            for kind, control_map in compared(attributions(m)).items():
                total = reference[kind].sum()
                out["sanity"][f"{network}_{tag}_{kind}_similarity"] = map_similarity(reference[kind], control_map)
                out["sanity"][f"{network}_{tag}_{kind}_mass_ratio"] = (
                    float(control_map.sum() / total) if total > 0 else float("nan")
                )

        if config["sanity"]["param_random"]:
            compare("param_random", model.randomised(net_seed + 4))
        if fold in config["sanity"]["label_random_folds"]:
            shuffled = np.random.default_rng(seed + 5).permutation(y_train)  # one permutation for every network
            shuffled_model = fit_ensemble(data, train, network, hyper, config, net_seed + 6, y_override=shuffled)
            compare("label_random", shuffled_model)
        out["seconds"][f"{network}_maps"] = time.perf_counter() - start
        if progress:
            progress(f"{network} maps and controls", out["seconds"][f"{network}_maps"])
    if data.label_age is not None:  # the canvas test: does a model beat age within an age band?
        out["auc_by_age"] = auc_by_age(y_test, data.label_age[test], predictions)
    if predictions_out is not None:
        predictions_out.update(predictions)
    return out


def auc_by_age(y: np.ndarray, age: np.ndarray, predictions: dict[str, np.ndarray]) -> dict[str, Any]:
    """AUC of each model inside each age band of the label (``AGE_BANDS``); a band with fewer than
    ``MIN_CELL`` cases or controls is left out, so its head counts are not reported either."""
    from utils.shared_hrs_chronic import AGE_BANDS, _band_name
    from utils.shared_secure_report import MIN_CELL

    table = {}
    for lo, hi in AGE_BANDS:
        inside = (age >= lo) & (age < (np.inf if hi is None else hi))
        cases = int(y[inside].sum())
        if cases < MIN_CELL or int(inside.sum()) - cases < MIN_CELL:
            continue
        table[_band_name(lo, hi)] = {"n": int(inside.sum()), "cases": cases,
                                     **{m: float(roc_auc_score(y[inside], p[inside])) for m, p in predictions.items()}}
    return table


# --- the figure ---------------------------------------------------------------------------
def _panel_values(values) -> np.ndarray:
    return np.array([[np.nan if v is None else v for v in row] for row in values], dtype=float)


def map_figure(condition_report: dict[str, Any], channel_names: list[str], style: dict[str, Any],
               channel_domains: list[str] | None = None):
    """One row per network in the report: Expected Gradients on P(case), signed, over everyone; and
    |Expected Gradients|, cases minus controls. Grad-CAM, in reports before D58, is not drawn."""
    from matplotlib.figure import Figure

    maps = condition_report["maps"]
    dataset = condition_report["dataset"]
    ages = [50 + 2 * b for b in range(dataset["image_bins"])]
    networks = [n for n, kinds in maps.items() if "eg_signed" in kinds and "eg_abs" in kinds]
    if not networks:
        raise ValueError("no network in the report has Expected Gradients maps")
    panels = []
    for network in networks:
        panels += [
            (f"{network}: Expected Gradients on P(case), signed", maps[network]["eg_signed"]["all"],
             style["diverging_cmap"], True),
            (f"{network}: |Expected Gradients|, cases minus controls", maps[network]["eg_abs"]["difference"],
             style["diverging_cmap"], True),
        ]
    domains = channel_domains or [n for n in ("upstream", "midstream", "downstream") for _ in range(len(channel_names) // 3)]
    boundaries = [i - 0.5 for i in range(1, len(domains)) if domains[i] != domains[i - 1]]
    width, height = style["figsize"]
    fig = Figure(figsize=(width * 2 / 3, height / 2 * len(networks) * max(1.0, len(channel_names) / 12) ** 0.6),
                 dpi=style["dpi"])
    axes = np.atleast_2d(fig.subplots(len(networks), 2))
    for ax, (title, values, cmap, centred) in zip(axes.ravel(), panels):
        values = _panel_values(values)
        limit = np.nanmax(np.abs(values)) if np.isfinite(values).any() else 1.0
        kwargs = {"vmin": -limit, "vmax": limit} if centred else {"vmin": 0}
        mesh = ax.imshow(values, aspect="auto", interpolation="nearest", cmap=cmap, **kwargs)
        ax.set_title(title, fontsize=style["label_fs"], loc="left")
        ax.set_xticks(range(0, len(ages), 2))
        ax.set_xticklabels([str(a) for a in ages[::2]], fontsize=style["tick_fs"])
        ax.set_xlabel("age at start of bin", fontsize=style["tick_fs"])
        ax.set_yticks(range(len(channel_names)))
        ax.set_yticklabels(channel_names, fontsize=style["tick_fs"])
        for boundary in boundaries:
            ax.axhline(boundary, color=style["separator_color"], linewidth=1.0)
        fig.colorbar(mesh, ax=ax, fraction=0.04, pad=0.02)
    lo, hi = dataset["status_ages"]
    fig.suptitle(
        f"{dataset['title']} age {lo}-{hi}: cases {dataset['cases']}, controls {dataset['controls']}",
        fontsize=style["title_fs"],
    )
    fig.text(
        0.01, 0.005,
        "Each cell: mean over the test people who observed it, all folds. Blank: fewer than the report's "
        "min_cell observers (suppressed) or never asked.\nRead the difference panels: raw maps also track "
        "feature magnitude, which cases and controls share.",
        fontsize=style["tick_fs"], color=style["roles"]["footer"],
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return fig


# --- the average life image (D28) ---------------------------------------------------------
def average_image(data: ChronicDataset, min_cell: int) -> dict[str, np.ndarray]:
    """Per-cell totals and head counts for the peer-standardised mean image of each group.

    Each cell is standardised against everyone kept who observed it (same channel, same
    age bin), so a group's mean reads as SD from same-age peers, as in the simulation's
    images. Returns raw totals and counts: suppress through ``SecureReport.mean_map``.
    ``peer_sd`` is NaN where fewer than ``min_cell`` people observed the cell.
    """
    X = data.X.astype(np.float64)
    observed = data.M
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # cells nobody observed
        mean = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
    n_all = observed.sum(axis=0)
    sd = np.where((n_all >= min_cell) & (sd > 1e-8), sd, np.nan)
    z = (X - mean) / sd
    totals: dict[str, np.ndarray] = {
        "peer_mean/total": np.where(observed, X, 0.0).sum(axis=0),
        "peer_mean/count": n_all,
        "peer_sd": sd,
    }
    for group, rows in (("cases", data.y == 1), ("controls", data.y == 0), ("all", np.ones(data.n, dtype=bool))):
        seen = observed[rows] & np.isfinite(z[rows])
        totals[f"{group}/total"] = np.where(seen, z[rows], 0.0).sum(axis=0)
        totals[f"{group}/count"] = seen.sum(axis=0)
        totals[f"{group}/n"] = np.array(int(rows.sum()))
    return totals


def observed_share(count: np.ndarray, n: int, min_cell: int) -> np.ndarray:
    """Share of a group observing each cell; NaN where fewer than ``min_cell`` did."""
    count = np.asarray(count)
    return np.where(count >= min_cell, count / max(n, 1), np.nan)


def average_image_section(report: Any, data: ChronicDataset) -> dict[str, Any]:
    """The report's ``images`` block for one outcome: group means through ``report.mean_map`` (D28)."""
    totals = average_image(data, report.min_cell)
    means = {group: np.array(report.mean_map(totals[f"{group}/total"], totals[f"{group}/count"]), dtype=float)
             for group in ("cases", "controls", "all")}
    return {
        "min_cell": report.min_cell,
        "cases": means["cases"],
        "controls": means["controls"],
        "difference": means["cases"] - means["controls"],  # NaN (suppressed) stays null
        "observed_share": observed_share(totals["all/count"], int(totals["all/n"]), report.min_cell),
        "cases_observed_share": observed_share(totals["cases/count"], int(totals["cases/n"]), report.min_cell),
        "controls_observed_share": observed_share(totals["controls/count"], int(totals["controls/n"]), report.min_cell),
        "peer_mean": report.mean_map(totals["peer_mean/total"], totals["peer_mean/count"]),
        "peer_sd": totals["peer_sd"],
    }


def average_image_figure(condition_report: dict[str, Any], channel_names: list[str], style: dict[str, Any],
                         channel_domains: list[str] | None = None):
    """The average life image: observed share, cases, controls, cases minus controls.

    Columns are HRS two-year bins from 50, or BCS70 sweeps when the dataset lists ``image_sweeps`` (D49).
    """
    import matplotlib
    from matplotlib.figure import Figure

    images = condition_report["images"]
    dataset = condition_report["dataset"]
    sweeps = dataset.get("image_sweeps")
    ages = list(sweeps) if sweeps else [50 + 2 * b for b in range(dataset["image_bins"])]
    step = 1 if sweeps else 2
    cases, controls = _panel_values(images["cases"]), _panel_values(images["controls"])
    limit = np.nanmax(np.abs(np.concatenate([cases, controls]))) if np.isfinite(cases).any() else 1.0
    difference = _panel_values(images["difference"])
    spread = np.nanmax(np.abs(difference)) if np.isfinite(difference).any() else 1.0
    panels = [
        ("Share observed, everyone", _panel_values(images["observed_share"]), style["share_cmap"], (0.0, 1.0),
         "share of people"),
        (f"Cases (n = {dataset['cases']})", cases, style["diverging_cmap"], (-limit, limit), "SD from same-age peers"),
        (f"Controls (n = {dataset['controls']})", controls, style["diverging_cmap"], (-limit, limit),
         "SD from same-age peers"),
        ("Cases minus controls", difference, style["diverging_cmap"], (-spread, spread), "difference in SD"),
    ]
    domains = channel_domains or [n for n in ("upstream", "midstream", "downstream") for _ in range(len(channel_names) // 3)]
    boundaries = [i - 0.5 for i in range(1, len(domains)) if domains[i] != domains[i - 1]]
    width, height = style["figsize_average"]
    fig = Figure(figsize=(width, height * max(1.0, len(channel_names) / 12) ** 0.6), dpi=style["dpi"])
    axes = fig.subplots(1, len(panels), sharey=True)
    for i, (ax, (title, values, cmap_name, (vmin, vmax), label)) in enumerate(zip(axes, panels)):
        cmap = matplotlib.colormaps[cmap_name].with_extremes(bad=style["missing_color"])
        mesh = ax.imshow(np.ma.masked_invalid(values), aspect="auto", interpolation="nearest", cmap=cmap,
                         vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=style["label_fs"], loc="left")
        ax.set_xticks(range(0, len(ages), step))
        ax.set_xticklabels([str(a) for a in ages[::step]], fontsize=style["tick_fs"])
        ax.set_xlabel("age at sweep" if sweeps else "age at start of bin", fontsize=style["tick_fs"])
        if i == 0:
            ax.set_yticks(range(len(channel_names)))
            ax.set_yticklabels([n.replace("_", " ") for n in channel_names], fontsize=style["tick_fs"])
        for boundary in boundaries:
            ax.axhline(boundary, color=style["separator_color"], linewidth=1.0)
        bar = fig.colorbar(mesh, ax=ax, fraction=0.05, pad=0.02)
        bar.set_label(label, fontsize=style["tick_fs"])
        bar.ax.tick_params(labelsize=style["tick_fs"])
    if sweeps:
        fig.suptitle(f"Average life image, sweeps at ages {ages[0]}-{ages[-1]}: {dataset['title']}",
                     fontsize=style["title_fs"])
    else:
        lo, hi = dataset["status_ages"]
        fig.suptitle(f"Average life image, ages 50-{lo}: {dataset['title']} age {lo}-{hi}", fontsize=style["title_fs"])
    fig.text(
        0.01, 0.005,
        "Each cell is standardised against everyone observed in that channel at that age, then averaged over the "
        f"group's observers. Grey: fewer than {condition_report['images']['min_cell']} observers (suppressed) or "
        "never asked.",
        fontsize=style["tick_fs"], color=style["roles"]["footer"],
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    return fig


# --- the kernel experiment's figures (D30) -------------------------------------------------
def kernel_auc_figure(condition_report: dict[str, Any], style: dict[str, Any], references: dict[str, float] | None = None,
                      title: str = "kernel arms"):
    """Each arm's test AUC per fold (dots) and mean (bar), arms in config order."""
    from matplotlib.figure import Figure

    folds = condition_report["folds"]
    arms = list(condition_report["metrics_mean"])
    fig = Figure(figsize=(style["figsize"][0], style["figsize"][1] * 0.5), dpi=style["dpi"])
    ax = fig.subplots()
    means = [condition_report["metrics_mean"][a]["auc"] for a in arms]
    ax.bar(range(len(arms)), means, color=style["series_colors"][0], alpha=0.35, width=0.6)
    for i, arm in enumerate(arms):
        ax.scatter([i] * len(folds), [f["metrics"][arm]["auc"] for f in folds], s=14, color=style["series_colors"][0], zorder=3)
    for k, (name, value) in enumerate((references or {}).items()):
        ax.axhline(value, color=style["series_colors"][3 - k % 2], linewidth=1, linestyle="--", label=f"{name} {value:.3f}")
    if references:
        ax.legend(fontsize=style["legend_fs"], loc="lower right")
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(arms, rotation=45, ha="right", fontsize=style["tick_fs"])
    lo = min(f["metrics"][a]["auc"] for f in folds for a in arms)
    ax.set_ylim(lo - 0.01, max(means + list((references or {}).values())) + 0.01)
    ax.set_ylabel("test AUC (dots: folds, bar: mean)", fontsize=style["label_fs"])
    ax.set_title(f"{condition_report['dataset']['title']} age {'-'.join(map(str, condition_report['dataset']['status_ages']))}: "
                 f"{title}", fontsize=style["title_fs"], loc="left")
    fig.tight_layout()
    return fig


def kernel_map_figure(condition_report: dict[str, Any], channel_names: list[str], style: dict[str, Any],
                      channel_domains: list[str], kind: str = "eg_abs"):
    """One small cases-minus-controls map per arm: ``eg_abs`` (|Expected Gradients|) or ``eg_signed``."""
    from matplotlib.figure import Figure

    maps = condition_report["maps"]
    arms = [a for a in condition_report["metrics_mean"] if a in maps and kind in maps[a]]
    cols = 5
    rows = -(-len(arms) // cols)
    fig = Figure(figsize=(style["figsize"][0] * 1.2, 4.2 * rows), dpi=style["dpi"])
    axes = np.atleast_2d(fig.subplots(rows, cols))
    boundaries = [i - 0.5 for i in range(1, len(channel_domains)) if channel_domains[i] != channel_domains[i - 1]]
    ages = [50 + 2 * b for b in range(condition_report["dataset"]["image_bins"])]
    for ax in axes.ravel()[len(arms):]:
        ax.set_axis_off()
    for i, (ax, arm) in enumerate(zip(axes.ravel(), arms)):
        values = _panel_values(maps[arm][kind]["difference"])
        limit = np.nanmax(np.abs(values)) if np.isfinite(values).any() and np.nanmax(np.abs(values)) > 0 else 1.0
        ax.imshow(values, aspect="auto", interpolation="nearest", cmap=style["diverging_cmap"], vmin=-limit, vmax=limit)
        auc = condition_report["metrics_mean"][arm]["auc"]
        ax.set_title(f"{arm}  (AUC {auc:.3f})", fontsize=style["label_fs"], loc="left")
        ax.set_xticks(range(0, len(ages), 3))
        ax.set_xticklabels([str(a) for a in ages[::3]], fontsize=style["tick_fs"])
        ax.set_yticks(range(len(channel_names)) if i % cols == 0 else [])
        if i % cols == 0:
            ax.set_yticklabels(channel_names, fontsize=style["tick_fs"] - 2)
        for boundary in boundaries:
            ax.axhline(boundary, color=style["separator_color"], linewidth=0.8)
    label = {"eg_abs": "|Expected Gradients|", "eg_signed": "Expected Gradients, signed"}.get(kind, kind)
    fig.suptitle(f"{label}, cases minus controls, per arm (each panel on its own symmetric scale)",
                 fontsize=style["title_fs"])
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig
