"""D56: the K-fold network ensemble, and tuning that early-stops on the inner validation fold."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

import utils.data_analysis_04_hrs_chronic_cnn as cnn_module
from utils.data_analysis_02_pseudo_image_cnn_model import expected_gradients
from utils.data_analysis_04_hrs_chronic_cnn import (
    Ensemble,
    _fit_network,
    ensemble_splits,
    fit_ensemble,
    household_folds,
    member_metrics,
    members_mean,
    randomised_classifier,
    tensors,
    tune,
)
from utils.shared_hrs_chronic import ChronicDataset

C, K = 3, 6


def dataset(n: int = 120, seed: int = 0, cases: float = 0.3) -> ChronicDataset:
    """Random images; people in pairs share a household, as spouses do."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, C, K))
    M = rng.random((n, C, K)) < 0.8
    y = (rng.random(n) < cases).astype(float)
    y[:2], y[2:4] = 1, 0  # both classes, whatever the draw
    return ChronicDataset(X=np.where(M, X, np.nan), M=M, Delta=np.zeros((n, C, K)), static=rng.normal(size=(n, 2)),
                          static_names=("a", "b"), channel_names=tuple(f"c{i}" for i in range(C)),
                          channel_domains=("d",) * C, y=y, household=np.arange(n) // 2, condition="t",
                          status_bin=K + 1, report={})


def config(ensemble_folds: int = 3, grid: dict | None = None) -> dict:
    return {
        "networks": {
            "rnn": {"architecture": {"layers": 1, "bidirectional": True},
                    "grid": grid or {"hidden": [4], "lr": [0.01], "weight_decay": [0.0], "dropout": [0.0]}},
            "cnn": {"architecture": {"kernels": [[2, 3]], "dilations": [1, 2, 4], "hidden": 4, "causal": False},
                    "grid": {"width": [4], "lr": [0.01], "weight_decay": [0.0], "dropout": [0.0]}},
        },
        "training": {"batch_size": 64, "max_epochs": 3, "patience": 2, "ensemble_folds": ensemble_folds,
                     "early_stop_fraction": 0.2},
        "inner_folds": 2,
        "device": "cpu",
    }


RNN_HYPER = {"hidden": 4, "lr": 0.01, "weight_decay": 0.0, "dropout": 0.0}
CNN_HYPER = {"width": 4, "lr": 0.01, "weight_decay": 0.0, "dropout": 0.0}


# --- the splits -------------------------------------------------------------------------------------
def test_every_household_stops_one_member_and_trains_the_rest() -> None:
    data = dataset()
    rows = np.arange(10, data.n)  # a training fold, not every row
    splits = ensemble_splits(data, rows, 5, seed=3)
    assert len(splits) == 5
    houses = np.unique(data.household[rows])
    stops = {h: 0 for h in houses}
    fits = {h: 0 for h in houses}
    for fit, stop in splits:
        assert np.intersect1d(fit, stop).size == 0
        assert np.array_equal(np.sort(np.concatenate([fit, stop])), rows)  # nothing outside rows, nothing lost
        assert np.intersect1d(data.household[fit], data.household[stop]).size == 0  # no household split
        for h in np.unique(data.household[stop]):
            stops[h] += 1
        for h in np.unique(data.household[fit]):
            fits[h] += 1
    assert set(stops.values()) == {1}
    assert set(fits.values()) == {4}
    assert all(data.y[stop].sum() > 0 for _, stop in splits)  # stratified: a case in every stop part


def test_members_are_capped_at_the_households_of_the_rarer_class() -> None:
    data = dataset(cases=0.0)
    data.y[:] = 0
    data.y[[0, 10, 20]] = 1  # three case households
    splits = ensemble_splits(data, np.arange(data.n), 5, seed=1)
    assert len(splits) == 3
    assert all(data.y[stop].sum() == 1 for _, stop in splits)


# --- tuning -----------------------------------------------------------------------------------------
class _Constant(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, image, static):
        return self.bias.expand(image.shape[0])


def _recording(monkeypatch) -> list[tuple[int, int]]:
    seen: list[tuple[int, int]] = []

    def fake(train, val, *args, **kwargs):
        seen.append((len(train[2]), len(val[2])))
        return _Constant(), 1, 0.0

    monkeypatch.setattr(cnn_module, "fit_classifier", fake)
    return seen


def test_tune_early_stops_on_the_inner_validation_fold(monkeypatch) -> None:
    data = dataset()
    rows = np.arange(data.n)
    cfg = config(ensemble_folds=3, grid={"hidden": [4, 8], "lr": [0.01], "weight_decay": [0.0], "dropout": [0.0]})
    seen = _recording(monkeypatch)
    tune(data, rows, "rnn", cfg, seed=11)
    inner = household_folds(data.y[rows], data.household[rows], cfg["inner_folds"], 11)
    expected = [(len(f), len(v)) for f, v in inner] * 2  # two grid points, the same inner folds
    assert seen == expected  # the whole fit part trains; the validation part stops it: no second split


def test_tune_keeps_the_old_double_split_with_one_member(monkeypatch) -> None:
    data = dataset()
    rows = np.arange(data.n)
    cfg = config(ensemble_folds=1, grid={"hidden": [4, 8], "lr": [0.01], "weight_decay": [0.0], "dropout": [0.0]})
    seen = _recording(monkeypatch)
    tune(data, rows, "rnn", cfg, seed=11)
    inner = household_folds(data.y[rows], data.household[rows], cfg["inner_folds"], 11)
    for (n_train, n_stop), (fit, _) in zip(seen, inner * 2):
        assert n_train + n_stop == len(fit)  # the fit part, split again for stopping (every run before D56)
        assert 0 < n_stop < len(fit) / 2


# --- the ensemble -----------------------------------------------------------------------------------
def test_fit_ensemble_trains_one_member_per_fold_and_one_member_is_the_old_fit() -> None:
    data = dataset()
    rows = np.arange(data.n)
    ens = fit_ensemble(data, rows, "rnn", RNN_HYPER, config(3), seed=5)
    assert len(ens.members) == len(ens.epochs) == 3
    image, static, _ = tensors(data, rows, ens.scaler)
    member_p = ens.member_predictions(image, static)
    assert member_p.shape == (3, data.n)
    assert not np.allclose(member_p[0], member_p[1])  # each member its own fold and seed

    single = fit_ensemble(data, rows, "rnn", RNN_HYPER, config(1), seed=5)
    model, scaler, epochs = _fit_network(data, rows, "rnn", RNN_HYPER, config(1), 5)
    assert single.epochs == [epochs]
    assert np.array_equal(single.predict(*tensors(data, rows, single.scaler)[:2]),
                          cnn_module.predict(model, *tensors(data, rows, scaler)[:2]))


def test_shuffled_labels_reach_every_member(monkeypatch) -> None:
    data = dataset()
    rows = np.arange(20, data.n)
    labels_seen = []

    def fake(train, val, *args, **kwargs):
        labels_seen.append((train[2].numpy(), val[2].numpy()))
        return _Constant(), 1, 0.0

    monkeypatch.setattr(cnn_module, "fit_classifier", fake)
    flipped = 1 - data.y[rows]
    fit_ensemble(data, rows, "rnn", RNN_HYPER, config(3), seed=2, y_override=flipped)
    total = sum(len(t) + len(v) for t, v in labels_seen)
    assert total == 3 * len(rows)  # each row trains two members and stops one
    assert sum(t.sum() + v.sum() for t, v in labels_seen) == pytest.approx(3 * flipped.sum())


class _MeanOf(nn.Module):
    """The ensemble as one network: the logit of its members' mean P(case)."""

    def __init__(self, members: list[nn.Module]) -> None:
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, image, static):
        p = torch.stack([torch.sigmoid(m(image, static)) for m in self.members]).mean(dim=0)
        return torch.log(p / (1 - p))


def test_ensemble_prediction_and_maps_are_the_members_means() -> None:
    data = dataset()
    rows = np.arange(data.n)
    for network, hyper in (("rnn", RNN_HYPER), ("cnn", CNN_HYPER)):
        ens = fit_ensemble(data, rows, network, hyper, config(3), seed=7)
        image, static, _ = tensors(data, rows[:30], ens.scaler)
        baselines = tensors(data, rows[30:], ens.scaler)[0][:10]
        assert np.allclose(ens.predict(image, static), ens.member_predictions(image, static).mean(axis=0))

        eg = ens.expected_gradients(image, static, baselines, 4, seed=13)
        members = [expected_gradients(m, image, static, baselines, 4, 13, target=torch.sigmoid) for m in ens.members]
        assert np.allclose(eg, np.mean(members, axis=0), atol=1e-6)
        whole = expected_gradients(_MeanOf(ens.members), image, static, baselines, 4, 13, target=torch.sigmoid)
        assert np.allclose(eg, whole, atol=1e-5)  # EG is linear in the explained output
        assert eg.shape == (30, C, K)

        control = ens.randomised(99)
        assert len(control.members) == 3 and control.scaler is ens.scaler
        assert not np.allclose(control.predict(image, static), ens.predict(image, static))
        for m, r in zip(ens.members, control.members):  # D58: the prevalence intercept is kept, nothing else
            assert torch.equal(m.head[-1].bias, r.head[-1].bias)
            assert not torch.equal(m.head[-1].weight, r.head[-1].weight)


def test_member_metrics_score_each_member_alone() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(200) < 0.3).astype(float)
    member_p = np.clip(np.stack([0.3 + 0.2 * y + rng.normal(0, s, 200) for s in (0.1, 0.2, 0.3)]), 0.01, 0.99)
    found = member_metrics(y, member_p)
    assert found["n"] == 3 and len(found["auc"]) == 3
    assert found["metrics_mean"]["auc"] == pytest.approx(np.mean(found["auc"]))
    assert found["auc"][0] > found["auc"][2]  # less noise, better ranking
    per_fold = [{"cnn": {"members": found}}, {"cnn": {"members": found}}]
    assert members_mean(per_fold, ["cnn", "rnn"]) == {"cnn": found["metrics_mean"]}  # rnn not fitted: left out


def test_ensemble_dataclass_holds_no_rows() -> None:
    """What the run keeps of an ensemble is its members, scaler and epochs: no per-person array."""
    data = dataset()
    ens = fit_ensemble(data, np.arange(data.n), "rnn", RNN_HYPER, config(2), seed=1)
    assert isinstance(ens, Ensemble)
    assert all(isinstance(e, int) for e in ens.epochs)


def test_a_seed_refit_can_keep_the_held_out_households(monkeypatch) -> None:
    """D31 under D56: the stability seeds differ in initial weights only, not in who stops them."""
    data = dataset()
    rows = np.arange(data.n)
    seen = []

    def fake(train, val, network, architecture, hyper, training, seed, device, fill=None):
        seen.append((train[0], val[0], seed))
        return _Constant(), 1, 0.0

    monkeypatch.setattr(cnn_module, "fit_classifier", fake)
    cfg = config(1)
    _fit_network(data, rows, "rnn", RNN_HYPER, cfg, 10)                # seed 0: split and weights from 10
    _fit_network(data, rows, "rnn", RNN_HYPER, cfg, 20, split_seed=10)  # seed 1: seed 0's split, its own weights
    _fit_network(data, rows, "rnn", RNN_HYPER, cfg, 20)                 # the old seed 1: a new split as well
    (t0, v0, s0), (t1, v1, s1), (t2, v2, _) = seen
    assert torch.equal(t0, t1) and torch.equal(v0, v1) and s0 != s1
    assert not (v0.shape == v2.shape and torch.equal(v0, v2))


def test_shuffled_label_splits_stratify_on_the_shuffled_labels() -> None:
    """D58: the label-randomisation control's members stop on folds balanced for the labels they learn."""
    data = dataset(n=200, cases=0.0)
    data.y[:] = 0
    data.y[:40] = 1
    rows = np.arange(data.n)
    shuffled = np.zeros(data.n)
    shuffled[[100, 101, 120, 121, 140, 141, 160, 161, 180, 181, 190, 191]] = 1  # six households
    lacking_old = lacking_new = 0
    for seed in range(20):
        old = ensemble_splits(data, rows, 5, seed)               # stratified on data.y, as before D58
        new = ensemble_splits(data, rows, 5, seed, y=shuffled)
        lacking_old += any(shuffled[stop].sum() == 0 for _, stop in old)
        lacking_new += any(shuffled[stop].sum() == 0 for _, stop in new)
    assert lacking_new == 0 and lacking_old > 10  # on data.y a stop part often had no shuffled case


def test_randomised_classifier_keeps_only_the_output_bias() -> None:
    data = dataset()
    ens = fit_ensemble(data, np.arange(data.n), "rnn", RNN_HYPER, config(2), seed=3)
    model = ens.members[0]
    clone = randomised_classifier(model, 7)
    same = {k for k, v in model.state_dict().items() if torch.equal(v, clone.state_dict()[k])}
    assert same == {"head.%d.bias" % (len(model.head) - 1)}


def test_eg_reference_from_observed_cells_only() -> None:
    """D58: a reference value comes from a baseline who observed that cell, never an imputed one."""
    torch.manual_seed(0)
    n_base = 40
    values = torch.randn(n_base, C, K)
    seen = torch.rand(n_base, C, K) < 0.3
    seen[:, 0, 0] = False                  # a cell no baseline observed
    baselines = torch.stack([torch.where(seen, values, torch.full_like(values, 99.0)),  # 99: the imputed value
                             seen.float(), torch.zeros(n_base, C, K)], dim=1)
    image = torch.stack([torch.randn(6, C, K), torch.ones(6, C, K), torch.zeros(6, C, K)], dim=1)
    recorded = []

    class Probe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.unused = nn.Parameter(torch.zeros(1))  # EG reads the device from a parameter

        def forward(self, x, static):
            recorded.append(x[:, 0].detach().clone())
            return x[:, 0].sum(dim=(1, 2))

    # alpha * (x - x') + x' = point; with the Probe the gradient is 1, so EG = mean of (x - x')
    eg_any = expected_gradients(Probe(), image, torch.zeros(6, 2), baselines, 64, 1, target=lambda o: o)
    eg_obs = expected_gradients(Probe(), image, torch.zeros(6, 2), baselines, 64, 1, target=lambda o: o,
                                observed_reference=True)
    reference_obs = image[:, 0].numpy() - eg_obs           # the mean reference per person and cell
    reference_any = image[:, 0].numpy() - eg_any
    assert (reference_any[:, 1:, :] > 20).any()            # the old draw reaches imputed values
    observed_cells = seen.any(dim=0).numpy()
    observed_cells[0, 0] = False
    assert (np.abs(reference_obs[:, observed_cells]) < 5).all()  # only real, observed values
    assert np.allclose(reference_obs[:, 0, 0], reference_any[:, 0, 0])  # nobody observed it: the old draw
