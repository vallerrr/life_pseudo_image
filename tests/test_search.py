"""D60's network search: the GRU options, random cell masking, and a seeded TPE search that repeats exactly."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from utils.data_analysis_04_hrs_chronic_cnn import (RecordsClassifier, RecurrentClassifier, build_network,  # noqa: E402
                                                    fit_classifier, mask_cells, tune)
from utils.shared_hrs_chronic import ChronicDataset  # noqa: E402
from utils.shared_hrs_ingest import _delta  # noqa: E402


def _dataset(n=240, C=4, K=6, seed=0) -> ChronicDataset:
    rng = np.random.default_rng(seed)
    M = rng.uniform(size=(n, C, K)) < 0.6
    X = np.where(M, rng.normal(size=(n, C, K)), np.nan).astype(np.float32)
    signal = np.nan_to_num(X[:, 0]).sum(axis=1)
    y = (signal + rng.normal(size=n) > 0).astype(np.int64)
    return ChronicDataset(X=X, M=M, Delta=_delta(M).astype(np.float32), static=rng.normal(size=(n, 2)),
                          static_names=("a", "b"), channel_names=tuple(f"c{i}" for i in range(C)),
                          channel_domains=("d",) * C, y=y, household=np.arange(n) // 2, condition="toy", status_bin=K + 1,
                          report={})


def _image(B=5, C=4, K=6, seed=0):
    rng = np.random.default_rng(seed)
    mask = (rng.uniform(size=(B, C, K)) < 0.5).astype(np.float32)
    values = np.where(mask > 0, rng.normal(size=(B, C, K)), 0).astype(np.float32)
    delta = _delta(mask > 0).astype(np.float32) / K
    return torch.from_numpy(np.stack([values, mask, delta], axis=1))


@pytest.mark.parametrize("cls,extra", [(RecurrentClassifier, ()), (RecordsClassifier, (True, np.arange(6)))])
def test_the_new_gru_options_leave_the_old_layers_draws_alone(cls, extra):
    def build(**options):
        torch.manual_seed(3)
        args = (4, 2, 8, 1, 0.1, *extra) if cls is RecordsClassifier else (4, 2, 8, 1, 0.1, True)
        return cls(*args, **options)

    old, attention = build(), build(pooling="attention")
    for name, value in old.state_dict().items():
        assert torch.equal(value, attention.state_dict()[name]), name
    image, static = _image(), torch.randn(5, 2)
    for options in ({"pooling": "attention"}, {"statics": "steps"}, {"pooling": "attention", "statics": "steps"}):
        out = build(**options)(image, static)
        assert out.shape == (5,) and torch.isfinite(out).all()
    with pytest.raises(ValueError):
        build(pooling="mean")


def test_a_searched_architecture_value_wins_over_the_profile():
    model = build_network("rnn", {"layers": 1, "bidirectional": True}, 4, 6,
                          {"hidden": 8, "dropout": 0.1, "layers": 2, "pooling": "attention", "statics": "steps"}, 2)
    assert model.gru.num_layers == 2 and model.score is not None and model.gru.input_size == 3 * 4 + 2


def test_cell_masking_drops_only_observed_cells_and_recounts_delta():
    image = _image(B=50)
    fill = torch.full((4, 6), 0.25)
    generator = torch.Generator().manual_seed(0)
    masked = mask_cells(image, 0.5, generator, fill)
    before, after = image[:, 1] > 0.5, masked[:, 1] > 0.5
    assert not (after & ~before).any()  # nothing unobserved becomes observed
    dropped = before & ~after
    assert 0.3 < dropped.sum() / before.sum() < 0.7
    assert torch.equal(masked[:, 0][dropped], torch.full((int(dropped.sum()),), 0.25))
    assert torch.equal(masked[:, 0][after], image[:, 0][after])
    expected = torch.from_numpy(_delta(after.numpy()).astype(np.float32)) / 6
    assert torch.allclose(masked[:, 2], expected)
    everything = mask_cells(image, 1.0, torch.Generator().manual_seed(0), fill)
    assert not (everything[:, 1] > 0.5).any()


def test_fit_classifier_takes_batch_schedule_and_masking_from_the_search():
    data = _dataset()
    image = torch.from_numpy(np.stack([np.nan_to_num(data.X), data.M.astype(np.float32), data.Delta / 6], axis=1))
    static, y = torch.from_numpy(data.static.astype(np.float32)), torch.from_numpy(data.y.astype(np.float32))
    train, val = (image[:180], static[:180], y[:180]), (image[180:], static[180:], y[180:])
    hyper = {"hidden": 8, "dropout": 0.1, "lr": 0.003, "weight_decay": 1e-4, "batch_size": 64, "schedule": "cosine",
             "cell_mask": 0.2}
    training = {"batch_size": 256, "max_epochs": 4, "patience": 2, "optimizer": "adamw"}
    first = fit_classifier(train, val, "rnn", {"layers": 1, "bidirectional": True}, hyper, training, 5, torch.device("cpu"))
    again = fit_classifier(train, val, "rnn", {"layers": 1, "bidirectional": True}, hyper, training, 5, torch.device("cpu"))
    assert first[2] == again[2]  # the same seed, the same masks and batches
    with pytest.raises(ValueError):
        fit_classifier(train, val, "rnn", {"layers": 1, "bidirectional": True}, {**hyper, "schedule": "step"}, training,
                       5, torch.device("cpu"))


def test_the_tpe_search_repeats_exactly_and_returns_its_best_trial():
    data = _dataset()
    config = {
        "device": "cpu", "threads": 1, "inner_folds": 2, "image_scaling": {"method": "cell_z"},
        "training": {"batch_size": 64, "max_epochs": 3, "patience": 2, "ensemble_folds": 2, "early_stop_fraction": 0.2,
                     "optimizer": "adamw"},
        "search": {"trials": 4, "startup_trials": 2},
        "networks": {"rnn": {"architecture": {"layers": 1, "bidirectional": True}, "space": {
            "hidden": [8, 16], "layers": [1, 2], "dropout": {"low": 0.0, "high": 0.4},
            "weight_decay": {"low": 1.0e-6, "high": 1.0e-2, "log": True}, "lr": {"low": 1.0e-4, "high": 3.0e-3, "log": True},
            "batch_size": [32, 64], "schedule": ["constant", "cosine"], "pooling": ["final", "attention"],
            "statics": ["head", "steps"], "cell_mask": [0.0, 0.2]}}},
    }
    rows = np.arange(data.n)
    best, log = tune(data, rows, "rnn", copy.deepcopy(config), seed=11)
    again, log_again = tune(data, rows, "rnn", copy.deepcopy(config), seed=11)
    assert log == log_again and best == again
    assert len(log) == 4 and set(best) == set(config["networks"]["rnn"]["space"])
    winner = min(log, key=lambda t: t["inner_log_loss"])
    assert {k: winner[k] for k in best} == best
    assert 1.0e-6 <= best["weight_decay"] <= 1.0e-2 and best["cell_mask"] in (0.0, 0.2)
    lines = []
    assert tune(data, rows, "rnn", copy.deepcopy(config), seed=11,
                progress=lambda stage, seconds: lines.append((stage, seconds)))[1] == log  # logging changes nothing
    assert [stage.split()[:3] for stage, _ in lines] == [["rnn", "trial", f"{i}/4"] for i in range(1, 5)]
    assert all(len(stage.split()[4].split(",")) == 2 and seconds >= 0 for stage, seconds in lines)  # 2 inner fits
    own = copy.deepcopy(config)
    own["networks"]["rnn"]["search"] = {"trials": 3}  # a network's own budget wins; startup_trials stays the run's
    assert len(tune(data, rows, "rnn", own, seed=11)[1]) == 3
