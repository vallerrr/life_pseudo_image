"""`training.optimizer`: Adam with coupled L2 (every run so far) or AdamW, decoupled and on weights only."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from utils.data_analysis_04_hrs_chronic_cnn import fit_classifier, make_optimiser

HYPER = {"lr": 0.01, "weight_decay": 0.1, "dropout": 0.0, "width": 4}
ARCH = {"kernels": [[2, 3]], "dilations": [1, 2, 4], "hidden": 4, "causal": False}


def _tensors(n: int = 64, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    image = torch.randn(n, 3, 5, 6, generator=g)
    static = torch.randn(n, 2, generator=g)
    y = (torch.rand(n, generator=g) < 0.3).float()
    return image, static, y


def test_adam_is_the_default_and_unchanged() -> None:
    model = nn.Linear(3, 1)
    opt = make_optimiser(model, HYPER, {})
    assert type(opt) is torch.optim.Adam and opt.param_groups[0]["weight_decay"] == 0.1
    train, val = _tensors(seed=1), _tensors(seed=2)
    training = {"batch_size": 32, "max_epochs": 3, "patience": 2}
    a, _, loss_a = fit_classifier(train, val, "cnn", ARCH, HYPER, training, 5, torch.device("cpu"))
    b, _, loss_b = fit_classifier(train, val, "cnn", ARCH, HYPER, {**training, "optimizer": "adam"}, 5,
                                  torch.device("cpu"))
    assert loss_a == loss_b
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


def test_adamw_decays_weights_and_not_biases() -> None:
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 1))
    opt = make_optimiser(model, HYPER, {"optimizer": "adamw"})
    assert type(opt) is torch.optim.AdamW
    decayed, kept = opt.param_groups
    assert decayed["weight_decay"] == 0.1 and kept["weight_decay"] == 0.0
    assert all(p.ndim == 2 for p in decayed["params"]) and all(p.ndim == 1 for p in kept["params"])
    assert len(decayed["params"]) + len(kept["params"]) == len(list(model.parameters()))

    # with zero gradients, AdamW shrinks the weights by lr * wd and leaves the biases alone
    before = [p.detach().clone() for p in model.parameters()]
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    for (name, p), b in zip(model.named_parameters(), before):
        if name.endswith("bias"):
            assert torch.equal(p, b)
        else:
            assert torch.allclose(p, b * (1 - 0.01 * 0.1))


def test_adamw_fits_and_unknown_optimisers_are_refused() -> None:
    train, val = _tensors(seed=1), _tensors(seed=2)
    training = {"batch_size": 32, "max_epochs": 3, "patience": 2, "optimizer": "adamw"}
    model, epochs, loss = fit_classifier(train, val, "cnn", ARCH, HYPER, training, 5, torch.device("cpu"))
    assert epochs >= 1 and loss == loss
    with pytest.raises(ValueError, match="optimizer"):
        make_optimiser(nn.Linear(3, 1), HYPER, {"optimizer": "sgd"})
