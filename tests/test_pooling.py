"""D57: how the CNNs pool their per-bin features: mean, masked mean, attention, and an age term."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from utils.data_analysis_04_hrs_chronic_cnn import BinPool, bins_seen, build_network, grad_cam

H, K = 6, 8


def _z(seed: int = 0, batch: int = 4) -> torch.Tensor:
    return torch.randn(batch, H, K, generator=torch.Generator().manual_seed(seed))


def _seen() -> torch.Tensor:
    seen = torch.zeros(4, K, dtype=torch.bool)
    seen[0, :3] = True       # early bins only
    seen[1, 5:] = True       # late bins only
    seen[2, [1, 4, 7]] = True
    return seen              # person 3 observed nothing


def test_mean_without_age_is_the_old_pooling_and_has_no_parameters() -> None:
    pool = BinPool(H, K)
    z = _z()
    assert list(pool.parameters()) == []
    assert torch.allclose(pool(z, None), torch.relu(z).mean(dim=2))
    assert torch.allclose(pool(z, _seen()), torch.relu(z).mean(dim=2))  # empty bins count, as before


@pytest.mark.parametrize("pooling", ["masked_mean", "attention"])
def test_masked_poolings_ignore_bins_the_person_never_observed(pooling) -> None:
    torch.manual_seed(0)
    pool = BinPool(H, K, pooling)
    z, seen = _z(), _seen()
    changed = z.clone()
    for i in range(3):
        changed[i, :, ~seen[i]] += 5.0  # only the empty bins move
    assert torch.allclose(pool(z, seen)[:3], pool(changed, seen)[:3], atol=1e-6)
    everything = pool(z, torch.zeros(4, K, dtype=torch.bool))  # nobody observed anything: every bin
    assert torch.isfinite(everything).all()
    assert torch.allclose(pool(z, seen)[3], everything[3], atol=1e-6)
    if pooling == "masked_mean":
        assert torch.allclose(pool(z, seen)[0], torch.relu(z[0, :, :3]).mean(dim=1))


def test_only_the_age_term_tells_bins_apart() -> None:
    torch.manual_seed(0)
    z, order = _z(), torch.randperm(K)
    every = torch.ones(4, K, dtype=torch.bool)
    for pooling in ("mean", "masked_mean", "attention"):
        blind = BinPool(H, K, pooling)
        assert torch.allclose(blind(z, every), blind(z[:, :, order], every), atol=1e-6)  # a set of bins
        aged = BinPool(H, K, pooling, age=True)
        with torch.no_grad():
            aged.age.weight.normal_()
        assert not torch.allclose(aged(z, every), aged(z[:, :, order], every), atol=1e-4)  # bins know their age


def test_age_uses_the_bins_given_times() -> None:
    pool = BinPool(H, 4, age=True, times=[0, 5, 10, 16])  # BCS70 sweeps
    assert torch.allclose(pool.times, torch.tensor([0, 5, 10, 16]) / 16)
    assert torch.allclose(BinPool(H, 4, age=True).times, torch.tensor([0, 1, 2, 3]) / 3)
    with pytest.raises(ValueError, match="bin times"):
        BinPool(H, 4, age=True, times=[0, 5, 10])
    with pytest.raises(ValueError, match="pooling"):
        BinPool(H, 4, "max")


def _image(n: int = 5, C: int = 3) -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    image = torch.randn(n, 3, C, K, generator=g)
    image[:, 1] = (torch.rand(n, C, K, generator=g) < 0.6).float()
    image[0, 1, :, 4:] = 0  # person 0: nothing after bin 3
    return image


@pytest.mark.parametrize("architecture", [
    {"kernels": [[2, 3]], "dilations": [1, 2, 4], "hidden": 4, "causal": False},
    {"type": "kernel_cnn", "hidden": 4, "stages": [[{"kernel": [1, 3], "dilation": 1}], [{"kernel": [1, 3], "dilation": 2}],
                                                   [{"kernel": [1, 3], "dilation": 4}]]},
])
def test_both_conv_networks_pool_over_the_observed_bins_and_keep_grad_cam(architecture) -> None:
    hyper = {"width": 4, "dropout": 0.0}
    torch.manual_seed(0)
    old = build_network("cnn", architecture, 3, K, hyper)
    torch.manual_seed(0)
    same = build_network("cnn", {**architecture, "pooling": "mean"}, 3, K, hyper)
    image, static = _image(), torch.zeros(5, 2)
    assert set(old.state_dict()) == set(same.state_dict())  # the default adds nothing
    assert torch.allclose(old(image, static), same(image, static))

    torch.manual_seed(0)
    net = build_network("cnn", {**architecture, "pooling": "attention", "age": True}, 3, K, hyper).eval()
    out = net(image, static)
    assert out.shape == (5,) and torch.isfinite(out).all()
    cam = grad_cam(net, image, static)
    assert cam.shape == (5, 3, K) and np.isfinite(cam).all()
    assert bins_seen(image)[0, 4:].sum() == 0


def test_pooling_profile_names_its_arms() -> None:
    import importlib.util

    from utils import shared_paths as P

    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("pooling")
    arms = config["networks"]
    assert config["run_benchmarks"] is False
    assert arms["cnn"]["architecture"].get("pooling", "mean") == "mean" and not arms["cnn"]["architecture"].get("age")
    assert arms["cnn_attention_age"]["architecture"]["pooling"] == "attention"
    assert arms["cnn_attention_age"]["architecture"]["age"] is True
    assert {a["architecture"].get("type") for n, a in arms.items() if n.startswith("cnn_")} == {"cnn"}
    assert arms["cnn_masked"]["grid"] == arms["cnn"]["grid"]
    # every pooling crossed with age: the poolings compare with age held fixed
    crossed = {(a["architecture"].get("pooling", "mean"), bool(a["architecture"].get("age")))
               for n, a in arms.items() if n.startswith("cnn")}
    assert crossed == {(p, age) for p in ("mean", "masked_mean", "attention") for age in (False, True)}
