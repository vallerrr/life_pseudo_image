"""D58: recursive profile merge, model names checked up front, no Grad-CAM in any figure."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from utils import shared_paths as P
from utils.data_analysis_04_hrs_chronic_cnn import check_model_names, map_figure
from utils.data_analysis_04_hrs_chronic_cnn_patterns import pattern_networks


def _module():
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- the merge ----------------------------------------------------------------------------------
def test_a_nested_setting_a_profile_leaves_out_keeps_its_default() -> None:
    merge = _module()._merge
    base = {"training": {"max_epochs": 200, "ensemble_folds": 5}, "attribution": {"n_samples": 32, "reference": "observed"}}
    out = merge(base, {"training": {"max_epochs": 4}, "attribution": {"n_samples": 4}})
    assert out["training"] == {"max_epochs": 4, "ensemble_folds": 5}
    assert out["attribution"] == {"n_samples": 4, "reference": "observed"}
    assert base["training"]["max_epochs"] == 200  # the default is not touched


def test_named_collections_are_replaced_whole_at_any_depth() -> None:
    merge = _module()._merge
    base = {"networks": {"cnn": {}, "rnn": {}},
            "comparisons": {"parts": ["time_order"], "strata": {"events": {"wealth_fall": {}, "income_fall": {}}}}}
    out = merge(base, {"networks": {"records": {}}, "comparisons": {"strata": {"events": {"bmi_gain": {}}}}})
    assert set(out["networks"]) == {"records"}
    assert set(out["comparisons"]["strata"]["events"]) == {"bmi_gain"}
    assert out["comparisons"]["parts"] == ["time_order"]


def test_bmi_changers_keeps_only_its_own_events() -> None:
    config = _module().load_config("bmi_changers")
    assert set(config["comparisons"]["strata"]["events"]) == {"bmi_gain", "bmi_loss"}


# --- model names --------------------------------------------------------------------------------
def test_names_a_profile_does_not_fit_are_refused_before_any_data() -> None:
    config = _module().load_config("subgroups")
    check_model_names(config, "subgroups")
    config["networks"] = {"cnn": config["networks"]["cnn"], "records": {}}  # records in place of the RNN
    with pytest.raises(ValueError, match=r"subgroups.consensus names \['rnn'\]"):
        check_model_names(config, "subgroups")

    config = _module().load_config("full")
    config["networks"] = {"flat": {}}  # neither the CNN nor the RNN
    with pytest.raises(ValueError, match="comparisons.ensemble.stacks"):
        check_model_names(config, "comparisons")
    named = {**config, "patterns": {**config["patterns"], "comparators": ["lightgbm_summary", "rnn"]}}
    with pytest.raises(ValueError, match=r"patterns.comparators names \['rnn'\]"):
        check_model_names(named, "patterns")
    with pytest.raises(ValueError, match="patterns.gap_models"):
        check_model_names(config, "patterns")


def test_an_extra_pattern_network_the_run_already_fits_is_fitted_once() -> None:
    records = {"architecture": {"type": "records"}, "grid": {"hidden": [32]}}
    config = {"networks": {"cnn": {}, "records": records}, "patterns": {"extra_networks": {"records": dict(records)}}}
    assert list(pattern_networks(config)) == ["cnn", "records"]
    config["patterns"]["extra_networks"]["records"] = {"architecture": {"type": "records"}, "grid": {"hidden": [64]}}
    with pytest.raises(ValueError, match="differs from networks.records"):
        pattern_networks(config)


# --- the map figure -----------------------------------------------------------------------------
def test_the_map_figure_draws_any_networks_and_never_grad_cam() -> None:
    from utils.shared_style import load_style

    rows, bins = 4, 6
    grid = np.zeros((rows, bins)).tolist()
    kinds = {"eg_signed": {"all": grid}, "eg_abs": {"difference": grid}}
    section = {"maps": {"records": kinds, "cnn_attention_age": {**kinds, "gradcam": {"difference": grid}}},
               "dataset": {"image_bins": bins, "status_ages": [74, 76], "title": "t", "cases": 20, "controls": 80}}
    fig = map_figure(section, [f"r{i}" for i in range(rows)], load_style("04_hrs_chronic_cnn"))
    titles = [ax.get_title(loc="left") for ax in fig.axes if ax.get_title(loc="left")]
    assert len(titles) == 4 and all("Grad-CAM" not in t for t in titles)
    assert {t.split(":")[0] for t in titles} == {"records", "cnn_attention_age"}


# --- seeds by arm name (D59) --------------------------------------------------------------------
def test_a_network_seed_follows_its_name_not_its_place() -> None:
    from utils.data_analysis_04_hrs_chronic_cnn import network_seed

    seeds = {name: network_seed(123, name) for name in ("cnn", "rnn", "cnn_attention_age", "records")}
    assert len(set(seeds.values())) == len(seeds)
    assert network_seed(123, "rnn") == seeds["rnn"]  # stable across calls and processes (SHA-256, not hash())
    assert network_seed(123, "rnn", "stability") != seeds["rnn"]
    assert all(0 <= s < 2**31 for s in seeds.values())
    assert network_seed(2**32 - 1, "rnn") < 2**31


def test_reordering_or_dropping_arms_keeps_each_arms_seeds(monkeypatch) -> None:
    from utils import data_analysis_04_hrs_chronic_cnn_comparisons as C

    seen: dict[tuple, dict[str, tuple]] = {}

    class Fake:
        scaler = None

        def member_predictions(self, *_):
            return np.zeros((1, 3))

    def run(order):
        calls = seen.setdefault(tuple(order), {})
        monkeypatch.setattr(C, "tune", lambda d, r, net, c, s: (calls.setdefault(net, [s]) and {}, []))
        monkeypatch.setattr(C, "fit_ensemble", lambda d, r, net, h, c, s: calls[net].append(s) or Fake())
        monkeypatch.setattr(C, "tensors", lambda *a: (None, None, None))
        C._networks(None, np.arange(3), np.arange(3), {"networks": {n: {} for n in order}}, 99)
        return {n: tuple(v) for n, v in calls.items()}

    full = run(["cnn", "rnn", "records"])
    assert run(["records", "rnn", "cnn"]) == full
    assert run(["rnn"]) == {"rnn": full["rnn"]}
