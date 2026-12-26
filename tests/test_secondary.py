"""D61's secondary analyses: the full-sample design, the frozen recipe, the parts' pieces and the runner on the fixture."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from utils.data_analysis_02_pseudo_image_cnn_model import expected_gradients  # noqa: E402
from utils.data_analysis_04_hrs_chronic_cnn_comparisons import kept_rows, latest_only, time_shuffled  # noqa: E402
from utils.data_analysis_06_secondary import (PARTS, control_check, fit_power_law, join_arrays,  # noqa: E402
                                              linear_attribution, merge, over_repeats, part_tasks, power_law,
                                              rank_agreement, secondary_config, sex_flip, split_arrays,
                                              static_band_figure)
from utils.shared_design import Design, development_cells, secondary_cells  # noqa: E402
from utils.shared_hrs_chronic import ChronicDataset  # noqa: E402

PYTHON = sys.executable
SCRIPT = ROOT / "src" / "data_analysis" / "06_rerun.py"
FIXTURE = ROOT / "tests" / "fixtures" / "randhrs_fixture.dta"


def _dataset(n: int = 60, C: int = 3, K: int = 5, seed: int = 0) -> ChronicDataset:
    rng = np.random.default_rng(seed)
    M = rng.random((n, C, K)) < 0.6
    X = np.where(M, rng.normal(size=(n, C, K)), np.nan)
    from utils.shared_hrs_ingest import _delta
    return ChronicDataset(X=X, M=M, Delta=_delta(M), static=rng.integers(0, 2, (n, 2)).astype(float),
                          static_names=("female", "other"), channel_names=tuple(f"r{c}" for c in range(C)),
                          channel_domains=tuple("d" for _ in range(C)), y=rng.integers(0, 2, n),
                          household=np.repeat(np.arange(n // 2), 2), condition="death", status_bin=K + 1, report={})


# --- design --------------------------------------------------------------------------------------
def test_secondary_cells_cover_everyone_once_per_repeat_with_households_whole():
    d = _dataset(200)
    design = Design(repeats=2, outer_folds=5)
    cells = list(secondary_cells(d.y, d.household, "death|bin6", design))
    assert len(cells) == 10 and {c.stage for c in cells} == {"secondary"}
    for r in range(2):
        tested = np.sort(np.concatenate([c.test for c in cells if c.repeat == r]))
        assert np.array_equal(tested, np.arange(d.n))  # development and lockbox together
    for c in cells:
        assert not set(d.household[c.train]) & set(d.household[c.test])
    dev = list(development_cells(d.y, d.household, "death|bin6", design))
    assert {c.seed for c in cells}.isdisjoint({c.seed for c in dev})  # seeds of their own


def test_the_secondary_config_keeps_the_frozen_recipe_and_only_the_primary_network():
    frozen = {"networks": {"rnn": {"space": {"hidden": [16]}}, "cnn": {}, "records": {}}, "training": {"epochs": 1},
              "patterns": {"comparators": ["lightgbm_summary"]}}
    current = {"networks": {"rnn": {"space": {"hidden": [999]}}}, "training": {"epochs": 99},
               "patterns": {"comparators": ["lightgbm_cells", "elastic_net_cells"]},
               "secondary": {"network": "rnn", "comparators": ["lightgbm_cells"],
                             "parts": {"stability": {"config": {"stability": {"networks": ["rnn"]}}},
                                       "shared_rows": {"tasks": []}}}}
    config = secondary_config(frozen, current, "stability")
    assert config["networks"] == {"rnn": {"space": {"hidden": [16]}}}  # frozen, not the current file's
    assert config["training"] == {"epochs": 1}
    assert config["patterns"]["comparators"] == ["lightgbm_cells", "elastic_net_cells"]  # a part setting: current
    assert config["stability"]["networks"] == ["rnn"] and config["secondary_part"] == "stability"
    assert part_tasks(config, "stability", ["a", "b"]) == ["a", "b"]
    assert part_tasks(config, "shared_rows", ["a", "b"]) == []
    with pytest.raises(ValueError, match="part must be one of"):
        secondary_config(frozen, current, "format")


def test_the_rerun_profile_refuses_a_secondary_run_without_the_frozen_config(tmp_path):
    done = subprocess.run([PYTHON, str(SCRIPT), "prepare", "--profile", "rerun", "--rand-file", FIXTURE, "--tasks", "death",
                           "--stage", "secondary", "--part", "time_order", "--run-dir", tmp_path / "x",
                           "--report-dir", tmp_path], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode != 0 and "frozen-config" in done.stderr + done.stdout


def test_both_cohorts_carry_the_secondary_block():
    import importlib.util

    for name in ("04_hrs_chronic_cnn.py", "05_bcs70_cnn.py"):
        spec = importlib.util.spec_from_file_location(name[:-3], ROOT / "src" / "data_analysis" / name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sec = module.load_config("rerun")["secondary"]
        assert sec["network"] == "rnn" and sec["comparators"] == ["lightgbm_cells", "elastic_net_cells"]
        assert sec["parts"]["time_order"]["arms"] == ["history", "person", "latest"]
        lc = sec["parts"]["learning_curve"]["config"]["learning_curve"]
        assert lc["shares"] == [0.1, 0.2, 0.35, 0.5, 0.7, 1.0]  # from 0.1: below it the rarer class is too thin
        assert module.load_config("rerun")["patterns"]["comparators"] == ["lightgbm_cells", "elastic_net_cells"]
        assert list(sec["parts"])[0] == "statics"  # statics first: its timings size the other parts' repeats
        assert sec["parts"]["disagreement"]["config"]["subgroups"]["references"] == ["lightgbm_cells",
                                                                                     "elastic_net_cells"]
    # BCS70: the three paired outcomes on the six rows HRS also has; the life course on degree_34 only
    assert sec["parts"]["shared_rows"]["tasks"] == ["diabetes_46", "malaise_new_51", "disabled_51"]
    assert sec["parts"]["shared_rows"]["rows"] == ["bmi", "smoker", "malaise", "paid_work", "partner", "owner_occupier"]
    assert sec["parts"]["life_course"]["tasks"] == ["degree_34"]
    assert part_tasks(module.load_config("rerun"), "life_course", ["degree_34", "diabetes_46"]) == ["degree_34"]


def test_statics_runs_first():
    sys.path.insert(0, str(ROOT))
    from launch.experiment import PARTS as LAUNCH_PARTS

    assert PARTS[0] == "statics" and LAUNCH_PARTS == PARTS  # the launcher offers the parts in the same order


def test_merge_replaces_whole_record_sets_and_empty_dicts():
    base = {"patterns": {"extra_networks": {"records": {"layers": 1}}, "rows": {"a": 1, "b": 2}},
            "subgroups": {"groups": {"x": [1]}}}
    out = merge(base, {"patterns": {"extra_networks": {}, "rows": {"b": 3}}, "subgroups": {"groups": {"y": [2]}}})
    assert out["patterns"]["extra_networks"] == {}  # an empty dict clears the records
    assert out["patterns"]["rows"] == {"a": 1, "b": 3}  # any other dict still merges
    assert out["subgroups"]["groups"] == {"y": [2]}  # a REPLACED_KEYS dict replaces the base's set
    assert merge({"k": {"a": 1}}, {"k": {}}) == {"k": {}}


def test_the_life_course_part_runs_without_the_extra_networks():
    import importlib.util

    spec = importlib.util.spec_from_file_location("hrs04", ROOT / "src" / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    current = module.load_config("rerun")
    assert current["patterns"]["extra_networks"]  # the main run fits the records GRU ...
    assert secondary_config(current, current, "life_course")["patterns"]["extra_networks"] == {}  # ... D61 does not


def test_a_part_with_its_own_tasks_ignores_other_tasks_on_the_command_line(tmp_path):
    run_dir = tmp_path / "sr"
    subprocess.run([PYTHON, str(SCRIPT), "prepare", "--profile", "smoke", "--rand-file", FIXTURE, "--tasks", "diabe",
                    "death", "--stage", "secondary", "--part", "shared_rows", "--run-dir", run_dir,
                    "--report-dir", tmp_path], cwd=ROOT, capture_output=True, text=True, check=True)
    plan = json.loads((run_dir / "plan.json").read_text())
    assert plan["tasks"] == ["diabe"]  # death is not a shared-rows task: --tasks never re-adds it
    assert {c["task"] for c in plan["cells"]} == {"diabe"}


# --- arms -----------------------------------------------------------------------------------------
def test_latest_keeps_each_rows_last_observation_only():
    d = _dataset()
    out = latest_only(d)
    assert (out.M.sum(axis=2) == d.M.any(axis=2)).all()
    i, c = np.nonzero(d.M.any(axis=2))
    last = d.M.shape[2] - 1 - np.argmax(d.M[:, :, ::-1], axis=2)
    assert np.allclose(out.X[i, c, last[i, c]], d.X[i, c, last[i, c]])
    assert np.isnan(out.X[~out.M]).all()
    assert time_shuffled(d, "latest", np.random.default_rng(0)).M.sum() == out.M.sum()


def test_kept_rows_selects_the_named_rows_in_order():
    d = _dataset()
    out = kept_rows(d, ["r2", "r0"])
    assert out.channel_names == ("r2", "r0") and np.array_equal(out.M[:, 0], d.M[:, 2], equal_nan=True)
    with pytest.raises(ValueError, match="not in the image"):
        kept_rows(d, ["bmi"])


# --- statistics -----------------------------------------------------------------------------------
def test_over_repeats_averages_numbers_and_counts_significant_repeats():
    out = over_repeats([{"gap": 0.1, "p": 0.01, "n": 20, "lst": [1.0, 3.0]},
                        {"gap": 0.3, "p": 0.20, "n": "<11", "lst": [3.0, 5.0]}])
    assert out["gap"] == pytest.approx(0.2) and out["lst"] == [2.0, 4.0]
    assert out["p"] == {"mean": pytest.approx(0.105), "share_below_0.05": 0.5}
    assert out["n"] == "<11"  # suppressed in one repeat stays suppressed


def test_over_repeats_never_undoes_a_repeats_suppression():
    assert over_repeats([0.5, None]) is None
    assert over_repeats([0.5, float("nan")]) is None
    assert over_repeats([15, "<11"]) == "<11" and over_repeats(["<11", 15]) == "<11"
    out = over_repeats([{"mean": 0.4, "map": [[1.0, 2.0]], "p": 0.01},
                        {"mean": None, "map": None, "p": None}])
    assert out == {"mean": None, "map": None, "p": None}
    assert over_repeats([{"map": [[1.0, None]]}, {"map": [[3.0, 4.0]]}])["map"] == [[2.0, None]]


def test_the_power_law_recovers_its_parameters_and_needs_four_shares():
    n = np.array([500, 1000, 2000, 3500, 5000, 7000, 10000], dtype=float)
    fit = fit_power_law(n, power_law(n, 0.78, 2.0, 0.5), ceiling=1.0)
    assert fit["a"] == pytest.approx(0.78, abs=1e-3) and fit["c"] == pytest.approx(0.5, abs=1e-2)
    assert np.isnan(fit_power_law(n[:3], power_law(n[:3], 0.78, 2.0, 0.5))["a"])
    rising = fit_power_law(n, 0.99 - 0.3 * n ** -0.05, ceiling=1.0)  # an asymptote past 1 is cut at 1
    assert rising["a"] <= 1.0


def test_a_learning_curve_share_too_thin_to_tune_is_skipped_with_nan_metrics():
    from utils.data_analysis_04_hrs_chronic_cnn_learning_curve import learning_curve_fold, rarer_class_households

    d = _dataset(200, seed=5)
    y = np.zeros(d.n, int)
    y[np.isin(d.household, np.arange(8))] = 1  # 8 case households of 100
    d = dataclasses.replace(d, y=y)
    assert rarer_class_households(d.y, d.household) == 8
    rows = np.arange(d.n)
    config = {"learning_curve": {"shares": [0.02, 1.0], "repeats": 1, "benchmarks": ["lightgbm_cells"]},
              "networks": {}, "inner_folds": 3}
    from unittest import mock

    with mock.patch("utils.data_analysis_04_hrs_chronic_cnn_learning_curve.fit_benchmarks",
                    return_value=({"lightgbm_cells": np.full(d.n, 0.5)}, None, None)):
        records = learning_curve_fold(d, 0, rows, rows, config, 0)
    thin, whole = records
    assert thin["share"] == 0.02 and "skipped" in thin and np.isnan(thin["metrics"]["lightgbm_cells"]["auc"])
    assert "skipped" not in whole and whole["metrics"]["lightgbm_cells"]["auc"] == pytest.approx(0.5)


def test_the_power_law_fits_the_finite_shares_only():
    n = np.array([500, 1000, 2000, 3500, 5000, 7000, 10000], dtype=float)
    value = power_law(n, 0.78, 2.0, 0.5)
    value[0] = np.nan  # a skipped share
    fit = fit_power_law(n, value, ceiling=1.0)
    assert fit["a"] == pytest.approx(0.78, abs=1e-3)


def test_arrays_round_trip_through_the_run_directory():
    result = {"p": {"rnn": np.arange(3.0)}, "eg": [np.ones((2, 2))], "k": np.int64(4), "s": "x"}
    arrays: dict = {}
    tree = split_arrays(result, arrays)
    json.dumps(tree)
    back = join_arrays(tree, arrays)
    assert np.array_equal(back["p"]["rnn"], np.arange(3.0)) and back["eg"][0].shape == (2, 2) and back["k"] == 4


# --- statics -------------------------------------------------------------------------------------
class _Toy(nn.Module):
    def __init__(self, use_image: bool, use_static: bool):
        super().__init__()
        self.use_image, self.use_static = use_image, use_static
        self.unused = nn.Parameter(torch.zeros(1))  # EG reads the device from the parameters

    def forward(self, image, static):
        z = torch.zeros(image.shape[0])
        if self.use_image:
            z = z + image[:, 0].sum(dim=(1, 2)) * 0.3
        if self.use_static:
            z = z + static @ torch.tensor([0.8, -0.5])
        return z


def test_eg_over_statics_credits_only_what_the_model_reads():
    rng = np.random.default_rng(1)
    image = torch.tensor(np.stack([rng.normal(size=(6, 3, 4)), np.ones((6, 3, 4)), np.zeros((6, 3, 4))], axis=1),
                         dtype=torch.float32)
    static = torch.tensor(rng.normal(size=(6, 2)), dtype=torch.float32)
    base_img, base_st = image.flip(0), static.flip(0)
    cells, statics = expected_gradients(_Toy(False, True), image, static, base_img, 16, 0, target=torch.sigmoid,
                                        static_baselines=base_st)
    assert np.allclose(cells, 0) and np.abs(statics).sum() > 0
    cells, statics = expected_gradients(_Toy(True, False), image, static, base_img, 16, 0, target=torch.sigmoid,
                                        static_baselines=base_st)
    assert np.allclose(statics, 0) and np.abs(cells).sum() > 0
    old = expected_gradients(_Toy(True, True), image, static, base_img, 16, 0, target=torch.sigmoid)
    assert isinstance(old, np.ndarray) and old.shape == (6, 3, 4)  # without static baselines: every earlier map


def test_the_elastic_net_attribution_is_exact_on_the_log_odds():
    from sklearn.linear_model import LogisticRegression

    from utils.data_analysis_04_hrs_chronic_cnn_benchmarks import _linear, cell_features

    d = _dataset(200, seed=3)
    rows = np.arange(d.n)
    X = cell_features(d, rows)
    seen = (~np.isnan(X)).sum(axis=0) >= 20
    model = _linear(LogisticRegression(max_iter=2000)).fit(X[:, seen], d.y)
    attribution = linear_attribution({"model": model, "features": cell_features, "seen": seen}, d, rows)
    logit = model.decision_function(X[:, seen])
    assert np.allclose(attribution.sum(axis=1) + model[-1].intercept_[0], logit)
    assert np.allclose(attribution[:, ~seen], 0)


def test_the_sex_flip_leaves_out_people_whose_sex_is_missing():
    d = _dataset(40, seed=2)
    static = d.static.copy()
    static[:10, 0] = np.nan  # ten people without a recorded sex
    d = dataclasses.replace(d, static=static)
    test = np.arange(d.n)

    def predict(ds, rows):  # +1 on the log odds for women, whatever else
        z = np.where(np.isnan(ds.static[rows, 0]), 0.0, ds.static[rows, 0])
        return 1 / (1 + np.exp(-(z - 0.5)))

    flip, known = sex_flip(predict, d, test, 0)
    assert known == 30
    assert flip["mean"] == pytest.approx(1.0) and flip["q10"] == pytest.approx(1.0)  # the missing ten would add 0s
    assert flip["sd"] == pytest.approx(0, abs=1e-9)
    assert flip["mean_women"] == pytest.approx(1.0) and flip["mean_men"] == pytest.approx(1.0)


def test_rank_agreement_compares_observed_cells_rows_statics_and_both():
    rng = np.random.default_rng(0)
    cells = rng.random((4, 6))
    cells[0, :2] = np.nan  # unobserved: never compared
    a = {"cells_abs": cells, "cells_signed": cells - 0.5, "rows_abs": np.arange(4.0), "rows_signed": np.arange(4.0) - 2,
         "statics_abs": np.array([3.0, 1.0, 2.0]), "statics_signed": np.array([1.0, -1.0, 0.5])}
    same = rank_agreement(a, a)
    assert all(v == pytest.approx(1.0) for k, v in same.items()), same
    b = {**a, "cells_abs": 10 * cells + 3, "statics_abs": -a["statics_abs"]}  # ranks of cells kept, statics reversed
    found = rank_agreement(a, b)
    assert found["cells_abs"] == pytest.approx(1.0) and found["cells_top_jaccard"] == pytest.approx(1.0)
    assert found["statics_abs"] == pytest.approx(-1.0)
    assert set(found) == {"cells_abs", "cells_top_jaccard", "cells_row_profile", "cells_column_profile", "cells_signed",
                          "rows_abs", "rows_signed", "statics_abs", "statics_signed", "combined_abs", "combined_signed"}


def test_control_check_reports_mass_and_similarity_for_cells_statics_and_both():
    rng = np.random.default_rng(1)
    observed = rng.random((20, 3, 4)) < 0.7
    cells, statics = rng.normal(size=(20, 3, 4)) * observed, rng.normal(size=(20, 3))
    out = control_check((cells, statics), (0.1 * cells, 0.1 * statics), observed)
    for kind in ("cells", "statics", "combined"):
        assert out[kind]["mass_ratio"] == pytest.approx(0.1)
        assert out[kind]["similarity"] == pytest.approx(1.0)


def test_bcs70_subgroups_use_sweep_ages_and_the_birth_statics():
    from utils.data_analysis_04_hrs_chronic_cnn_subgroups import cohort_z, person_features, subgroup_masks

    d = _dataset(60, K=5, seed=4)
    n = d.n
    rng = np.random.default_rng(4)
    static = np.column_stack([d.static[:, 0], rng.uniform(16, 40, n), rng.uniform(13, 19, n), rng.integers(0, 2, n),
                              rng.uniform(1500, 4500, n), rng.uniform(30, 43, n)])
    bcs = dataclasses.replace(d, static=static, bin_ages=(0, 5, 10, 16, 26),
                              static_names=("female", "mother_age", "mother_left_school", "maternal_smoking",
                                            "birthweight", "gestation"))
    groups = subgroup_masks(bcs, person_features(bcs, cohort_z(bcs), {"leave_behind_rows": []}), np.zeros(n))
    assert not any(g.startswith("entry/by_56") for g in groups)
    assert {"entry/birth", "entry/childhood", "entry/adult"} <= set(groups)
    assert {"mother_age/under_20", "mother_left_school/by_15", "maternal_smoking/smoked", "birthweight/under_2500g",
            "gestation/preterm"} <= set(groups)
    assert np.array_equal(groups["birthweight/under_2500g"], static[:, 4] < 2500)
    hrs = subgroup_masks(d, person_features(d, cohort_z(d), {"leave_behind_rows": []}), np.zeros(n))
    assert {"entry/by_56", "entry/after_56"} <= set(hrs)  # HRS: two-year bins from 50


class _Report:
    min_cell = 2

    def count(self, n):
        return n

    def mean_map(self, total, count):
        return (np.asarray(total, float) / np.maximum(np.asarray(count), 1)).tolist()


def test_disagreement_is_reported_against_each_comparator():
    from utils.data_analysis_04_hrs_chronic_cnn_subgroups import summarise

    d = _dataset(120, seed=6)
    rng = np.random.default_rng(6)
    folds = [(np.arange(60, 120), np.arange(60)), (np.arange(60), np.arange(60, 120))]
    models = ["lightgbm_cells", "elastic_net_cells", "rnn"]
    found = [{"p": {m: rng.random(60) for m in models}, "eg": {"rnn": rng.normal(size=(60, 3, 5))},
              "hyperparameters": {}} for _ in folds]
    config = {"networks": {"rnn": {}}, "subgroups": {
        "benchmarks": ["lightgbm_cells", "elastic_net_cells"], "consensus": models,
        "comparators": ["lightgbm_cells", "elastic_net_cells"], "reference": "lightgbm_cells",
        "references": ["lightgbm_cells", "elastic_net_cells"], "top_share": 0.1, "leave_behind_rows": []}}
    out = summarise(d, folds, found, config, _Report())
    assert out["disagreement"]["reference"] == "lightgbm_cells"
    by_ref = out["disagreement_by_reference"]
    assert list(by_ref) == ["lightgbm_cells", "elastic_net_cells"]
    assert by_ref["elastic_net_cells"]["reference"] == "elastic_net_cells" and "rnn" in by_ref["elastic_net_cells"]


def test_the_static_band_figure_draws_the_statics_below_the_image():
    C, K, P = 3, 4, 2
    att = {"maps": {"signed": {"difference": np.arange(C * K, dtype=float).reshape(C, K).tolist()}},
           "rows_signed": {"difference": [0.1, -0.2, 0.0]}, "statics_signed": {"difference": [0.5, -0.1]}}
    section = {"attribution": {"rnn": att}, "channel_names": ["a", "b", "c"], "static_names": ["female", "x"],
               "bin_ages": [50, 52, 54, 56]}
    fig = static_band_figure(section, {}, "t")
    axes = fig.get_axes()
    assert len(axes) == 5  # map, band, row totals, static margin, colour bar
    band = axes[1]
    assert [t.get_text() for t in band.get_yticklabels()] == ["female", "x"]
    assert [t.get_text() for t in band.texts] == ["+0.5", "-0.1"]


# --- the runner on the fixture ------------------------------------------------------------------
def _run(*args):
    return subprocess.run([PYTHON, str(SCRIPT), *map(str, args)], cwd=ROOT, capture_output=True, text=True, check=True)


def _attribution_section(att: dict, task: dict) -> None:
    C, P = len(task["channel_names"]), len(task["static_names"])
    for kind in ("signed", "abs"):
        assert np.array(att["maps"][kind]["all"], dtype=float).shape == (C, 13)  # observed-cell maps, floored
    assert len(att["statics_signed"]["all"]) == P and len(att["rows_abs"]["all"]) == C


@pytest.mark.parametrize("part", ["time_order", "statics"])
def test_a_secondary_part_runs_on_every_person_and_reports_aggregates(part, tmp_path):
    run_dir, reports = tmp_path / part, tmp_path / "reports"
    _run("prepare", "--profile", "smoke", "--rand-file", FIXTURE, "--tasks", "death", "--stage", "secondary",
         "--part", part, "--run-dir", run_dir, "--report-dir", reports)
    plan = json.loads((run_dir / "plan.json").read_text())
    assert plan["part"] == part and plan["stage"] == "secondary" and len(plan["cells"]) == 2 * 2
    assert list(json.loads((run_dir / "config.json").read_text())["networks"]) == ["rnn"]  # the CNN is dropped
    done = _run("cell", "--run-dir", run_dir, "--all")
    assert "repeat 0 fold 0: start" in done.stdout and f"{part} done" in done.stdout  # progress lines
    _run("finalize", "--run-dir", run_dir, "--report-dir", reports)
    report = json.loads(next(reports.glob(f"06_rerun_hrs_secondary_{part}_*[0-9].json")).read_text())
    task = report["tasks"]["death"]
    assert task["design"]["sample"].startswith("full") and len(task["design"]["lockbox_hash"]) == 64
    found = task[part]
    if part == "time_order":
        assert found["arms"] == ["original", "time_history", "time_person", "time_latest"]
        gap = found["cost_difference"]["time_latest/rnn-lightgbm_cells"]["auc"]
        assert gap["k"] == 4 and "ci95" in gap
        assert "arm time_latest" in done.stdout
    else:
        # the sex flip, over people with sex recorded only
        assert found["flip"]["elastic_net_cells"]["sd"] == pytest.approx(0, abs=1e-9)  # linear: one shift for all
        assert isinstance(found["flip_known_per_repeat"], int) and "flip_note" in found
        assert set(found["permutation"]) >= {"static:female", "row:bmi"}
        # joint EG over cells and statics for the network; TreeSHAP and exact attributions for the comparators
        assert found["attribution"]["rnn"]["scale"] == "P(case)"
        assert found["attribution"]["lightgbm_cells"]["scale"] == "log-odds"
        for model in ("rnn", "lightgbm_cells", "elastic_net_cells"):
            _attribution_section(found["attribution"][model], task)
        assert "observed cells only" in found["attribution_note"] and "value-only" in found["attribution_note"]
        # the network's ranks against each comparator: on the population maps and per cell-run with corrected t
        for ref in ("lightgbm_cells", "elastic_net_cells"):
            agreement = found["rank_agreement"][f"rnn-{ref}"]
            assert set(agreement["population"]) >= {"cells_abs", "cells_top_jaccard", "cells_row_profile",
                                                    "cells_column_profile", "cells_signed", "rows_abs",
                                                    "statics_abs", "combined_abs", "combined_signed"}
            assert set(agreement["per_cell"]) == set(agreement["population"])  # the same metrics, per cell-run
            assert all(t["k"] <= 4 for t in agreement["per_cell"].values())  # a fold whose ranks tie is left out
        # D59's controls on every fold of repeat 0, and only there
        controls = found["controls"]
        assert controls["repeats"] == [0] and controls["folds"] == [0, 1] and controls["limit"] == 0.2
        for tag in ("param_random", "label_random"):
            for kind in ("cells", "statics", "combined"):
                check = controls[tag][kind]
                assert len(check["mass_ratio_by_fold"]) == 2 and len(check["similarity_by_fold"]) == 2
                assert isinstance(check["passes"], bool)
        cells = sorted((run_dir / "cells").rglob("*.json"))
        records = [json.loads(c.read_text()) for c in cells]
        assert {r["repeat"] for r in records if "controls" in r["result"]} == {0}
        # the cohort comparison reads the report and says where it wrote its own
        said = _run("cohorts", "--profile", "smoke", "--report", next(reports.glob("06_rerun_hrs_secondary_statics_*[0-9].json")),
                    "--report-dir", reports)
        assert "Report written to" in said.stdout
    text = json.dumps(report)
    assert '"p/' not in text and "household" not in text  # no person-level array leaves the run directory


# --- base fits reused from statics (--base-run) ---------------------------------------------------
def test_a_saved_ensemble_loads_bit_identical(tmp_path):
    import importlib.util

    from utils.data_analysis_04_hrs_chronic_cnn import Ensemble, build_network, fit_scaler, image_scaling, tensors
    from utils.data_analysis_06_secondary import load_ensemble, save_ensemble

    spec = importlib.util.spec_from_file_location("hrs04", ROOT / "src" / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("smoke")
    d = _dataset(80, seed=7)
    static = d.static.copy()
    static[:5, 1] = np.nan  # a missing static: the scaler flags it
    d = dataclasses.replace(d, static=static)
    rows = np.arange(d.n)
    scaler = fit_scaler(d, rows, image_scaling(config, "rnn"))
    hyper = {"hidden": 8, "dropout": 0.1}
    torch.manual_seed(0)
    n_static = len(d.static_names) + int(scaler.flagged.sum())
    members = [build_network("rnn", config["networks"]["rnn"]["architecture"], 3, 5, hyper, n_static).eval()
               for _ in range(2)]
    model = Ensemble(members, scaler, [3, 4])
    path = tmp_path / "secondary_r00_f0_rnn.pt"
    with open(path, "wb") as handle:
        save_ensemble(handle, model, "rnn", hyper, config, d)
    loaded, meta = load_ensemble(path)
    assert meta["network"] == "rnn" and meta["hyper"] == hyper and loaded.epochs == [3, 4]
    assert np.array_equal(loaded.scaler.flagged, scaler.flagged)
    image, static_t, _ = tensors(d, rows, model.scaler)
    image2, static2, _ = tensors(d, rows, loaded.scaler)
    assert torch.equal(image, image2) and torch.equal(static_t, static2)
    assert np.array_equal(model.predict(image, static_t), loaded.predict(image2, static2))
    eg = model.expected_gradients(image[:6], static_t[:6], image[10:30], 8, 3, True, static_baselines=static_t[10:30])
    eg2 = loaded.expected_gradients(image2[:6], static2[:6], image2[10:30], 8, 3, True, static_baselines=static2[10:30])
    assert np.array_equal(eg[0], eg2[0]) and np.array_equal(eg[1], eg2[1])


def _rerun_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("rerun06", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def statics_run(tmp_path_factory):
    """One finalized statics run on the fixture: the base fits the other parts reuse."""
    root = tmp_path_factory.mktemp("base")
    run_dir = root / "statics"
    _run("prepare", "--profile", "smoke", "--rand-file", FIXTURE, "--tasks", "death", "--stage", "secondary",
         "--part", "statics", "--run-dir", run_dir, "--report-dir", root / "reports")
    _run("cell", "--run-dir", run_dir, "--all")
    _run("finalize", "--run-dir", run_dir, "--report-dir", root / "reports")
    return run_dir


def _same(a, b) -> bool:
    if isinstance(a, dict):
        return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b, equal_nan=True)
    if isinstance(a, float) and np.isnan(a):
        return isinstance(b, float) and np.isnan(b)
    return a == b


def _without_timing(node):
    if isinstance(node, dict):
        return {k: _without_timing(v) for k, v in node.items() if k not in ("seconds", "reused")}
    if isinstance(node, list):
        return [_without_timing(v) for v in node]
    return node


def _cell_results(run_dir: Path) -> list:
    from utils.data_analysis_06_secondary import join_arrays

    out = []
    for record_path in sorted((run_dir / "cells").rglob("*.json")):
        record = json.loads(record_path.read_text())
        with np.load(record_path.with_suffix(".npz")) as arrays:
            out.append(_without_timing(join_arrays(record["result"], {k: arrays[k] for k in arrays.files})))
    return out


@pytest.mark.parametrize("part", ["time_order", "disagreement", "life_course", "learning_curve", "pathways",
                                  "stability"])
def test_a_part_reusing_the_statics_fits_matches_its_standalone_run(part, statics_run, tmp_path):
    """--base-run: no reused model is tuned or refitted, and (stability aside) every result is bit-identical to the
    part run alone; stability fits at statics' hyperparameters instead of its own search."""
    from unittest import mock

    rerun = _rerun_module()
    common = ("--profile", "smoke", "--rand-file", FIXTURE, "--tasks", "death", "--stage", "secondary", "--part", part,
              "--report-dir", tmp_path / "reports")
    alone, reused = tmp_path / "alone", tmp_path / "reused"
    _run("prepare", *common, "--run-dir", alone)
    _run("cell", "--run-dir", alone, "--all")
    _run("prepare", *common, "--run-dir", reused, "--base-run", statics_run)
    plan, config = rerun.load_plan(reused)
    assert plan["base_run"] == str(statics_run) and len(plan["base_config_hash"]) == 64

    import utils.data_analysis_04_hrs_chronic_cnn_benchmarks as benchmarks_module
    from utils.data_analysis_04_hrs_chronic_cnn import tune as real_tune

    tuned, benchmarked = [], []
    real_fit = benchmarks_module.fit_benchmarks

    def spy_tune(data, rows, network, config, seed, *args, **kwargs):
        tuned.append((id(data), len(rows), network))
        return real_tune(data, rows, network, config, seed, *args, **kwargs)

    def spy_fit(data, train, test, config, seed, inner, only=None, **kwargs):
        benchmarked.append((id(data), len(train), tuple(only or ())))
        return real_fit(data, train, test, config, seed, inner, only=only, **kwargs)

    modules = ["utils.data_analysis_06_secondary", "utils.data_analysis_04_hrs_chronic_cnn_comparisons",
               "utils.data_analysis_04_hrs_chronic_cnn_subgroups", "utils.data_analysis_04_hrs_chronic_cnn_patterns",
               "utils.data_analysis_04_hrs_chronic_cnn_learning_curve", "utils.data_analysis_04_hrs_chronic_cnn_stability"]
    import importlib

    loaded = {m: importlib.import_module(m) for m in modules}
    patches = [mock.patch.object(module, name, spy) for module in loaded.values()
               for name, spy in (("tune", spy_tune), ("fit_benchmarks", spy_fit)) if hasattr(module, name)]
    full = set()
    for p in patches:
        p.start()
    try:
        for index, entry in enumerate(plan["cells"]):
            data = rerun.load_dataset(reused, entry["task"])
            full.add((id(data), entry["n_train"]))
            assert rerun.compute_cell(reused, plan, config, index)
    finally:
        for p in patches:
            p.stop()
    if part in ("time_order", "learning_curve"):  # the spies see the fits that still happen (other arms, shares)
        assert tuned and benchmarked
    reused_models = {"rnn", "lightgbm_cells", "elastic_net_cells"}
    assert not [t for t in tuned if (t[0], t[1]) in full and t[2] == "rnn"]  # the GRU is never tuned on its base rows
    assert not [b for b in benchmarked if (b[0], b[1]) in full and reused_models & set(b[2])]
    if part == "stability":
        statics_cells = _cell_results(statics_run)
        for found, base in zip(_cell_results(reused), statics_cells):
            assert found["hyperparameters"]["rnn"] == base["hyperparameters"]["rnn"]
    else:
        assert all(_same(a, b) for a, b in zip(_cell_results(reused), _cell_results(alone)))
        assert len(_cell_results(reused)) == len(plan["cells"])


def _fake_base(statics_run: Path, root: Path, change) -> Path:
    import shutil

    fake = root / "fake_base"
    fake.mkdir()
    shutil.copy(statics_run / "config.json", fake / "config.json")
    plan = json.loads((statics_run / "plan.json").read_text())
    change(plan)
    (fake / "plan.json").write_text(json.dumps(plan))
    return fake


@pytest.mark.parametrize("change,message", [
    (lambda p: p.update(cohort="bcs70"), "secondary statics run"),
    (lambda p: p.update(part="time_order"), "secondary statics run"),
    (lambda p: p.update(frozen_recipe_hash="0" * 64), "another frozen development recipe"),
    (lambda p: p.update(cells=[c for c in p["cells"] if c["repeat"] == 0]), "this part needs"),
    (lambda p: p.update(tasks=["diabe"]), "has no task"),
])
def test_prepare_refuses_a_base_run_that_does_not_match(change, message, statics_run, tmp_path):
    fake = _fake_base(statics_run, tmp_path, change)
    done = subprocess.run([PYTHON, str(SCRIPT), "prepare", "--profile", "smoke", "--rand-file", FIXTURE, "--tasks",
                           "death", "--stage", "secondary", "--part", "time_order", "--run-dir", tmp_path / "x",
                           "--report-dir", tmp_path, "--base-run", fake], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode != 0 and message in done.stderr + done.stdout


def test_statics_cannot_reuse_base_fits(statics_run, tmp_path):
    done = subprocess.run([PYTHON, str(SCRIPT), "prepare", "--profile", "smoke", "--rand-file", FIXTURE, "--tasks",
                           "death", "--stage", "secondary", "--part", "statics", "--run-dir", tmp_path / "x",
                           "--report-dir", tmp_path, "--base-run", statics_run], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode != 0 and "statics makes" in done.stderr + done.stdout


def test_the_statics_report_holds_no_base_fit(statics_run):
    reports = statics_run.parent / "reports"
    text = next(reports.glob("06_rerun_hrs_secondary_statics_*[0-9].json")).read_text()
    assert "base_p" not in text and "base_member_p" not in text and "_rnn.pt" not in text
    assert len(list((statics_run / "cells").rglob("*_rnn.pt"))) == 4  # saved in the blind run directory only
