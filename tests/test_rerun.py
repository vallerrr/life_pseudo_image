"""The D60 rerun: its statistics, the cell runner on the HRS fixture, the lockbox guard and the profiles."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from utils.data_analysis_04_hrs_chronic_cnn_benchmarks import BENCHMARKS  # noqa: E402
from utils.shared_rerun import (COMPARATORS, _scores, add_holm, corrected_t, holm, household_bootstrap,  # noqa: E402
                                overall, seed_mean_gaps, verdict)

PYTHON = sys.executable
SCRIPT = ROOT / "src" / "data_analysis" / "06_rerun.py"
FIXTURE = ROOT / "tests" / "fixtures" / "randhrs_fixture.dta"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name[:-3], ROOT / "src" / "data_analysis" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- statistics ------------------------------------------------------------------------------
def test_the_corrected_t_widens_the_naive_interval_by_the_test_train_ratio():
    d = np.array([0.01, 0.03, 0.02, 0.04, 0.00, 0.02, 0.05, 0.01, 0.03, 0.02])
    out = corrected_t(d, n_train=800, n_test=200)
    assert out["k"] == 10 and out["mean"] == pytest.approx(d.mean())
    assert out["se"] == pytest.approx(np.sqrt((1 / 10 + 200 / 800) * d.var(ddof=1)))
    naive = corrected_t(d, n_train=1e12, n_test=1)  # ratio ~ 0: the plain t
    assert naive["se"] == pytest.approx(d.std(ddof=1) / np.sqrt(10), rel=1e-6)
    assert out["ci95"][0] < naive["ci95"][0] and out["ci90"][1] - out["ci90"][0] < out["ci95"][1] - out["ci95"][0]


def test_the_household_bootstrap_of_a_model_against_itself_is_zero():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.clip(0.5 * y + rng.uniform(0, 0.5, 300), 0, 1)
    household = np.repeat(np.arange(150), 2)
    same = household_bootstrap(y, p, p, household, n_boot=200, seed=1)
    assert same["gap"] == 0 and same["ci95"] == [0.0, 0.0]
    better = household_bootstrap(y, p, rng.uniform(size=300), household, n_boot=200, seed=1)
    assert better["ci95"][0] > 0


def test_the_rank_auc_and_the_vector_metrics_match_sklearn():
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 400)
    p = np.round(rng.uniform(size=(3, 400)), 2)  # rounded: ties, which the rank AUC counts half as sklearn does
    for row, auc, loss, brier in zip(p, _scores("auc", y, p), _scores("log_loss", y, p), _scores("brier", y, p)):
        assert auc == pytest.approx(roc_auc_score(y, row))
        assert loss == pytest.approx(log_loss(y, np.clip(row, 1e-6, 1 - 1e-6)))
        assert brier == pytest.approx(brier_score_loss(y, row))


def test_the_lockbox_gap_is_the_mean_of_each_seeds_gap():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 300)
    household = np.repeat(np.arange(150), 2)
    signal = 0.4 * y + rng.uniform(0, 0.6, (3, 300))
    noise = rng.uniform(size=(3, 300))
    out = seed_mean_gaps(y, {"a": signal, "b": noise}, household, [("a", "b"), ("b", "b")], n_boot=200, seed=1)
    per_seed = _scores("auc", y, signal) - _scores("auc", y, noise)
    assert out["a-b"]["auc"]["gap"] == pytest.approx(per_seed.mean()) and out["a-b"]["auc"]["seeds"] == 3
    assert out["a-b"]["auc"]["ci95"][0] > 0 and out["a-b"]["auc"]["p"] < 0.01
    assert out["b-b"]["auc"]["gap"] == 0 and out["b-b"]["auc"]["p"] == 1.0
    one = seed_mean_gaps(y, {"a": signal[:1], "b": noise[:1]}, household, [("a", "b")], n_boot=200, seed=1)
    old = household_bootstrap(y, signal[0], noise[0], household, n_boot=200, seed=1)  # one seed: the plain bootstrap
    assert one["a-b"]["auc"]["gap"] == pytest.approx(old["gap"])
    assert one["a-b"]["auc"]["ci95"] == pytest.approx(old["ci95"])


def test_holm_adjusts_the_secondary_networks_only():
    assert holm({"a": 0.01, "b": 0.04, "c": float("nan")}) == pytest.approx({"a": 0.02, "b": 0.04, "c": float("nan")},
                                                                            nan_ok=True)
    assert holm({"a": 0.03, "b": 0.02}) == {"a": 0.04, "b": 0.04}  # step-down keeps the order monotone
    gaps = {f"{n}-{c}": {"auc": {"p": p}} for n, p in (("rnn", 0.01), ("cnn", 0.02), ("records", 0.3))
            for c in COMPARATORS}
    add_holm(gaps, ["rnn", "cnn", "records"], metrics=("auc",))
    assert "p_holm" not in gaps[f"rnn-{COMPARATORS[0]}"]["auc"]
    assert gaps[f"cnn-{COMPARATORS[0]}"]["auc"]["p_holm"] == pytest.approx(0.04)
    assert gaps[f"records-{COMPARATORS[1]}"]["auc"]["p_holm"] == pytest.approx(0.3)


def _gap(lo95, hi95, lo90, hi90):
    return {"ci95": [lo95, hi95], "ci90": [lo90, hi90]}


def test_the_verdict_follows_the_d60_rule():
    win = {"a": _gap(0.01, 0.03, 0.012, 0.028), "b": _gap(0.002, 0.02, 0.004, 0.018), "c": _gap(-0.01, 0.02, -0.005, 0.015)}
    assert verdict(win)["verdict"] == "win"
    one_below = {**win, "d": _gap(-0.03, -0.001, -0.025, -0.004)}
    assert verdict(one_below)["verdict"] != "win"
    tie = {"a": _gap(-0.012, 0.012, -0.008, 0.009), "b": _gap(-0.011, 0.011, -0.009, 0.009), "c": _gap(0.02, 0.06, 0.03, 0.05)}
    assert verdict(tie)["verdict"] == "tie"
    assert verdict({"a": _gap(-0.05, 0.05, -0.04, 0.04)})["verdict"] == "inconclusive"
    calls = {c: verdict(win) for c in COMPARATORS}
    assert overall(calls) == "win"
    assert overall({COMPARATORS[0]: verdict(win), COMPARATORS[1]: verdict(tie)}) != "win"  # a win needs both


# --- the profiles ----------------------------------------------------------------------------
def test_the_rerun_profiles_fit_every_benchmark_and_the_three_networks():
    a04, a05 = _script("04_hrs_chronic_cnn.py"), _script("05_bcs70_cnn.py")
    for config in (a04.load_config("rerun"), a05.load_config("rerun")):
        assert not config.get("skip_benchmarks") and config.get("run_benchmarks", True)
        assert set(COMPARATORS) <= set(BENCHMARKS)
        assert list(config["networks"]) == ["rnn", "cnn", "records"]
        assert config["networks"]["cnn"]["architecture"]["pooling"] == "attention"
        assert config["rerun_design"]["repeats"] == 10 and config["outer_folds"] == 5
    assert len(a04.load_config("rerun")["conditions"]) == 9 and len(a05.load_config("rerun")["tasks"]) == 8
    assert a04.load_config("rerun")["conditions"][-1] == "new_diabe"  # Gate 2
    for config in (a04.load_config("rerun"), a05.load_config("rerun")):  # Gate 2: maps in repeat 0, shuffle every fold
        assert config["attribution"]["development_repeats"] == 1 and config["attribution"]["n_explain"] == 2000
        assert config["sanity"]["label_random_folds"] == [0, 1, 2, 3, 4] and config["sanity"]["param_random"]
    assert "birth_class" not in a05.load_config("rerun")["static_set"]  # D60 C3: class at 0 is the image's cell only
    assert a04.load_config("full")["networks"]["cnn"]["architecture"]["pooling"] == "attention"  # D60's default
    for config in (a04.load_config("pooling"), a05.load_config("pooling")):  # D57's comparison keeps its mean arm
        assert config["networks"]["cnn"]["architecture"]["pooling"] == "mean"
        assert config["networks"]["cnn_age"]["architecture"].get("pooling", "mean") == "mean"


# --- the runner on the HRS fixture -----------------------------------------------------------
def _run(*args, check=True):
    return subprocess.run([PYTHON, str(SCRIPT), *map(str, args)], cwd=ROOT, capture_output=True, text=True, check=check)


@pytest.fixture(scope="module")
def development(tmp_path_factory):
    base = tmp_path_factory.mktemp("rerun")
    run_dir, reports = base / "dev", base / "reports"
    _run("prepare", "--profile", "smoke", "--rand-file", FIXTURE, "--tasks", "death", "--run-dir", run_dir,
         "--report-dir", reports)
    _run("cell", "--run-dir", run_dir, "--all")
    _run("finalize", "--run-dir", run_dir, "--report-dir", reports)
    report = json.loads(next(reports.glob("06_rerun_hrs_development_*[0-9].json")).read_text())
    return run_dir, reports, report


def test_finalize_reports_every_cell_and_model_with_gaps_and_maps(development):
    run_dir, reports, report = development
    plan = json.loads((run_dir / "plan.json").read_text())
    assert len(plan["cells"]) == 2 * 2  # smoke: 2 repeats x 2 folds
    section = report["tasks"]["death"]
    assert len(section["cells"]) == 4 and report["config_hash"] == plan["config_hash"]
    assert set(section["metrics_mean"]) == set(report["meta"]["models"])
    for key in ("lightgbm_cells", "elastic_net_cells"):
        gap = section["gaps"][f"rnn-{key}"]["auc"]
        assert gap["k"] == 4 and "ci95" in gap and "ci90" in gap
    assert set(section["maps"]["rnn"]["eg_abs"]) == {"all", "cases", "controls", "difference"}
    for entry in plan["cells"]:  # Gate 2: maps and their controls in repeat 0 only
        stem = run_dir / "cells" / entry["task"] / f"{entry['stage']}_r{entry['repeat']:02d}_f{entry['fold']}"
        with np.load(stem.with_suffix(".npz")) as arrays:
            assert (len(arrays["map_names"]) > 0) == (entry["repeat"] == 0)
        sanity = json.loads(stem.with_suffix(".json").read_text())["result"]["sanity"]
        assert bool(sanity) == (entry["repeat"] == 0)
        shuffled = entry["repeat"] == 0 and entry["fold"] in report["config"]["sanity"]["label_random_folds"]
        assert any("label_random" in k for k in sanity) == shuffled
    assert "p_holm" in section["gaps"]["cnn-lightgbm_cells"]["auc"] and "p_holm" not in section["gaps"]["rnn-lightgbm_cells"]["auc"]
    assert len(section["design"]["lockbox_hash"]) == 64
    rows = next(reports.glob("06_rerun_hrs_development_*_rows.csv")).read_text().splitlines()
    assert len(rows) == 1 + 4 * len(report["meta"]["models"])
    assert "calibration_slope" in rows[0] and "f1_flag" in rows[0]


def test_a_recomputed_cell_gives_the_same_predictions(development, tmp_path):
    run_dir, _, _ = development
    plan = json.loads((run_dir / "plan.json").read_text())
    entry = plan["cells"][1]
    stem = f"{entry['stage']}_r{entry['repeat']:02d}_f{entry['fold']}"
    copy = tmp_path / "copy"
    (copy / "cells" / entry["task"]).mkdir(parents=True)
    for name in ("plan.json", "config.json"):
        (copy / name).write_bytes((run_dir / name).read_bytes())
    (copy / "datasets").mkdir()
    for file in (run_dir / "datasets").iterdir():
        (copy / "datasets" / file.name).write_bytes(file.read_bytes())
    _run("cell", "--run-dir", copy, "--index", 1)
    with np.load(run_dir / "cells" / entry["task"] / f"{stem}.npz") as first, \
            np.load(copy / "cells" / entry["task"] / f"{stem}.npz") as second:
        assert list(first.files) == list(second.files)
        for key in first.files:
            assert np.array_equal(first[key], second[key]), key


def test_the_lockbox_opens_only_with_the_frozen_hash(development, tmp_path):
    run_dir, _, _ = development
    common = ("prepare", "--profile", "smoke", "--rand-file", FIXTURE, "--tasks", "death", "--stage", "lockbox",
              "--run-dir", tmp_path / "box", "--report-dir", tmp_path)
    for extra in ((), ("--frozen-hash", "0" * 64)):
        refused = _run(*common, *extra, check=False)
        assert refused.returncode != 0 and "PermissionError" in refused.stderr
        assert not (tmp_path / "box" / "plan.json").exists()
    frozen = json.loads((run_dir / "plan.json").read_text())["config_hash"]
    _run(*common, "--frozen-hash", frozen)
    plan = json.loads((tmp_path / "box" / "plan.json").read_text())
    assert [(c["stage"], c["repeat"], c["fold"]) for c in plan["cells"]] == [("lockbox", 0, 0), ("lockbox", 1, 0)]
    _run("cell", "--run-dir", tmp_path / "box", "--all")
    _run("finalize", "--run-dir", tmp_path / "box", "--report-dir", tmp_path)
    report = json.loads(next(tmp_path.glob("06_rerun_hrs_lockbox_*[0-9].json")).read_text())
    section = report["tasks"]["death"]
    gap = section["gaps"]["rnn-lightgbm_cells"]["auc"]
    assert gap["seeds"] == 2 and "ci95" in gap and section["lockbox"]["seeds"] == 2
    assert "p_holm" in section["gaps"]["cnn-elastic_net_cells"]["auc"]
    assert report["verdict"]["by_comparator"]["lightgbm_cells"]["tasks"] == 1


def test_prevalence_is_withheld_where_the_case_count_is_suppressed():
    a06 = _script("06_rerun.py")
    metrics = {"auc": 0.7, "prevalence": 0.05, "members": {"metrics_mean": {"prevalence": 0.05, "auc": 0.6}}}
    assert a06.guarded_metrics(metrics, 120) == metrics
    hidden = a06.guarded_metrics(metrics, "<11")
    assert "prevalence" not in hidden and "prevalence" not in hidden["members"]["metrics_mean"]


def test_the_learning_curve_slope_weighs_every_share_the_same():
    from utils.data_analysis_04_hrs_chronic_cnn_learning_curve import _ols_slope

    shares = np.array([0.25] * 10 + [0.5] * 10 + [1.0] * 5)  # share 1.0 runs once per fold, the others per repeat
    x = np.log2(shares * 1000)
    rng = np.random.default_rng(0)
    y = np.where(shares == 1.0, 0.05, 0.0) + rng.normal(0, 0.01, len(x))
    weighted = _ols_slope(x, y, shares)["slope"]
    means = np.array([y[shares == s].mean() for s in (0.25, 0.5, 1.0)])
    through_means = np.polyfit(np.log2(np.array([0.25, 0.5, 1.0]) * 1000), means, 1)[0]
    assert weighted == pytest.approx(through_means)
    assert _ols_slope(x, y)["slope"] < weighted  # unweighted, the 100% point counted less


def test_dementia_is_reported_but_left_out_of_the_lockbox_verdict():
    gaps = {"hrs/diabe": _gap(0.01, 0.03, 0.012, 0.028), "hrs/death": _gap(0.002, 0.02, 0.004, 0.018),
            "hrs/dementia": _gap(-0.09, -0.01, -0.08, -0.02)}
    call = verdict(gaps)
    assert call["verdict"] == "win" and call["tasks"] == 2 and call["descriptive_only"] == ["hrs/dementia"]
    assert call["below_zero_95"] == []


def test_extra_benchmarks_are_never_taken_for_networks():
    a06 = _script("06_rerun.py")
    models = ["lightgbm_cells", "elastic_net_cells", "lightgbm_static", "lightgbm_mask", "rnn", "cnn"]
    metrics = {m: {"auc": 0.7, "average_precision": 0.3, "log_loss": 0.4, "brier": 0.1} for m in models}
    records = [{"n_train": 800, "n_test": 200, "result": {"metrics": metrics}} for _ in range(3)]
    gaps = a06.development_gaps(records, models, ["rnn", "cnn"])
    assert sorted(gaps) == sorted(f"{n}-{c}" for n in ("rnn", "cnn") for c in COMPARATORS)


def test_a_task_subset_is_part_of_the_config_hash(tmp_path):
    def hash_of(*tasks):
        run = tmp_path / ("_".join(tasks) or "all")
        _run("prepare", "--profile", "smoke", "--rand-file", FIXTURE, *(("--tasks", *tasks) if tasks else ()),
             "--run-dir", run, "--report-dir", tmp_path)
        return json.loads((run / "plan.json").read_text())["config_hash"]

    assert hash_of("diabe", "death") == hash_of() != hash_of("death")
