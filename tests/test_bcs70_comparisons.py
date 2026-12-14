"""BCS70 comparisons: the childhood rewrites, the life-course designs and the command, on the fixture (D51)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from fixtures import bcs70_fixture as fx
from utils.data_analysis_05_bcs70_cnn_comparisons import (
    childhood_arms,
    childhood_groups,
    childhood_bins,
    childhood_variant,
    hypotheses,
    lifecourse_indicators,
)
from utils.data_analysis_04_hrs_chronic_cnn import build_network, fit_scaler, tensors
from utils.shared_bcs70_tasks import TASKS, build_task_dataset
from utils.shared_bcs70_variables import build_table

ROOT = Path(__file__).resolve().parents[1]
ROWS = ["social_class", "owner_occupier", "benefits"]
SPEC = {"rows": ROWS, "until": 16, "arms": ["none", "level", "shuffled"], "single_ages": True}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("bcs70_comparisons")
    fx.write_fixture(root)
    return root, build_task_dataset(build_table(root), TASKS["obese_46"])


def _parts(d):
    child = childhood_bins(d, 16)
    adult = np.setdiff1d(np.arange(d.X.shape[2]), child)
    c = [d.channel_names.index(r) for r in ROWS]
    other = [i for i in range(d.X.shape[1]) if i not in c]
    return child, adult, c, other


def _same(a, b):
    return np.array_equal(np.nan_to_num(a, nan=-999), np.nan_to_num(b, nan=-999))


def test_arms_cover_every_childhood_sweep(data):
    _, d = data
    assert childhood_arms(d, SPEC) == ["none", "level", "shuffled", "only_0", "only_5", "only_10", "only_16"]


@pytest.mark.parametrize("how", ["none", "level", "shuffled", "only_0", "only_5", "only_10", "only_16"])
def test_only_childhood_cells_of_the_rows_change(data, how):
    _, d = data
    child, adult, c, other = _parts(d)
    v = childhood_variant(d, ROWS, how, 16, np.random.default_rng(0))
    assert _same(v.X[:, :, adult], d.X[:, :, adult]) and np.array_equal(v.M[:, :, adult], d.M[:, :, adult])
    assert _same(v.X[:, other], d.X[:, other]) and np.array_equal(v.M[:, other], d.M[:, other])
    assert np.array_equal(v.M, np.isfinite(v.X))
    assert (v.Delta[v.M] == 0).all()


def test_groups_and_their_arms(data):
    _, d = data
    groups = {**SPEC, "groups": {"cognition": ["cognition"], "bmi": ["bmi"]}}
    assert childhood_groups(SPEC) == {"child": ROWS}
    assert childhood_groups(groups) == {"cognition": ["cognition"], "bmi": ["bmi"]}
    assert childhood_arms(d, groups, ["cognition"]) == ["none", "level", "shuffled", "only_5", "only_10", "only_16"]
    assert childhood_arms(d, groups, ["bmi"]) == ["none", "level", "shuffled", "only_10", "only_16"]


@pytest.mark.parametrize("row", ["cognition", "bmi"])
def test_a_group_rewrites_only_its_own_row(data, row):
    _, d = data
    child = childhood_bins(d, 16)
    r = d.channel_names.index(row)
    other = [i for i in range(d.X.shape[1]) if i != r]
    for how in ("none", "level", "shuffled", "only_10"):
        v = childhood_variant(d, [row], how, 16, np.random.default_rng(2))
        assert _same(v.X[:, other], d.X[:, other]) and np.array_equal(v.M[:, other], d.M[:, other])
        assert np.array_equal(v.M, np.isfinite(v.X))
    assert not childhood_variant(d, [row], "none", 16, np.random.default_rng(0)).M[:, r, child].any()


def test_none_and_only(data):
    _, d = data
    child, _, c, _ = _parts(d)
    assert not childhood_variant(d, ROWS, "none", 16, np.random.default_rng(0)).M[:, c][:, :, child].any()
    v = childhood_variant(d, ROWS, "only_10", 16, np.random.default_rng(0))
    ages = np.asarray(d.bin_ages)[child]
    sub = v.M[:, c][:, :, child]
    assert not sub[:, :, ages != 10].any()
    assert np.array_equal(sub[:, :, ages == 10], d.M[:, c][:, :, child][:, :, ages == 10])


def test_level_keeps_pattern_and_mean(data):
    _, d = data
    child, _, c, _ = _parts(d)
    v = childhood_variant(d, ROWS, "level", 16, np.random.default_rng(0))
    a, b = d.X[:, c][:, :, child], v.X[:, c][:, :, child]
    assert np.array_equal(np.isfinite(a), np.isfinite(b))
    with np.errstate(invalid="ignore"), pytest.warns(RuntimeWarning):
        assert np.allclose(np.nanmean(a, axis=2), np.nanmean(b, axis=2), equal_nan=True)
        assert np.nanmax(np.nanstd(b, axis=2)) < 1e-9


def test_shuffle_keeps_each_persons_values_and_rows_aligned(data):
    _, d = data
    child, _, c, _ = _parts(d)
    v = childhood_variant(d, ROWS, "shuffled", 16, np.random.default_rng(1))
    a, b = d.X[:, c][:, :, child], v.X[:, c][:, :, child]
    for i in range(len(a)):  # the same set of sweep columns, reordered
        cols_a = sorted(map(tuple, np.nan_to_num(a[i].T, nan=-999)))
        cols_b = sorted(map(tuple, np.nan_to_num(b[i].T, nan=-999)))
        assert cols_a == cols_b
    assert not _same(a, b)


def test_lifecourse_designs(data):
    _, d = data
    ind, complete = lifecourse_indicators(d, {"row": "social_class", "disadvantaged": [0]})
    assert ind.shape == (d.n, 4) and complete.any() and not complete.all()
    assert set(np.unique(ind[complete])) <= {0.0, 1.0}
    h = hypotheses(ind[complete])
    assert h["null"].shape[1] == 0 and h["additive"].shape[1] == 4 and h["mobility"].shape[1] == 3
    assert h["saturated"].shape[1] == 15 and (h["saturated"].sum(axis=1) <= 1).all()  # one term per path (D59)
    assert np.array_equal(h["accumulation"][:, 0], ind[complete].sum(axis=1))
    assert (h["mobility"].sum(axis=1) <= 1).all()
    # nested: every hypothesis's terms are the same for everyone on the same path through 0/5/10/16
    every = np.array([[a, b, c, e] for a in (0, 1) for b in (0, 1) for c in (0, 1) for e in (0, 1)], dtype=float)
    every_h = hypotheses(every)
    path = (every @ np.array([8, 4, 2, 1])).astype(int)
    assert np.array_equal(path, np.arange(16))
    for name, design in every_h.items():
        assert len({tuple(r) for r in design}) <= 16
    assert np.linalg.matrix_rank(np.column_stack([np.ones(16), every_h["saturated"]])) == 16


def test_lifecourse_lrt_is_one_test_on_every_complete_case(data):
    from utils.data_analysis_05_bcs70_cnn_comparisons import lifecourse_lrt

    _, d = data
    spec = {"row": "social_class", "disadvantaged": [0], "drop_statics": ["birth_class"]}
    found = lifecourse_lrt(d, spec)
    _, complete = lifecourse_indicators(d, spec)
    assert found["n"] == int(complete.sum())
    lr = found["against_saturated"]
    assert {"null", "additive", "mobility", "accumulation", "critical_0"} <= set(lr)
    assert lr["mobility"]["df"] == found["saturated_terms"] - 3 and lr["null"]["df"] == found["saturated_terms"]
    assert all(v["deviance_above_saturated"] >= -1e-6 for v in lr.values())  # nested: never fits better
    assert all(v["p"] is None or 0 <= v["p"] <= 1 for v in lr.values())


def _format_net(d, kind, times=None):
    torch.manual_seed(0)
    arch = {"type": kind, "layers": 1, "bidirectional": True, **({"times": times} if times is not None else {})}
    hyper = {"hidden": 8, "dropout": 0.0}
    return build_network(kind, arch, d.X.shape[1], d.X.shape[2], hyper, tensors(d, np.arange(5), fit_scaler(d, np.arange(d.n)))[1].shape[1]).eval()


def test_records_never_read_empty_bins(data):
    _, d = data
    image, static, _ = tensors(d, np.arange(200), fit_scaler(d, np.arange(d.n)))
    net = _format_net(d, "records", [float(a) for a in d.bin_ages])
    empty = image[:, 1].amax(dim=1) == 0  # (n, K) bins with no row observed
    assert empty.any() and (~empty).any()
    noisy = image.clone()
    for plane in (0, 2):  # values and Delta of empty bins: not steps, so never read
        noisy[:, plane] = torch.where(empty[:, None, :], torch.randn_like(noisy[:, plane]) * 5, noisy[:, plane])
    with torch.no_grad():
        assert torch.allclose(net(image, static), net(noisy, static), atol=1e-6)
        seen = image.clone()
        seen[:, 0] = torch.where(~empty[:, None, :] & (image[:, 1] > 0), image[:, 0] + 1, image[:, 0])
        assert not torch.allclose(net(image, static), net(seen, static))  # observed values are read


def test_records_times_and_flat_planes(data):
    _, d = data
    image, static, _ = tensors(d, np.arange(100), fit_scaler(d, np.arange(d.n)))
    flat = _format_net(d, "flat")
    other = image.clone()
    other[:, 2] = torch.randn_like(other[:, 2])
    with torch.no_grad():
        assert flat(image, static).shape == (100,)
        assert torch.allclose(flat(image, static), flat(other, static))  # Delta is not a flat input
        a = _format_net(d, "records", [float(t) for t in d.bin_ages])(image, static)
        b = _format_net(d, "records")(image, static)  # bins as equal steps (the HRS clock)
    assert not torch.allclose(a, b)
    with pytest.raises(ValueError, match="bin times"):
        _format_net(d, "records", [0.0, 1.0])


def test_comparisons_command_on_the_fixture(data, tmp_path):
    root, _ = data
    script = ROOT / "src" / "data_analysis" / "05_bcs70_cnn.py"
    done = subprocess.run([sys.executable, str(script), "comparisons", "--profile", "smoke", "--data-root", str(root),
                           "--report-dir", str(tmp_path)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    report = json.loads(sorted(tmp_path.glob("05_bcs70_cnn_comparisons_*.json"))[-1].read_text())
    assert "error" not in report, report.get("error")
    summary = report["tasks"]["degree_34"]["summary"]
    assert {"time_order", "inputs", "ensemble", "childhood"} <= set(summary["gaps"])
    gaps = summary["gaps"]["childhood"]
    assert "child_only_16/cnn - original/cnn" in gaps
    assert "cognition_only_5/cnn - cognition_none/cnn" in gaps and "bmi_level/lightgbm_cells - original/lightgbm_cells" in gaps
    assert not any(k.startswith(("bmi_only_0", "bmi_only_5")) for k in gaps)
    assert "critical_0" in summary["lifecourse"]["against_saturated"]
    assert "mobility" in summary["lifecourse"]["lrt"]["against_saturated"]  # D59: nested, tested once
    assert {"original/cnn", "child_only_16/cnn", "format/records"} <= set(summary["members_mean"])  # D56
    fmt = summary["gaps"]["format"]
    for name in ("flat", "records"):
        assert {f"format/{name} - original/{m}" for m in ("cnn", "rnn", "lightgbm_cells")} <= set(fmt)


def test_patterns_command_and_figures_on_the_fixture(data, tmp_path):
    """D55: accumulation and childhood events on degree by 34, the records GRU included, drawable from the JSON."""
    root, _ = data
    script = ROOT / "src" / "data_analysis" / "05_bcs70_cnn.py"
    done = subprocess.run([sys.executable, str(script), "patterns", "--profile", "smoke", "--data-root", str(root),
                           "--report-dir", str(tmp_path)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    path = sorted(tmp_path.glob("05_bcs70_cnn_patterns_*.json"))[-1]
    report = json.loads(path.read_text())
    assert "error" not in report, report.get("error")
    summary = report["tasks"]["degree_34"]["summary"]
    assert summary["networks"] == ["cnn", "rnn", "records"] and summary["sensitive"] == "10_16"
    assert summary["definitions"]["column_ages"] == {"0_5": [0.0, 5.0], "5_10": [10.0], "10_16": [16.0]}
    assert {"accumulation/0", "events/class_fall/in_0_5", "events/cognition_drop/sensitive_only"} <= set(summary["groups"])
    assert not any("left_work" in g for g in summary["groups"])  # no HRS rows merged in
    from utils.data_analysis_04_hrs_chronic_cnn_patterns import pattern_figures
    from utils.shared_style import load_style

    figs = pattern_figures(report["tasks"]["degree_34"], load_style("05_bcs70_cnn"))
    assert set(figs) == {"accumulation", "events_auc", "events_concordance_cases", "gaps_auc", "gaps_f1"}


def test_images_command_and_figure_on_the_fixture(data, tmp_path):
    """The average life image per task: one column per image sweep, thin cells null, drawable from the JSON (D28)."""
    root, _ = data
    script = ROOT / "src" / "data_analysis" / "05_bcs70_cnn.py"
    done = subprocess.run([sys.executable, str(script), "images", "--profile", "smoke", "--data-root", str(root),
                           "--report-dir", str(tmp_path), "--tasks", "obese_46", "degree_34"],
                          cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    report = json.loads(sorted(tmp_path.glob("05_bcs70_cnn_images_*.json"))[-1].read_text())
    assert "error" not in report, report.get("error")
    from utils.data_analysis_04_hrs_chronic_cnn import average_image_figure
    from utils.shared_style import load_style

    style = load_style("05_bcs70_cnn")
    for name in ("obese_46", "degree_34"):
        section = report["tasks"][name]
        sweeps = section["dataset"]["image_sweeps"]
        images = section["images"]
        cases = np.array(images["cases"], dtype=float)
        assert cases.shape == (len(section["channel_names"]), len(sweeps))
        share = np.array(images["observed_share"], dtype=float)
        assert np.nanmax(share) <= 1.0
        both = np.isfinite(cases) & np.isfinite(np.array(images["controls"], dtype=float))
        assert np.allclose(np.array(images["difference"], dtype=float)[both],
                           (cases - np.array(images["controls"], dtype=float))[both])
        fig = average_image_figure(section, section["channel_names"], style, section["channel_domains"])
        assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == [str(a) for a in sweeps]
        fig.savefig(tmp_path / f"{name}.png")


def test_pooling_profile_runs_on_the_fixture_with_the_sweep_ages(data, tmp_path):
    """D57 on BCS70: every pooling arm, the age term on the sweeps' true ages, end to end."""
    import importlib.util

    root, d = data
    spec = importlib.util.spec_from_file_location("a05", ROOT / "src" / "data_analysis" / "05_bcs70_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("pooling")
    smoke = module.load_config("smoke")
    assert {"cnn", "cnn_masked", "cnn_age", "cnn_masked_age", "cnn_attention", "cnn_attention_age",
            "records"} == set(config["networks"])
    for name, arm in config["networks"].items():
        kind = "rnn" if name == "records" else "cnn"
        own = {k: arm["architecture"][k] for k in ("pooling", "age", "type") if k in arm["architecture"]}
        arm["architecture"] = {**smoke["networks"][kind]["architecture"], **own}
        arm["grid"] = smoke["networks"][kind]["grid"]
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "training", "attribution", "device")})
    config["tasks"] = ["degree_34"]
    args = type("Args", (), {"data_root": root, "report_dir": tmp_path, "debug": True, "tasks": None})()
    module.run(args, config)
    report = json.loads(sorted(tmp_path.glob("05_bcs70_cnn_run_*.json"))[-1].read_text())
    assert "error" not in report, report.get("error")
    section = report["tasks"]["degree_34"]
    assert set(section["metrics_mean"]) == set(config["networks"])

    # the age term reads the sweep ages, not equal steps
    from utils.data_analysis_04_hrs_chronic_cnn import _train, fit_scaler
    import utils.data_analysis_04_hrs_chronic_cnn as cnn_module

    seen = {}
    original = cnn_module.fit_classifier

    def spy(train, val, network, architecture, *rest):
        seen["times"] = architecture.get("times")
        return original(train, val, network, architecture, *rest)

    cnn_module.fit_classifier = spy
    try:
        rows = np.arange(d.n)
        _train(d, rows[: d.n // 2], rows[d.n // 2:], fit_scaler(d, rows), "cnn_age",
               {k: v[0] for k, v in smoke["networks"]["cnn"]["grid"].items()}, config, 0)
    finally:
        cnn_module.fit_classifier = original
    assert seen["times"] == [float(a) for a in d.bin_ages]
