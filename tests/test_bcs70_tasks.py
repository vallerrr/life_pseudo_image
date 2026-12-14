"""BCS70 tasks and the analysis-05 entry point on the synthetic fixture (D49)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fixtures import bcs70_fixture as fx
from utils.shared_bcs70_tasks import TASKS, build_task_dataset, image_rows, image_sweeps, labels
from utils.shared_bcs70_variables import IMAGE_ROWS, SWEEP_AGES, SWEEP_OF_AGE, build_table

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    root = tmp_path_factory.mktemp("bcs70_tasks")
    fx.write_fixture(root)
    return root, build_table(root)


@pytest.mark.parametrize("name", list(TASKS))
def test_the_image_ends_before_the_label(written, name):
    _, table = written
    task = TASKS[name]
    data = build_task_dataset(table, task)
    assert max(image_sweeps(task)) < task.label_age
    assert data.X.shape[1:] == (len(image_rows(task)), len(image_sweeps(task)))
    assert list(data.bin_ages) == image_sweeps(task)
    assert set(np.unique(data.y)) <= {0, 1}
    assert data.n == data.report["n_kept"] == data.report["cases"] + data.report["controls"]
    assert np.array_equal(data.M, np.isfinite(data.X))
    assert data.M.any(axis=(1, 2)).all()
    # Delta counts sweeps since the row was last seen, 0 where seen.
    assert (data.Delta[data.M] == 0).all()


def test_everyone_kept_took_part_in_the_label_sweep_alive(written):
    _, table = written
    task = TASKS["obese_46"]
    data = build_task_dataset(table, task)
    kept = data.household  # person index
    assert table.present[kept, SWEEP_OF_AGE[46]].all()
    assert not table.dead_by[kept, SWEEP_OF_AGE[46]].any()
    assert np.array_equal(data.y, table.outcomes["obese_46"].to_numpy()[kept].astype(int))


def test_new_malaise_excludes_cases_at_46(written):
    _, table = written
    data = build_task_dataset(table, TASKS["malaise_new_51"])
    at46 = table.outcomes["malaise_case_46"].to_numpy()[data.household]
    assert (at46 == 0).all()
    assert data.report["excluded"]["already malaise_case_46"] > 0


def test_degree_sees_childhood_only(written):
    _, table = written
    data = build_task_dataset(table, TASKS["degree_34"])
    assert list(data.bin_ages) == [0, 5, 10, 16]
    assert "paid_work" not in data.channel_names and "qualification" not in data.channel_names


def test_degree_gets_childhood_windows_in_the_life_course_benchmark(written):
    """D60: the default windows leave degree_34 (image 0-16) one window; its own split childhood into three."""
    import importlib.util

    from utils.data_analysis_04_hrs_chronic_cnn_benchmarks import window_features

    spec = importlib.util.spec_from_file_location("bcs70_cnn", ROOT / "src" / "data_analysis" / "05_bcs70_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    windows = module.load_config("full")["benchmarks"]["windows_by_task"]["degree_34"]
    _, table = written
    data = build_task_dataset(table, TASKS["degree_34"])
    rows = np.arange(data.n)
    n_rows, n_static = data.X.shape[1], window_features(data, rows, []).shape[1]
    assert window_features(data, rows, windows).shape[1] == 3 * n_rows + n_static


def test_row_labels_read_the_label_sweep(written):
    _, table = written
    y = labels(table, TASKS["not_working_51"])
    work = table.rows[:, IMAGE_ROWS.index("paid_work"), SWEEP_AGES.index(51)]
    seen = np.isfinite(work)
    assert np.array_equal(y[seen], 1 - work[seen]) and np.isnan(y[~seen]).all()


def test_entry_point_on_the_fixture(written, tmp_path):
    root, _ = written
    script = ROOT / "src" / "data_analysis" / "05_bcs70_cnn.py"
    for command in ("schema", "counts", "run"):
        extra = ["--tasks", "degree_34"] if command == "run" else []
        done = subprocess.run([sys.executable, str(script), command, "--profile", "smoke", "--data-root", str(root),
                               "--report-dir", str(tmp_path), *extra], cwd=ROOT, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
        report = json.loads(sorted(tmp_path.glob(f"05_bcs70_cnn_{command}_*.json"))[-1].read_text())
        assert "error" not in report, report.get("error")
    assert "auc" in report["tasks"]["degree_34"]["metrics_mean"]["cnn"]
