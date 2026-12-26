"""The cluster conductor (launch/, D60): login-node checks, worker sizing, and workers sharing one run's cells."""

from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "launch"))

import bootstrap  # noqa: E402
import experiment  # noqa: E402

PYTHON = sys.executable
RERUN = ROOT / "src" / "data_analysis" / "06_rerun.py"
FIXTURE = ROOT / "tests" / "fixtures" / "randhrs_fixture.dta"


def _launch(*args, env=None):
    return subprocess.run([PYTHON, str(ROOT / "launch" / "experiment.py"), *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, env={**os.environ, **(env or {})})


NEW = ("slurm", "--account", "acct", "--partition", "p", "--time", "01:00:00", "--nodes", "1")


def test_a_dry_run_prints_the_launch_and_touches_nothing(tmp_path):
    result = _launch(*NEW, "--cohort", "hrs", "--dry-run", env={"PSEUDO_IMAGE_DATA": str(tmp_path)})
    assert result.returncode == 0, result.stderr
    body = json.loads(result.stdout)
    output = Path(body["launch"]["output"])
    assert output.parent == tmp_path / "analysis" / "rerun" and output.name.startswith("hrs_rerun_development-")
    assert body["launch"]["cluster"]["memory"] == "4G" and body["launch"]["rerun"]["stage"] == "development"
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("extra,message", [
    (("--cohort", "hrs", "--stage", "lockbox"), "frozen-hash"),
    (("--cohort", "hrs", "--stage", "lockbox", "--frozen-hash", "abc"), "frozen-hash"),
    (("--cohort", "hrs", "--frozen-hash", "0" * 64), "lockbox stage"),
    (("--cohort", "hrs", "--stage", "lockbox", "--frozen-hash", "0" * 64, "--max-cells", "2"), "once"),
    (("--nodes", "1"), "--cohort"),
    (("--cohort", "hrs", "--stage", "secondary", "--part", "statics"), "frozen-hash"),  # D61
    (("--cohort", "hrs", "--stage", "secondary", "--frozen-hash", "0" * 64), "--part"),
    (("--cohort", "hrs", "--part", "statics"), "secondary stage"),
])
def test_the_login_node_refuses_a_bad_launch(extra, message, tmp_path):
    result = _launch(*NEW, *extra, "--dry-run", env={"PSEUDO_IMAGE_DATA": str(tmp_path)})
    assert result.returncode == 2 and message in result.stderr


def test_a_resume_takes_no_design_or_resources():
    result = _launch("slurm", "--account", "acct", "--resume", "/somewhere", "--nodes", "2")
    assert result.returncode == 2 and "--resume" in result.stderr


def test_the_lockbox_needs_a_finalized_development_run_with_that_hash(tmp_path):
    run = tmp_path / "hrs_rerun_development-abc"
    run.mkdir()
    (run / "finalized.json").write_text(json.dumps({"config_hash": "f" * 64}))
    assert experiment.development_hashes(tmp_path, "hrs", "rerun") == {"f" * 64}
    assert experiment.development_hashes(tmp_path, "bcs70", "rerun") == set()


def test_one_worker_per_physical_core_as_memory_allows():
    spec = {"output": "/run", "cluster": {"partition": "long", "memory": "4G", "nodes": 2, "time_limit": "1-00:00:00",
                                          "account": "acct", "qos": None, "constraint": "skl-compat"},
            "bootstrap": {"python_module": "Python/3.11"}, "rerun": {"max_cells": None}}
    nodes = [{"cpu": "64", "mem": "512000", "threads": "2"}, {"cpu": "48", "mem": "96000", "threads": "2"}]
    args = bootstrap.worker_arguments(spec, "/env/bin/python", geometry=lambda partition: nodes)
    assert "--ntasks-per-node=23" in args  # 96000 MB / 4096 MB = 23 < 24 physical cores
    assert "--cpus-per-task=2" in args and "--constraint=skl-compat" in args and args[-1] == ""
    timing = {**spec, "rerun": {"max_cells": 6}}  # 6 cells over 2 nodes: 3 workers a node, not 23
    args = bootstrap.worker_arguments(timing, "/env/bin/python", geometry=lambda partition: nodes)
    assert "--ntasks-per-node=3" in args and f"--mem={3 * 4096}M" in args and args[-1] == "6"


def _claims(path, n, out):
    rerun = _rerun_module()
    out.put([rerun.claim(Path(path)) for _ in range(n)])


def _rerun_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rerun06", RERUN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_claim_counter_hands_each_position_out_once(tmp_path):
    counter = tmp_path / "claims"
    counter.write_bytes(bytes(8))
    queue = multiprocessing.get_context("spawn").Queue()
    workers = [multiprocessing.get_context("spawn").Process(target=_claims, args=(counter, 25, queue)) for _ in range(4)]
    for w in workers:
        w.start()
    got = [v for _ in workers for v in queue.get(timeout=120)]
    for w in workers:
        w.join()
    assert sorted(got) == list(range(100))


def _run(*args, env=None):
    return subprocess.run([PYTHON, str(RERUN), *map(str, args)], cwd=ROOT, capture_output=True, text=True,
                          env={**os.environ, **(env or {})})


def test_two_workers_share_a_run_and_it_finalizes(tmp_path):
    run, reports = tmp_path / "run", tmp_path / "reports"
    assert _run("prepare", "--profile", "smoke", "--rand-file", FIXTURE, "--tasks", "death", "diabe", "--run-dir", run,
                "--report-dir", reports).returncode == 0
    plan = json.loads((run / "plan.json").read_text())
    assert all("n_train" in c for c in plan["cells"])
    timing = _run("attempt", "--run-dir", run, "--attempt", run / "attempt-1", "--max-cells", "1")
    assert json.loads(timing.stdout)["to_compute"] == 1
    assert _run("work", "--run-dir", run, "--attempt", run / "attempt-1").returncode == 0
    attempt = _run("attempt", "--run-dir", run, "--attempt", run / "attempt-2")
    assert json.loads(attempt.stdout) == {"attempt": str(run / "attempt-2"), "cells": 8, "done": 1, "to_compute": 7}
    repeats = [plan["cells"][i]["repeat"] for i in np.load(run / "attempt-2" / "order.npy")]
    assert repeats == sorted(repeats, key=lambda r: r != 0)  # the cells with maps (repeat 0) go first (Gate 2)
    workers = [subprocess.Popen([PYTHON, str(RERUN), "work", "--run-dir", str(run), "--attempt", str(run / "attempt-2")],
                                cwd=ROOT, env={**os.environ, "SLURM_PROCID": str(rank)},
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for rank in (0, 1)]
    logs = [w.communicate(timeout=600) for w in workers]
    assert all(w.returncode == 0 for w in workers), logs
    computed = [line for out, _ in logs for line in out.splitlines() if ": cell " in line and " done " in line]
    assert len(computed) == 7 and len({line.split("cell ")[1].split()[0] for line in computed}) == 7
    stages = [line for out, _ in logs for line in out.splitlines() if " search and fit " in line]
    assert len(stages) == 7 * 2  # smoke: cnn and rnn, one progress line each per cell
    assert "8 of 8 cells done; 0 failures" in _run("status", "--run-dir", run).stdout
    assert _run("finalize", "--run-dir", run, "--report-dir", reports).returncode == 0
    assert json.loads((run / "finalized.json").read_text())["config_hash"] == plan["config_hash"]


def test_a_worker_logs_where_a_cell_failed_and_goes_on(tmp_path):
    run = tmp_path / "run"
    assert _run("prepare", "--profile", "smoke", "--rand-file", FIXTURE, "--tasks", "death", "--run-dir", run,
                "--report-dir", tmp_path).returncode == 0
    (run / "datasets" / "death.pkl").write_bytes(b"not a pickle")
    _run("attempt", "--run-dir", run, "--attempt", run / "attempt-1")
    result = _run("work", "--run-dir", run, "--attempt", run / "attempt-1")
    assert result.returncode == 0 and result.stdout.count("FAILED") == 4
    failures = [json.loads(line) for line in (run / "attempt-1" / "failures-r00000.jsonl").read_text().splitlines()]
    assert len(failures) == 4 and set(failures[0]) == {"index", "rank", "type", "file", "line", "function"}
    assert _run("finalize", "--run-dir", run, "--report-dir", tmp_path).returncode != 0
    assert not (run / "finalized.json").exists()


def test_the_secondary_stage_reads_the_frozen_recipe_of_that_development_run(tmp_path):
    """D61: a secondary run's prepare gets the finalized development run's config.json for its hash."""
    run = tmp_path / "hrs_rerun_development-abc"
    run.mkdir()
    (run / "finalized.json").write_text(json.dumps({"config_hash": "f" * 64}))
    spec = {"output": str(tmp_path / "hrs_rerun_secondary_statics-xyz"),
            "rerun": {"cohort": "hrs", "profile": "rerun", "stage": "secondary", "tasks": None, "frozen_hash": "f" * 64,
                      "part": "statics", "rand_file": None, "data_root": None}}
    args = [str(a) for a in experiment.rerun_arguments(spec, "prepare")]
    assert args[args.index("--part") + 1] == "statics"
    assert args[args.index("--frozen-config") + 1] == str(run / "config.json")
    dry = _launch(*NEW, "--cohort", "hrs", "--stage", "secondary", "--part", "statics", "--frozen-hash", "f" * 64,
                  "--dry-run", env={"PSEUDO_IMAGE_DATA": str(tmp_path)})
    assert dry.returncode == 0, dry.stderr
    assert Path(json.loads(dry.stdout)["launch"]["output"]).name.startswith("hrs_rerun_secondary_statics-")


@pytest.mark.parametrize("extra,message", [
    (("--cohort", "hrs", "--stage", "secondary", "--part", "statics", "--frozen-hash", "f" * 64, "--base-run", "/b"),
     "after statics"),
    (("--cohort", "hrs", "--base-run", "/b"), "after statics"),
])
def test_the_login_node_refuses_base_run_on_statics_or_outside_the_secondary_stage(extra, message, tmp_path):
    result = _launch(*NEW, *extra, "--dry-run", env={"PSEUDO_IMAGE_DATA": str(tmp_path)})
    assert result.returncode == 2 and message in result.stderr


def test_a_resume_refuses_base_run():
    result = _launch("slurm", "--account", "acct", "--resume", "/somewhere", "--base-run", "/b")
    assert result.returncode == 2 and "--base-run" in result.stderr


def test_the_base_run_must_be_a_finalized_statics_run_of_the_same_recipe(tmp_path):
    base = tmp_path / "hrs_rerun_secondary_statics-abc"
    base.mkdir()
    plan = {"cohort": "hrs", "stage": "secondary", "part": "statics", "frozen_recipe_hash": "f" * 64}
    (base / "plan.json").write_text(json.dumps(plan))
    rerun = {"cohort": "hrs", "frozen_hash": "f" * 64, "base_run": str(base)}
    with pytest.raises(ValueError, match="not a finalized run"):
        bootstrap.check_base_run(rerun)
    (base / "finalized.json").write_text("{}")
    bootstrap.check_base_run(rerun)  # finalized, statics, the same recipe
    for key, value in (("cohort", "bcs70"), ("part", "time_order"), ("frozen_hash", "0" * 64)):
        bad = {**rerun, key: value} if key != "part" else rerun
        if key == "part":
            (base / "plan.json").write_text(json.dumps({**plan, "part": value}))
        with pytest.raises(ValueError, match="statics run of this cohort"):
            bootstrap.check_base_run(bad)
        (base / "plan.json").write_text(json.dumps(plan))


def test_a_later_part_passes_its_base_run_to_prepare(tmp_path):
    run = tmp_path / "hrs_rerun_development-abc"
    run.mkdir()
    (run / "finalized.json").write_text(json.dumps({"config_hash": "f" * 64}))
    spec = {"output": str(tmp_path / "hrs_rerun_secondary_time_order-xyz"),
            "rerun": {"cohort": "hrs", "profile": "rerun", "stage": "secondary", "tasks": None, "frozen_hash": "f" * 64,
                      "part": "time_order", "rand_file": None, "data_root": None, "base_run": "/runs/statics"}}
    args = [str(a) for a in experiment.rerun_arguments(spec, "prepare")]
    assert args[args.index("--base-run") + 1] == "/runs/statics"
    dry = _launch(*NEW, "--cohort", "hrs", "--stage", "secondary", "--part", "time_order", "--frozen-hash", "f" * 64,
                  "--base-run", str(tmp_path / "statics"), "--dry-run", env={"PSEUDO_IMAGE_DATA": str(tmp_path)})
    assert dry.returncode == 0, dry.stderr
    assert json.loads(dry.stdout)["launch"]["rerun"]["base_run"] == str((tmp_path / "statics").resolve())
