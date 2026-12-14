"""D60 runtime: a fixed thread count every fit obeys, deterministic torch, and the data folder outside the checkout."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from utils import shared_paths as P
from utils.shared_runtime import THREADS_ENV, configure_torch, n_threads, resolved

ROOT = Path(__file__).resolve().parents[1]


def test_the_environment_sets_the_thread_count_and_reports_see_it(monkeypatch) -> None:
    monkeypatch.delenv(THREADS_ENV, raising=False)
    assert n_threads({}) == 1 and n_threads({"threads": 3}) == 3
    monkeypatch.setenv(THREADS_ENV, "2")
    assert n_threads({"threads": 3}) == 2 and resolved({"threads": 3})["threads"] == 2
    monkeypatch.setenv(THREADS_ENV, "0")
    with pytest.raises(ValueError):
        n_threads({})


def test_torch_runs_on_the_count_with_deterministic_kernels(monkeypatch) -> None:
    import torch

    monkeypatch.delenv(THREADS_ENV, raising=False)
    before = torch.get_num_threads()
    try:
        configure_torch({"threads": 1})
        assert torch.get_num_threads() == 1 and torch.are_deterministic_algorithms_enabled()
    finally:
        torch.set_num_threads(before)


def test_both_analyses_default_to_cpu_and_one_deterministic_thread(monkeypatch) -> None:
    monkeypatch.delenv(THREADS_ENV, raising=False)
    for script in ("04_hrs_chronic_cnn.py", "05_bcs70_cnn.py"):
        spec = importlib.util.spec_from_file_location(script[:-3], ROOT / "src" / "data_analysis" / script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for profile in ("full", "smoke"):
            config = module.load_config(profile)
            assert config["device"] == "cpu" and config["threads"] == 1, (script, profile)
            assert config["benchmarks"]["lightgbm"]["fixed"]["deterministic"] is True, (script, profile)


def test_the_data_folder_follows_the_environment_then_the_sibling_folder(tmp_path) -> None:
    probe = "from utils import shared_paths as P; print(P.DATA_DIR)"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), P.DATA_ENV: str(tmp_path)}
    named = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=True)
    assert Path(named.stdout.strip()) == tmp_path.resolve()
    env.pop(P.DATA_ENV)
    default = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=True)
    expected = P.SIBLING_DATA_DIR if P.SIBLING_DATA_DIR.is_dir() else P.PROJECT_ROOT / "data"
    assert Path(default.stdout.strip()) == expected
