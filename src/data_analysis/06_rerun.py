"""Analysis 06 - the D60 rerun: per task, a household lockbox and 5 folds x 10 repeats, one cell at a time.

The HRS and BCS70 models of analyses 04 and 05 (``run_fold``), on D60's design (``shared_design``), split into cells
a cluster worker computes on its own. Every per-person file stays in the run directory under the blind data folder;
only ``finalize`` writes a report, and that report is aggregate (D22).

Commands, in order:
    prepare    build each task's dataset once; write the frozen config, its hash and the plan of cells
    cell       compute cells by index (or every pending one): metrics per model, P(case) and map totals per cell
    status     how many cells are done
    finalize   every cell present -> one report: rows per cell x model, means, gaps with intervals, maps
    verdict    D60's win / tie / inconclusive from lockbox reports (reads reports only)

Development first; the lockbox only with the frozen recipe's hash, which ``prepare`` printed for development::

    python src/data_analysis/06_rerun.py prepare --cohort hrs --profile rerun
    python src/data_analysis/06_rerun.py cell --cohort hrs --profile rerun --all        # or --index 0 1 2 ... (workers)
    python src/data_analysis/06_rerun.py finalize --cohort hrs --profile rerun
    python src/data_analysis/06_rerun.py prepare --cohort hrs --profile rerun --stage lockbox --frozen-hash <hash>
    python src/data_analysis/06_rerun.py cell --cohort hrs --profile rerun --stage lockbox --all
    python src/data_analysis/06_rerun.py finalize --cohort hrs --profile rerun --stage lockbox
    python src/data_analysis/06_rerun.py verdict --report <hrs lockbox report> <bcs70 lockbox report>

On the fixtures: ``--profile smoke --rand-file tests/fixtures/randhrs_fixture.dta`` (HRS) or
``--cohort bcs70 --profile smoke --data-root tests/fixtures/bcs70_fixture``, with ``--run-dir`` in a scratch folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

# --- bootstrap (conventions §2) -------------------------------------------
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "utils").is_dir())
sys.path.insert(0, str(ROOT / "src"))
from utils import shared_paths as P  # noqa: E402

P.bootstrap()

import argparse  # noqa: E402
import csv  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import pickle  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from functools import lru_cache  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from utils.data_analysis_04_hrs_chronic_cnn import MapTotals, members_mean, run_fold  # noqa: E402
from utils.data_analysis_04_hrs_chronic_cnn_benchmarks import BENCHMARKS  # noqa: E402
from utils.shared_design import (DEVELOPMENT, LOCKBOX, Cell, Design, config_hash, design_section,  # noqa: E402
                                 development_cells, lockbox_cells, lockbox_split, require_frozen, task_key)
from utils.shared_reproducibility import git_hash  # noqa: E402
from utils.shared_rerun import (COMPARATORS, GAP_METRICS, PRIMARY, add_holm, corrected_t, overall,  # noqa: E402
                                seed_mean_gaps, verdict)
from utils.shared_runtime import n_threads  # noqa: E402
from utils.shared_secure_report import SecureReport, error_location, guarded  # noqa: E402

NOTEBOOK = "06_rerun"
SCRIPTS = {"hrs": "04_hrs_chronic_cnn.py", "bcs70": "05_bcs70_cnn.py"}
N_BOOT = 2000


@lru_cache(maxsize=None)
def cohort_script(cohort: str):
    """Analysis 04 or 05 as a module: its ``load_config``, dataset builder and ``dataset_section``."""
    spec = importlib.util.spec_from_file_location(f"rerun_{cohort}", P.SRC_DIR / "data_analysis" / SCRIPTS[cohort])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def default_run_dir(cohort: str, profile: str, stage: str) -> Path:
    return P.ANALYSIS_DATA_DIR / "rerun" / f"{cohort}_{profile}_{stage}"


def _atomic_write(path: Path, write) -> None:
    """Write through a temporary file in the same folder, then rename: a reader sees all of it or none."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as handle:
        write(handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _write_json(path: Path, body: Any) -> None:
    _atomic_write(path, lambda h: h.write(json.dumps(body, indent=1, default=_jsonable).encode()))


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON: {type(value).__name__}")


# --- prepare ---------------------------------------------------------------------------------
def build_datasets(cohort: str, config: dict[str, Any], args) -> dict[str, Any]:
    """task name -> ChronicDataset, built as analysis 04 / 05 build them."""
    script = cohort_script(cohort)
    if cohort == "hrs":
        from utils.shared_hrs_chronic import chronic_columns
        from utils.shared_hrs_ingest import read_rand
        conditions = args.tasks or config["conditions"]
        frame = read_rand(args.rand_file, columns=chronic_columns(conditions, config["channel_set"]))
        return {c: script.build_dataset(frame, c, config, config["status_bin"]) for c in conditions}
    from utils.shared_bcs70_tasks import TASKS, build_task_dataset
    from utils.shared_bcs70_variables import build_table
    table = build_table(args.data_root)
    return {t: build_task_dataset(table, TASKS[t], tuple(config["static_set"])) for t in args.tasks or config["tasks"]}


def _data_file(cohort: str, args) -> Path:
    if cohort == "hrs":
        return Path(args.rand_file)
    from utils.shared_bcs70_variables import FILES
    return FILES["response"].path(args.data_root)


def plan_cells(data, design: Design, stage: str) -> list[Cell]:
    task = task_key(data.condition, data.status_bin)
    cells = development_cells if stage == DEVELOPMENT else lockbox_cells
    return list(cells(data.y, data.household, task, design))


def prepare(args, config: dict[str, Any]) -> None:
    """Build and store each task's dataset and the plan; the report holds each task's counts and the split's."""
    run_dir = args.run_dir
    if args.tasks:  # the subset is part of the recipe: a subset run's hash never opens the whole profile's lockbox
        config = {**config, ("conditions" if args.cohort == "hrs" else "tasks"): list(args.tasks)}
    frozen = config_hash(config)
    if args.stage == LOCKBOX:
        require_frozen(config, args.frozen_hash)
    if (run_dir / "plan.json").exists():
        plan = json.loads((run_dir / "plan.json").read_text())
        if plan["config_hash"] != frozen:
            raise SystemExit(f"{run_dir} was prepared with config {plan['config_hash'][:12]}, not {frozen[:12]}: "
                             "use another --run-dir")
        if any((run_dir / "cells").rglob("*.json")):
            raise SystemExit(f"{run_dir} already has computed cells; a new plan would renumber them: use another --run-dir")
    report = SecureReport(f"{NOTEBOOK}_{args.cohort}_prepare_{args.stage}", source=args.cohort, out_dir=args.report_dir,
                          data_file=_data_file(args.cohort, args))
    report.add("config_hash", frozen)
    report.add("config", config)
    with guarded(report, debug=args.debug):
        _prepare(args, config, frozen, report)


def _prepare(args, config: dict[str, Any], frozen: str, report: SecureReport) -> None:
    run_dir = args.run_dir
    design = Design.from_config(config)
    datasets = build_datasets(args.cohort, config, args)
    script = cohort_script(args.cohort)
    cells = []
    for name, data in datasets.items():
        _atomic_write(run_dir / "datasets" / f"{name}.pkl", lambda h, d=data: pickle.dump(d, h, protocol=5))
        task = task_key(data.condition, data.status_bin)
        report.add(f"tasks/{name}/dataset", script.dataset_section(report, data.report))
        report.add(f"tasks/{name}/design", design_section(data.y, data.household, task, design, report))
        for cell in plan_cells(data, design, args.stage):
            cells.append({"task": name, "stage": cell.stage, "repeat": cell.repeat, "fold": cell.fold, "seed": cell.seed,
                          "n_train": int(len(cell.train))})
    report.add("cells", len(cells))
    from utils.shared_secure_report import data_file_stamp
    _write_json(run_dir / "config.json", config)
    _write_json(run_dir / "plan.json", {
        "cohort": args.cohort, "profile": config["profile"], "stage": args.stage, "config_hash": frozen,
        "design": design.__dict__, "tasks": list(datasets), "cells": cells, "git_hash": git_hash(),
        "data_file": data_file_stamp(_data_file(args.cohort, args)), "prepared": datetime.now().isoformat(timespec="seconds"),
    })
    print(f"{len(cells)} cells over {len(datasets)} tasks in {P.relative(run_dir)}")
    print(f"config hash (write it down before the lockbox; --frozen-hash): {frozen}")


# --- cell ------------------------------------------------------------------------------------
def load_plan(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    plan = json.loads((run_dir / "plan.json").read_text())
    config = json.loads((run_dir / "config.json").read_text())
    if config_hash(config) != plan["config_hash"]:
        raise SystemExit("config.json does not match the plan's hash: the run directory was edited")
    if plan["stage"] == LOCKBOX:
        require_frozen(config, plan["config_hash"])
    if n_threads(config) != config["threads"]:  # PSEUDO_IMAGE_THREADS wins over the config: it must agree
        raise SystemExit(f"{n_threads(config)} threads in force, but the plan was prepared with {config['threads']} "
                         "(LightGBM's results depend on it): set PSEUDO_IMAGE_THREADS to match")
    return plan, config


@lru_cache(maxsize=4)
def load_dataset(run_dir: Path, task: str):
    with open(run_dir / "datasets" / f"{task}.pkl", "rb") as handle:
        return pickle.load(handle)


def cell_paths(run_dir: Path, entry: dict[str, Any]) -> tuple[Path, Path]:
    stem = run_dir / "cells" / entry["task"] / f"{entry['stage']}_r{entry['repeat']:02d}_f{entry['fold']}"
    return stem.with_suffix(".json"), stem.with_suffix(".npz")


def done(run_dir: Path, plan: dict[str, Any]) -> list[bool]:
    return [cell_paths(run_dir, e)[0].exists() for e in plan["cells"]]


def find_cell(data, design: Design, entry: dict[str, Any]) -> Cell:
    for cell in plan_cells(data, design, entry["stage"]):
        if (cell.repeat, cell.fold) == (entry["repeat"], entry["fold"]):
            if cell.seed != entry["seed"]:
                raise SystemExit(f"cell {entry} draws seed {cell.seed}, not the plan's: the design changed")
            return cell
    raise SystemExit(f"cell {entry} is not in the design")


def maps_on(entry: dict[str, Any], config: dict[str, Any]) -> bool:
    """Whether a cell computes maps and their controls: every lockbox seed, and the development repeats below
    ``attribution.development_repeats`` (Gate 2: repeat 0 only)."""
    return entry["stage"] == LOCKBOX or entry["repeat"] < config["attribution"].get("development_repeats", float("inf"))


def compute_cell(run_dir: Path, plan: dict[str, Any], config: dict[str, Any], index: int, prefix: str = "") -> bool:
    """Compute cell ``index`` of the plan unless it is done; True if it was computed now. Each stage's end is
    printed as it happens (``prefix``, then the cell, the stage and its seconds), so a long cell shows progress."""
    entry = plan["cells"][index]
    record_path, arrays_path = cell_paths(run_dir, entry)
    if record_path.exists():
        return False
    start = time.perf_counter()
    data = load_dataset(run_dir, entry["task"])
    cell = find_cell(data, Design(**plan["design"]), entry)
    maps, predictions = MapTotals.empty(), {}
    # The label-shuffle control refits every network, so it runs in the first repeat (or lockbox seed) only, on the
    # folds `sanity.label_random_folds` lists. Maps and their controls: every lockbox seed, and the development repeats
    # below `attribution.development_repeats` (Gate 2: repeat 0 only).
    fold = cell.fold if cell.repeat == 0 else -1
    result = run_fold(data, fold, cell.train, cell.test, config, maps, seed=cell.seed, predictions_out=predictions,
                      explain_maps=maps_on(entry, config),
                      progress=lambda stage, seconds: print(f"{prefix}cell {index} {stage} {seconds:.0f} s", flush=True))
    names = sorted(maps.sums)
    arrays = {"test": cell.test.astype(np.int64), "models": np.array(sorted(predictions)),
              **{f"p/{m}": predictions[m].astype(np.float64) for m in predictions},
              "map_names": np.array(names), **{f"sum/{n}": maps.sums[n] for n in names},
              **{f"count/{n}": maps.counts[n] for n in names}}
    _atomic_write(arrays_path, lambda h: np.savez_compressed(h, **arrays))
    _write_json(record_path, {  # written last: its presence marks the cell done
        **entry, "index": index, "config_hash": plan["config_hash"], "git_hash": git_hash(), "host": platform.node(),
        "threads": n_threads(config), "torch": torch.__version__, "n_train": int(len(cell.train)),
        "n_test": int(len(cell.test)), "test_cases": int(data.y[cell.test].sum()), "result": result,
        "seconds": time.perf_counter() - start, "finished": datetime.now().isoformat(timespec="seconds"),
    })
    return True


def cell(args, config: dict[str, Any]) -> None:
    """Compute the cells asked for. A failure prints where it happened, never its message (D22), and exits 1."""
    del config  # the run directory's frozen config is the one fitted
    plan, frozen = load_plan(args.run_dir)
    indices = range(len(plan["cells"])) if args.all else args.index
    for index in indices:
        start = time.perf_counter()
        try:
            computed = compute_cell(args.run_dir, plan, frozen, index)
        except Exception as error:  # noqa: BLE001 -- a message or traceback can carry a person's values
            if args.debug:
                raise
            where = error_location(error)
            print(f"cell {index} FAILED: {where['type']} at {where['file']}:{where['line']} ({where['function']})",
                  flush=True)
            sys.exit(1)
        if computed:
            e = plan["cells"][index]
            print(f"cell {index}: {e['task']} {e['stage']} r{e['repeat']} f{e['fold']}, "
                  f"{time.perf_counter() - start:.0f} s", flush=True)


def status(args, config: dict[str, Any]) -> None:
    del config
    plan, _ = load_plan(args.run_dir)
    failures = sum(1 for path in args.run_dir.glob("attempt-*/failures-r*.jsonl") for _ in open(path))
    print(f"{sum(done(args.run_dir, plan))} of {len(plan['cells'])} cells done; {failures} failures logged")


# --- cluster workers (launch/, D60): a shared counter over the cells still to do ---------------
def attempt(args, config: dict[str, Any]) -> None:
    """Start a worker allocation's attempt: the cells not done, the longest first (so they do not start last): those
    with maps (``maps_on``), then the largest training sets; at most ``--max-cells`` of them, and a claim counter
    at 0. A timing run of 6 cells of one task thus times the 5 cells with maps and one without."""
    del config
    plan, frozen = load_plan(args.run_dir)
    finished = done(args.run_dir, plan)
    order = sorted((i for i, f in enumerate(finished) if not f),
                   key=lambda i: (not maps_on(plan["cells"][i], frozen), -plan["cells"][i].get("n_train", 0), i))
    if args.max_cells is not None:
        order = order[: args.max_cells]
    directory = args.attempt
    directory.mkdir(parents=True)
    np.save(directory / "order.npy", np.asarray(order, dtype=np.int64))
    (directory / "claims").write_bytes(bytes(8))
    print(json.dumps({"attempt": str(directory), "cells": len(plan["cells"]), "done": sum(finished),
                      "to_compute": len(order)}), flush=True)


def claim(path: Path) -> int:
    """The next position of the shared counter, under a POSIX record lock (cross-node on GPFS and Lustre)."""
    import fcntl

    with open(path, "r+b") as handle:
        fcntl.lockf(handle.fileno(), fcntl.LOCK_EX)
        try:
            value = int.from_bytes(handle.read(8), "little")
            handle.seek(0)
            handle.write((value + 1).to_bytes(8, "little"))
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.lockf(handle.fileno(), fcntl.LOCK_UN)
    return value


def work(args, config: dict[str, Any]) -> None:
    """One worker (``SLURM_PROCID`` is its rank): claim cells until the attempt's order runs out. A cell that fails
    is logged by where it failed (never its message, D22) and left undone, so a resumed run computes it again."""
    del config
    plan, frozen = load_plan(args.run_dir)
    order = np.load(args.attempt / "order.npy")
    rank = int(os.environ.get("SLURM_PROCID", "0"))
    failures = args.attempt / f"failures-r{rank:05d}.jsonl"
    while (position := claim(args.attempt / "claims")) < len(order):
        index = int(order[position])
        start = time.perf_counter()
        try:
            compute_cell(args.run_dir, plan, frozen, index, prefix=f"rank {rank}: ")
        except Exception as error:  # noqa: BLE001 -- a message or traceback can carry a person's values
            if args.debug:
                raise
            with open(failures, "a") as handle:
                handle.write(json.dumps({"index": index, "rank": rank, **error_location(error)}) + "\n")
            print(f"rank {rank}: cell {index} FAILED", flush=True)
            continue
        print(f"rank {rank}: cell {index} done {time.perf_counter() - start:.0f} s", flush=True)


# --- finalize --------------------------------------------------------------------------------
def models_of(config: dict[str, Any]) -> list[str]:
    run_benchmarks = config.get("run_benchmarks", True)
    skipped = set(config.get("skip_benchmarks", ()))
    return [*(b for b in BENCHMARKS if b not in skipped and run_benchmarks),
            *(config.get("extra_benchmarks", ()) if run_benchmarks else ()), *config["networks"]]


def maps_section(report: SecureReport, cells: list[tuple[dict, dict]]) -> tuple[dict, dict]:
    """Maps summed over cells. A map cell is shown only where every repeat (or lockbox seed) alone had at least
    ``min_cell`` observers, so a person counted in several repeats never lifts a thin cell over suppression."""
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, np.ndarray] = {}
    per_repeat: dict[tuple[str, int], np.ndarray] = {}
    for record, arrays in cells:
        for name in arrays["map_names"]:
            sums[name] = sums.get(name, 0) + arrays[f"sum/{name}"]
            counts[name] = counts.get(name, 0) + arrays[f"count/{name}"]
            key = (name, record["repeat"])
            per_repeat[key] = per_repeat.get(key, 0) + arrays[f"count/{name}"]
    nested: dict[str, Any] = {}
    observers: dict[str, Any] = {}
    for name in sums:
        floor = np.min([c for (n, _), c in per_repeat.items() if n == name], axis=0)
        shown = np.where(floor >= report.min_cell, counts[name], 0)
        network, kind, group = name.split("/")
        nested.setdefault(network, {}).setdefault(kind, {})[group] = report.mean_map(sums[name], shown)
        if group == "all":
            observers[name] = [[report.count(v) for v in row] for row in floor]
    for kinds in nested.values():
        for groups in kinds.values():  # NaN (suppressed) stays null
            groups["difference"] = np.array(groups["cases"], dtype=float) - np.array(groups["controls"], dtype=float)
    return nested, observers


def guarded_metrics(node: Any, cases_reported: Any) -> Any:
    """``node`` without any ``prevalence`` when the case count beside it is suppressed (prevalence x n would undo it)."""
    if isinstance(cases_reported, int):
        return node
    if isinstance(node, dict):
        return {k: guarded_metrics(v, cases_reported) for k, v in node.items() if k != "prevalence"}
    if isinstance(node, list):
        return [guarded_metrics(v, cases_reported) for v in node]
    return node


def metric_rows(task: str, record: dict[str, Any], report: SecureReport) -> list[dict[str, Any]]:
    """One row per model: the cell's metrics (D60's 'recorded per fit')."""
    rows = []
    cases = report.count(record["test_cases"])
    for model, metrics in record["result"]["metrics"].items():
        rows.append({"task": task, "stage": record["stage"], "repeat": record["repeat"], "fold": record["fold"],
                     "model": model, "n_test": report.count(record["n_test"]), "test_cases": cases,
                     **guarded_metrics(metrics, cases)})
    return rows


def development_gaps(records: list[dict[str, Any]], models: list[str], networks: list[str]) -> dict[str, Any]:
    """Each network minus each comparator, per metric, over repeat x fold: Nadeau-Bengio intervals."""
    n_train = float(np.mean([r["n_train"] for r in records]))
    n_test = float(np.mean([r["n_test"] for r in records]))
    out: dict[str, Any] = {}
    for network in networks:
        for comparator in COMPARATORS:
            if comparator not in models:
                continue
            out[f"{network}-{comparator}"] = {
                metric: corrected_t(np.array([r["result"]["metrics"][network][metric]
                                              - r["result"]["metrics"][comparator][metric] for r in records]),
                                    n_train, n_test) for metric in GAP_METRICS}
    return out


def lockbox_section(data, cells: list[tuple[dict, dict]], models: list[str], networks: list[str],
                    design: Design) -> dict[str, Any]:
    """The lockbox: each network's gap to each comparator, the mean over seeds of each seed's gap, with a household
    bootstrap shared by every seed (Gate 2); secondary networks' p-values Holm-adjusted."""
    _, lockbox = lockbox_split(data.y, data.household, task_key(data.condition, data.status_bin), design)
    if any(not np.array_equal(arrays["test"], lockbox) for _, arrays in cells):
        raise ValueError("lockbox cells do not score the lockbox")
    ordered = sorted(cells, key=lambda c: c[0]["repeat"])
    predictions = {m: np.stack([arrays[f"p/{m}"] for _, arrays in ordered]) for m in models}
    pairs = [(n, c) for n in networks for c in COMPARATORS if c in predictions]
    gaps = seed_mean_gaps(data.y[lockbox], predictions, data.household[lockbox], pairs, GAP_METRICS, N_BOOT,
                          int(ordered[0][0]["seed"]))
    add_holm(gaps, networks)
    return {"seeds": len(cells), "gap": "mean over lockbox seeds of each seed's gap; households resampled once per "
                                        "draw for every seed (Gate 2)", "gaps": gaps}


def finalize(args, config: dict[str, Any]) -> None:
    del config
    plan, frozen = load_plan(args.run_dir)
    cohort, stage = plan["cohort"], plan["stage"]
    report = SecureReport(f"{NOTEBOOK}_{cohort}_{stage}", source=cohort, out_dir=args.report_dir)
    report.add("data_file", plan["data_file"])
    report.add("config", frozen)
    report.add("config_hash", plan["config_hash"])
    report.add("meta/stage", stage)
    report.add("meta/primary", PRIMARY)
    report.add("meta/comparators", list(COMPARATORS))
    models = models_of(frozen)
    report.add("meta/models", models)
    all_rows: list[dict[str, Any]] = []
    with guarded(report, debug=args.debug):
        missing = [i for i, e in enumerate(plan["cells"]) if not cell_paths(args.run_dir, e)[0].exists()]
        if missing:
            raise RuntimeError(f"{len(missing)} cells not done (first: {missing[0]}); finalize needs every cell")
        script = cohort_script(cohort)
        design = Design(**plan["design"])
        meta = {"git_hashes": set(), "hosts": set(), "threads": set(), "seconds": 0.0}
        verdict_input: dict[str, dict[str, dict[str, Any]]] = {}
        for task in plan["tasks"]:
            data = load_dataset(args.run_dir, task)
            section = f"tasks/{task}"
            entries = [e for e in plan["cells"] if e["task"] == task]
            cells = []
            for entry in entries:
                record_path, arrays_path = cell_paths(args.run_dir, entry)
                record = json.loads(record_path.read_text())
                if record["config_hash"] != plan["config_hash"]:
                    raise RuntimeError(f"cell {record['index']} was fitted with another config")
                with np.load(arrays_path) as arrays:
                    cells.append((record, {k: arrays[k] for k in arrays.files}))
                meta["git_hashes"].add(record["git_hash"])
                meta["hosts"].add(record["host"])
                meta["threads"].add(record["threads"])
                meta["seconds"] += record["seconds"]
            records = [r for r, _ in cells]
            if stage == DEVELOPMENT:  # each repeat's folds cover the development people once
                development, _ = lockbox_split(data.y, data.household, task_key(data.condition, data.status_bin), design)
                for r in sorted({rec["repeat"] for rec in records}):
                    tested = np.sort(np.concatenate([a["test"] for rec, a in cells if rec["repeat"] == r]))
                    if not np.array_equal(tested, development):
                        raise RuntimeError(f"repeat {r} of {task} does not cover the development people once")
            report.add(f"{section}/dataset", script.dataset_section(report, data.report))
            split = design_section(data.y, data.household, task_key(data.condition, data.status_bin), design, report)
            report.add(f"{section}/design", split)
            shown = split[stage]["cases"]  # the stage's tested people: development, or the lockbox
            report.add(f"{section}/channel_names", list(data.channel_names))
            report.add(f"{section}/static_names", list(data.static_names))
            rows = [row for rec in records for row in metric_rows(task, rec, report)]
            all_rows.extend(rows)
            per_cell = []
            for rec in records:
                cases = report.count(rec["test_cases"])
                result = guarded_metrics(dict(rec["result"]), cases)
                result.update({"repeat": rec["repeat"], "fold": rec["fold"], "n_test": report.count(rec["n_test"]),
                               "test_cases": cases, "seconds_total": rec["seconds"]})
                per_cell.append(result)
            report.add(f"{section}/cells", per_cell)
            report.add(f"{section}/metrics_mean", {
                model: guarded_metrics({m: float(np.mean([r["result"]["metrics"][model][m] for r in records]))
                                        for m in records[0]["result"]["metrics"][model]}, shown) for model in models})
            repeats = sorted({r["repeat"] for r in records})
            report.add(f"{section}/metrics_by_repeat", {
                model: {str(k): guarded_metrics({m: float(np.mean([r["result"]["metrics"][model][m] for r in records
                                                                   if r["repeat"] == k]))
                                                 for m in records[0]["result"]["metrics"][model]}, shown)
                        for k in repeats} for model in models})
            report.add(f"{section}/members_mean", guarded_metrics(members_mean([r["result"] for r in records],
                                                                                 frozen["networks"]), shown))
            report.add(f"{section}/hyperparameters", {
                net: [{"repeat": r["repeat"], "fold": r["fold"], **r["result"][net]["hyperparameters"]} for r in records]
                for net in frozen["networks"]})
            maps, observers = maps_section(report, cells)
            report.add(f"{section}/maps", maps)
            report.add(f"{section}/maps_observers_min_repeat", observers)
            if stage == DEVELOPMENT:
                gaps = development_gaps(records, models, list(frozen["networks"]))
                add_holm(gaps, list(frozen["networks"]))
                report.add(f"{section}/gaps", gaps)
            else:
                box = lockbox_section(data, cells, models, list(frozen["networks"]), design)
                box = guarded_metrics(box, shown)
                gaps = box.pop("gaps")
                report.add(f"{section}/lockbox", box)
                report.add(f"{section}/gaps", gaps)
            for comparator in COMPARATORS:
                key = f"{PRIMARY}-{comparator}"
                if key in gaps:
                    verdict_input.setdefault(comparator, {})[task] = gaps[key]["auc"]
            print(f"{task}: {len(records)} cells", flush=True)
        calls = {c: verdict(tasks) for c, tasks in verdict_input.items()}
        report.add("verdict", {"by_comparator": calls, "overall": overall(calls),
                               "note": ("D60's rule on this cohort's lockbox tasks; `verdict` pools the cohorts"
                                        if stage == LOCKBOX else
                                        "descriptive only: development folds were used for choices; the verdict is "
                                        "the lockbox's")})
        report.add("meta/cells", {"n": len(plan["cells"]), "git_hashes": sorted(meta["git_hashes"]),
                                  "hosts": len(meta["hosts"]), "threads": sorted(meta["threads"]),
                                  "cpu_hours": meta["seconds"] / 3600})
        report.add("meta/torch", torch.__version__)
        rows_path = report.out_dir / f"{report.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_rows.csv"
        write_rows(rows_path, all_rows)
        print(f"Rows written to {P.relative(rows_path)}")
    # Reached only when the report was written without error: the run is complete (launch/ reads this).
    _write_json(args.run_dir / "finalized.json", {"report": report.name, "rows": str(rows_path),
                                                  "cells": len(plan["cells"]), "config_hash": plan["config_hash"],
                                                  "finished": datetime.now().isoformat(timespec="seconds")})


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """The per cell x model metric rows (aggregates; head counts already suppressed) as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


# --- verdict ---------------------------------------------------------------------------------
def verdict_command(args) -> None:
    """D60's rule over every task of the given lockbox reports (HRS and BCS70 together)."""
    by_comparator: dict[str, dict[str, Any]] = {}
    for path in args.report:
        body = json.loads(Path(path).read_text())
        if body.get("meta", {}).get("stage") != LOCKBOX:
            raise SystemExit(f"{path} is not a lockbox report")
        for task, section in body["tasks"].items():
            for comparator in COMPARATORS:
                gap = section["gaps"].get(f"{PRIMARY}-{comparator}")
                if gap:
                    by_comparator.setdefault(comparator, {})[f"{body['source']}/{task}"] = gap["auc"]
    calls = {c: verdict(t) for c, t in by_comparator.items()}
    print(json.dumps({"by_comparator": calls, "overall": overall(calls)}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("prepare", "cell", "status", "attempt", "work", "finalize", "verdict"))
    parser.add_argument("--cohort", choices=tuple(SCRIPTS), default="hrs")
    parser.add_argument("--profile", default="rerun")
    parser.add_argument("--stage", choices=(DEVELOPMENT, LOCKBOX), default=DEVELOPMENT)
    parser.add_argument("--frozen-hash", help="lockbox: the development run's config hash, written down beforehand")
    parser.add_argument("--run-dir", type=Path, help="default: <data>/analysis/rerun/<cohort>_<profile>_<stage>")
    parser.add_argument("--tasks", nargs="*", help="prepare: a subset of the profile's tasks / conditions")
    parser.add_argument("--index", type=int, nargs="*", default=[], help="cell: plan indices to compute")
    parser.add_argument("--all", action="store_true", help="cell: every pending cell, in order")
    parser.add_argument("--attempt", type=Path, help="attempt / work: the worker allocation's attempt directory")
    parser.add_argument("--max-cells", type=int, help="attempt: compute at most this many (a timing run)")
    parser.add_argument("--rand-file", type=Path, default=P.RAND_HRS_FILE)
    parser.add_argument("--data-root", type=Path, default=P.BCS70_DIR)
    parser.add_argument("--report", nargs="*", default=[], help="verdict: lockbox reports")
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument("--debug", action="store_true", help="print the traceback on failure (do not paste it)")
    args = parser.parse_args()
    if args.command == "verdict":
        verdict_command(args)
        return
    args.run_dir = (args.run_dir or default_run_dir(args.cohort, args.profile, args.stage)).resolve()
    config = cohort_script(args.cohort).load_config(args.profile) if args.command == "prepare" else {}
    if args.attempt is not None:
        args.attempt = args.attempt.resolve()
    {"prepare": prepare, "cell": cell, "status": status, "attempt": attempt, "work": work,
     "finalize": finalize}[args.command](args, config)


if __name__ == "__main__":
    main()
