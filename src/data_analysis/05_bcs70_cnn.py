"""Analysis 05 - BCS70 outcomes from the life image since birth: the analysis-04 models (D49).

BCS70 is blind (D49). ``schema``, ``counts`` and ``run`` read it, so the user runs them; each
writes one aggregate JSON report under ``output/reports/blind/``, and that file is what comes
back (D22).

Run, in order (read each report before the next):
    python src/data_analysis/05_bcs70_cnn.py schema    # every file and column the dictionary needs, id overlap
    python src/data_analysis/05_bcs70_cnn.py counts    # sweeps taken part in, row coverage, cases/controls per task
    python src/data_analysis/05_bcs70_cnn.py run       # benchmarks, CNN, RNN; metrics and maps per task
    python src/data_analysis/05_bcs70_cnn.py run --tasks obese_46 degree_34
    python src/data_analysis/05_bcs70_cnn.py comparisons                       # time order, inputs, stacking, life course (D51)
    python src/data_analysis/05_bcs70_cnn.py comparisons --profile childhood   # childhood rows rewritten (D51)
    python src/data_analysis/05_bcs70_cnn.py comparisons --profile childhood_rows   # cognition, BMI timing (D52)
    python src/data_analysis/05_bcs70_cnn.py comparisons --profile format           # flat MLP, records GRU vs the image (D53)
    python src/data_analysis/05_bcs70_cnn.py patterns --profile patterns   # accumulation, events by age (D55)
    python src/data_analysis/05_bcs70_cnn.py images      # average life image of cases and controls per task (D28)
    python src/data_analysis/05_bcs70_cnn.py figures --report output/reports/blind/05_bcs70_cnn_images_<stamp>.json
Try it on the fixture first::
    python tests/fixtures/bcs70_fixture.py
    python src/data_analysis/05_bcs70_cnn.py run --profile smoke --data-root tests/fixtures/bcs70_fixture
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
import copy  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from utils.data_analysis_04_hrs_chronic_cnn import (MapTotals, average_image_section, check_model_names, household_folds,  # noqa: E402
                                                    members_mean, run_fold, seed_for)
from utils.data_analysis_04_hrs_chronic_cnn_benchmarks import BENCHMARKS  # noqa: E402
from utils.shared_bcs70_tasks import TASKS, build_task_dataset  # noqa: E402
from utils.shared_bcs70_variables import (FILES, ID, IMAGE_ROWS, OUTCOMES, SWEEP_AGES, BCS70Error, build_table,  # noqa: E402
                                          read_file, required_columns)
from utils.shared_secure_report import SecureReport, guarded  # noqa: E402
from utils.shared_runtime import resolved

NOTEBOOK = "05_bcs70_cnn"
CONFIG = P.SRC_DIR / "utils" / "data_analysis_05_bcs70_cnn_config.yaml"
REPLACED = ("networks", "tasks", "static_set", "windows", "strata", "ses_order", "childhood", "lifecourse", "format")


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (over or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict) and key not in REPLACED:
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(profile: str) -> dict[str, Any]:
    """Analysis 04's defaults, then this analysis's, then the profile's."""
    base = yaml.safe_load(P.HRS_CHRONIC_CNN_CONFIG.read_text())
    base.pop("profiles")
    base.pop("patterns")  # HRS rows and ages (D55); this analysis has its own block, which profiles merge into
    own = yaml.safe_load(CONFIG.read_text())
    profiles = own.pop("profiles")
    if profile not in profiles:
        raise ValueError(f"profile must be one of {sorted(profiles)}, got {profile!r}")
    config = _merge(_merge(base, own), profiles[profile] or {})
    for key in ("conditions", "status_bin", "counts_bins", "canvas_counts", "death_horizon_years", "channel_set"):
        config.pop(key, None)  # HRS-only settings
    config["profile"] = profile
    return resolved(config)  # D60: the thread count in force, as reports record it


def _data_stamp(root: Path) -> Path:
    return FILES["response"].path(root)


def suppressed(report: SecureReport, node: Any) -> Any:
    if isinstance(node, dict):
        return {k: suppressed(report, v) for k, v in node.items()}
    return report.count(node) if isinstance(node, (int, np.integer)) and not isinstance(node, bool) else node


def dataset_section(report: SecureReport, raw: dict[str, Any]) -> dict[str, Any]:
    out = {k: raw[k] for k in ("condition", "label", "title", "kind", "label_age", "image_sweeps", "image_rows")}
    for k in ("n_file", "n_kept", "cases", "controls"):
        out[k] = report.count(raw[k])
    for k in ("excluded", "first_observed_sweep", "observed_sweeps"):
        out[k] = report.counts(raw[k])
    out["observed_fraction"] = raw["observed_fraction"]
    out["static_missing_fraction"] = raw["static_missing_fraction"]
    if isinstance(out["cases"], int) and isinstance(out["n_kept"], int) and out["n_kept"] > 0:
        out["prevalence"] = round(out["cases"] / out["n_kept"], 4)
    return out


def schema(args, config: dict[str, Any]) -> None:
    """Per file: present, rows, the dictionary's columns missing (names only), ids in the response file."""
    report = SecureReport(f"{NOTEBOOK}_schema", source="bcs70", out_dir=args.report_dir, data_file=_data_stamp(args.data_root))
    with guarded(report, debug=args.debug):
        need = required_columns()
        response_ids = set(read_file("response", [ID], args.data_root)[ID])
        report.add("response_n", report.count(len(response_ids)))
        for key, cols in need.items():
            source = FILES[key]
            entry: dict[str, Any] = {"sn": source.sn, "file": f"{source.subdir}/{source.name}.dta",
                                     "n_columns_needed": len(cols)}
            path = source.path(args.data_root)
            if not path.exists():
                entry["missing_file"] = True
            else:
                try:
                    frame = read_file(key, cols, args.data_root)
                    entry["missing_columns"] = []
                except BCS70Error as error:  # names only, never values
                    entry["missing_columns"] = str(error)
                    frame = read_file(key, [ID], args.data_root)
                ids = frame[ID]
                entry["rows"] = report.count(len(frame))
                entry["distinct_ids"] = report.count(ids.nunique())
                entry["ids_not_in_response"] = report.count(int((~ids.isin(response_ids)).sum()))
            report.add(f"files/{key}", entry)


def counts(args, config: dict[str, Any]) -> None:
    """Who took part when, how much of each row is observed, and every task's cases and controls."""
    report = SecureReport(f"{NOTEBOOK}_counts", source="bcs70", out_dir=args.report_dir, data_file=_data_stamp(args.data_root))
    report.add("config", {"tasks": config["tasks"], "static_set": config["static_set"], "profile": config["profile"]})
    with guarded(report, debug=args.debug):
        table = build_table(args.data_root)
        report.add("n_response", report.count(len(table.ids)))
        report.add("productive_by_sweep", {str(a): report.count(int(table.present[:, j].sum()))
                                           for j, a in enumerate(SWEEP_AGES)})
        report.add("dead_by_sweep", {str(a): report.count(int(table.dead_by[:, j].sum())) for j, a in enumerate(SWEEP_AGES)})
        n_swept = table.present.sum(axis=1)
        report.add("productive_sweeps_per_person", {str(k): report.count(int((n_swept == k).sum()))
                                                    for k in range(len(SWEEP_AGES) + 1)})
        report.add("row_observed_by_sweep", {row: {str(a): report.count(int(np.isfinite(table.rows[:, r, j]).sum()))
                                                   for j, a in enumerate(SWEEP_AGES)} for r, row in enumerate(IMAGE_ROWS)})
        report.add("row_summary_by_sweep", {row: {str(a): report.summary(table.rows[:, r, j])
                                                  for j, a in enumerate(SWEEP_AGES) if np.isfinite(table.rows[:, r, j]).any()}
                                            for r, row in enumerate(IMAGE_ROWS)})
        report.add("statics", {name: report.summary(table.statics[name].to_numpy(float)) for name in table.statics})
        report.add("outcomes", {name: {"known": report.count(int(table.outcomes[name].notna().sum())),
                                       "cases": report.count(int((table.outcomes[name] == 1).sum()))} for name in OUTCOMES})
        tasks = {}
        for name in args.tasks or config["tasks"]:
            data = build_task_dataset(table, TASKS[name], tuple(config["static_set"]))
            tasks[name] = dataset_section(report, data.report)
        report.add("tasks", tasks)
        report.add("note", "kept = productive in the label sweep, alive, label known, at least one observed image cell; "
                           "new Malaise: not a case at 46. Rows are recoded per shared_bcs70_variables (D49).")


def run(args, config: dict[str, Any]) -> None:
    """Every benchmark and network on every task, 5-fold, with the analysis-04 metrics and maps."""
    tasks = args.tasks or config["tasks"]
    report = SecureReport(f"{NOTEBOOK}_run", source="bcs70", out_dir=args.report_dir, data_file=_data_stamp(args.data_root))
    report.add("config", {**config, "tasks": tasks})
    models = [*(BENCHMARKS if config.get("run_benchmarks", True) else ()), *config["networks"]]
    report.add("meta/models", list(models))
    report.add("meta/torch", torch.__version__)
    with guarded(report, debug=args.debug):
        table = build_table(args.data_root)
        for name in tasks:
            start = time.perf_counter()
            data = build_task_dataset(table, TASKS[name], tuple(config["static_set"]))
            section = f"tasks/{name}"
            report.add(f"{section}/dataset", dataset_section(report, data.report))
            report.add(f"{section}/channel_names", list(data.channel_names))
            report.add(f"{section}/static_names", list(data.static_names))
            folds = household_folds(data.y, data.household, config["outer_folds"], seed_for(name, data.status_bin, "outer"))
            maps = MapTotals.empty()
            per_fold = []
            for fold, (train, test) in enumerate(folds):
                fold_start = time.perf_counter()
                result = run_fold(data, fold, train, test, config, maps)
                result["n_test"] = report.count(len(test))
                result["test_cases"] = report.count(int(data.y[test].sum()))
                per_fold.append(result)
                aucs = ", ".join(f"{m} {result['metrics'][m]['auc']:.3f}" for m in config["networks"])
                print(f"{name} fold {fold}: {aucs}, {time.perf_counter() - fold_start:.0f} s", flush=True)
            report.add(f"{section}/folds", per_fold)
            report.add(f"{section}/metrics_mean", {
                model: {m: float(np.mean([f["metrics"][model][m] for f in per_fold])) for m in per_fold[0]["metrics"][model]}
                for model in per_fold[0]["metrics"]})
            report.add(f"{section}/members_mean", members_mean(per_fold, config["networks"]))  # D56: members alone
            nested: dict[str, Any] = {}
            for key, value in ((k, report.mean_map(maps.sums[k], maps.counts[k])) for k in maps.sums):
                network, kind, group = key.split("/")
                nested.setdefault(network, {}).setdefault(kind, {})[group] = value
            for kinds in nested.values():
                for groups in kinds.values():
                    groups["difference"] = np.array(groups["cases"], dtype=float) - np.array(groups["controls"], dtype=float)
            report.add(f"{section}/maps", nested)
            report.add(f"{section}/seconds", time.perf_counter() - start)


def comparisons(args, config: dict[str, Any]) -> None:
    """Time order, inputs, stacking and the childhood-timing tests against the original fits, on the run's folds (D51)."""
    check_model_names(config, "comparisons")
    from utils.data_analysis_05_bcs70_cnn_comparisons import bcs70_comparisons_fold, bcs70_summarise, lifecourse_lrt

    tasks = args.tasks or config["comparisons"]["tasks"]
    report = SecureReport(f"{NOTEBOOK}_comparisons", source="bcs70", out_dir=args.report_dir, data_file=_data_stamp(args.data_root))
    report.add("config", {**config, "tasks": tasks})
    with guarded(report, debug=args.debug):
        table = build_table(args.data_root)
        for name in tasks:
            start = time.perf_counter()
            data = build_task_dataset(table, TASKS[name], tuple(config["static_set"]))
            section = f"tasks/{name}"
            report.add(f"{section}/dataset", dataset_section(report, data.report))
            report.add(f"{section}/channel_names", list(data.channel_names))
            folds = household_folds(data.y, data.household, config["outer_folds"], seed_for(name, data.status_bin, "outer"))
            per_fold = []
            for fold, (train, test) in enumerate(folds):
                fold_start = time.perf_counter()
                found = bcs70_comparisons_fold(data, fold, train, test, config)
                per_fold.append(found)
                shown = {*config["networks"], "flat", "records", "saturated"}  # the networks, the format arms, the LRT model
                aucs = ", ".join(f"{k} {v['auc']:.3f}" for k, v in found["metrics"].items() if k.split("/")[1] in shown)
                print(f"{name} comparisons fold {fold}: {aucs}; {time.perf_counter() - fold_start:.0f} s", flush=True)
            summary = bcs70_summarise(per_fold, config)
            if "lifecourse" in summary:
                for k in ("n_train", "n_test", "cases_test"):
                    summary["lifecourse"][k] = [report.count(v) for v in summary["lifecourse"][k]]
                lrt = lifecourse_lrt(data, config["comparisons"]["lifecourse"])  # D59: once, every complete case
                summary["lifecourse"]["lrt"] = {**lrt, "n": report.count(lrt["n"]), "cases": report.count(lrt["cases"])}
            report.add(f"{section}/summary", summary)
            report.add(f"{section}/folds", [{k: f[k] for k in ("metrics", "hyperparameters", "seconds", "stack_weights")
                                             if k in f} for f in per_fold])
            report.add(f"{section}/seconds", time.perf_counter() - start)


def patterns(args, config: dict[str, Any]) -> None:
    """Accumulation of childhood risk factors and events by age against each model's out-of-fold predictions (D55)."""
    check_model_names(config, "patterns")
    from utils.data_analysis_04_hrs_chronic_cnn_patterns import patterns_fold, summarise

    tasks = args.tasks or config["patterns"]["tasks"]
    report = SecureReport(f"{NOTEBOOK}_patterns", source="bcs70", out_dir=args.report_dir, data_file=_data_stamp(args.data_root))
    report.add("config", {**config, "tasks": tasks})
    with guarded(report, debug=args.debug):
        table = build_table(args.data_root)
        for name in tasks:
            start = time.perf_counter()
            data = build_task_dataset(table, TASKS[name], tuple(config["static_set"]))
            section = f"tasks/{name}"
            report.add(f"{section}/dataset", dataset_section(report, data.report))
            report.add(f"{section}/channel_names", list(data.channel_names))
            folds = household_folds(data.y, data.household, config["outer_folds"], seed_for(name, data.status_bin, "outer"))
            found = []
            for fold, (train, test) in enumerate(folds):
                fold_start = time.perf_counter()
                found.append(patterns_fold(data, train, test, config, seed_for(name, data.status_bin, f"fold{fold}")))
                print(f"{name} patterns fold {fold}: {time.perf_counter() - fold_start:.0f} s", flush=True)
            report.add(f"{section}/summary", summarise(data, folds, found, config, report))
            report.add(f"{section}/seconds", time.perf_counter() - start)


def images(args, config: dict[str, Any]) -> None:
    """The average life image of cases and controls per task: peer-standardised means, thin cells null (D28)."""
    tasks = args.tasks or config["tasks"]
    report = SecureReport(f"{NOTEBOOK}_images", source="bcs70", out_dir=args.report_dir, data_file=_data_stamp(args.data_root))
    report.add("config", {"tasks": tasks, "static_set": config["static_set"], "profile": config["profile"]})
    with guarded(report, debug=args.debug):
        table = build_table(args.data_root)
        for name in tasks:
            data = build_task_dataset(table, TASKS[name], tuple(config["static_set"]))
            section = f"tasks/{name}"
            report.add(f"{section}/dataset", dataset_section(report, data.report))
            report.add(f"{section}/channel_names", list(data.channel_names))
            report.add(f"{section}/channel_domains", list(data.channel_domains))
            report.add(f"{section}/images", average_image_section(report, data))


def figures(args) -> None:
    """Draw an images report; reads only the aggregate JSON, so it needs no data."""
    import json

    from utils.data_analysis_04_hrs_chronic_cnn import average_image_figure
    from utils.shared_style import load_style, savedir

    body = json.loads(Path(args.report).read_text())
    if not body["report"].endswith(("_images", "_patterns")):
        raise ValueError(f"figures draws an images or patterns report, got {body['report']!r}")
    style = load_style(NOTEBOOK)
    out = savedir(style)
    out.mkdir(parents=True, exist_ok=True)
    stamp = "_".join(Path(args.report).stem.rsplit("_", 2)[-2:])  # date and time of day: same-day reruns kept apart
    if body["report"].endswith("_patterns"):  # D55
        from utils.data_analysis_04_hrs_chronic_cnn_patterns import pattern_figures

        for name, section in body["tasks"].items():
            for kind, fig in pattern_figures(section, style).items():
                for fmt in style["formats"]:
                    path = out / f"patterns_{name}_{stamp}_{kind}.{fmt}"
                    fig.savefig(path)
                    print(f"wrote {P.relative(path)}")
        return
    for name, section in body["tasks"].items():
        fig = average_image_figure(section, section["channel_names"], style, section["channel_domains"])
        for fmt in style["formats"]:
            path = out / f"average_image_{name}_{stamp}.{fmt}"
            fig.savefig(path)
            print(f"wrote {P.relative(path)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("schema", "counts", "run", "comparisons", "patterns", "images",
                                                       "figures"))
    parser.add_argument("--report", help="figures: the images report to draw")
    parser.add_argument("--profile", default="full")
    parser.add_argument("--data-root", type=Path, default=P.BCS70_DIR)
    parser.add_argument("--tasks", nargs="*", choices=list(TASKS))
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument("--debug", action="store_true", help="print the traceback on failure (do not paste it)")
    args = parser.parse_args()
    if args.command == "figures":
        figures(args)
        return
    config = load_config(args.profile)
    {"schema": schema, "counts": counts, "run": run, "comparisons": comparisons, "patterns": patterns,
     "images": images}[args.command](args, config)


if __name__ == "__main__":
    main()
