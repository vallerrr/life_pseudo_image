"""The secondary analyses of the D60 rerun (D61): full sample, the image GRU against the two comparators.

Run by ``src/data_analysis/06_rerun.py`` at ``--stage secondary --part <part>``. Both lockboxes were scored with
their frozen hashes, so every person of a task now enters ``repeats`` x ``outer_folds`` household folds
(``shared_design.secondary_cells``). Everything here is exploratory; the lockbox verdict is the only confirmatory
result.

* **The recipe stays frozen.** :func:`secondary_config` starts from the development run's stored config (the frozen
  recipe), keeps only the primary network (the attention CNN is dropped; the records GRU is main-run only), and
  takes only the parts' own settings (``PART_KEYS``) from the current config.
* **One cell** is a (task, repeat, fold); :func:`run_part` fits what the part needs on the cell's training people and
  returns a nested dict (arrays allowed; they stay in the blind run directory). :func:`summarise_part` reduces a
  task's cells to an aggregate section for the report.
* **Parts** (``PARTS``, run in that order): ``statics`` first (EG over cells and statics jointly, the sex flip,
  permutation importance, every model's observed-cell maps and the GRU's rank agreement with TreeSHAP and the
  exact elastic-net attributions; D59's controls on repeat 0), whose timings size the other parts' repeats;
  ``time_order`` and ``shared_rows`` (arms refitted, gaps with the corrected t over every cell, and the
  GRU-minus-comparator difference in what an arm costs); ``disagreement`` (D34), ``life_course`` (D55),
  ``stability`` (D31) and ``pathways`` (D35), summarised per repeat by analysis 04's own code and then over
  repeats (:func:`over_repeats`, which never undoes a repeat's suppression); ``learning_curve`` (D32 plus a power
  law per cell).

Nothing person-level enters a section: every summary is a mean, a count through ``report.count`` or a map cell over
at least ``min_cell`` observers.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import time
import warnings
from typing import Any, Callable

import numpy as np
import torch

from utils.data_analysis_04_hrs_chronic_cnn import (
    Ensemble,
    Scaler,
    _static_raw,
    build_network,
    classification_metrics,
    eg_observed_reference,
    fit_ensemble,
    household_folds,
    network_seed,
    resolved_architecture,
    tensors,
    tune,
)
from utils.data_analysis_04_hrs_chronic_cnn_benchmarks import cell_features, fit_benchmarks, predict_benchmark
from utils.data_analysis_04_hrs_chronic_cnn_comparisons import _networks, kept_rows, time_shuffled
from utils.data_analysis_04_hrs_chronic_cnn_stability import _spearman, compare_maps
from utils.shared_evaluation import map_similarity
from utils.shared_hrs_chronic import ChronicDataset
from utils.shared_model_input import Standardiser
from utils.shared_rerun import corrected_t

# statics first: its timings (one fit, the D59 controls on repeat 0, the shuffles) size the costlier parts' repeats.
PARTS = ("statics", "time_order", "shared_rows", "disagreement", "life_course", "learning_curve", "stability",
         "pathways")
# The settings a part reads that are not the fitted recipe: taken from the current config, never the frozen one.
PART_KEYS = ("secondary", "patterns", "pathways", "stability", "learning_curve", "comparisons", "subgroups")
GAP_METRICS = ("auc", "log_loss", "brier")
# Keys whose value is a whole set of named records (networks, benchmarks, groups ...): a part's override replaces
# the base's set instead of being merged into it, so `extra_networks: {}` removes every extra network.
REPLACED_KEYS = ("networks", "benchmarks", "extra_networks", "gap_models", "groups", "strata", "events", "stacks",
                 "averages")
# D59: a control's attribution mass must stay below this share of the trained network's, in every fold of repeat 0.
CONTROL_MASS_LIMIT = 0.2
TOP_SHARE = 0.1  # the top-cell share of the rank comparisons, as D31's stability
SUPPRESSED = "<11"


# --- configuration -------------------------------------------------------------------------------
def merge(base: dict[str, Any], over: dict[str, Any] | None) -> dict[str, Any]:
    """``base`` with ``over`` merged in recursively; a list or a scalar replaces the base's whole, and so does a
    dict under one of ``REPLACED_KEYS`` or an empty dict (``extra_networks: {}`` clears the records)."""
    out = copy.deepcopy(base)
    for key, value in (over or {}).items():
        recurse = (isinstance(value, dict) and isinstance(out.get(key), dict) and value != {}
                   and key not in REPLACED_KEYS)
        out[key] = merge(out[key], value) if recurse else copy.deepcopy(value)
    return out


def part_spec(config: dict[str, Any], part: str) -> dict[str, Any]:
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}, got {part!r}")
    return dict(config["secondary"]["parts"].get(part) or {})


def secondary_config(frozen: dict[str, Any], current: dict[str, Any], part: str) -> dict[str, Any]:
    """The frozen recipe (``frozen``: the development run's config) with only the primary network, the parts'
    settings from ``current`` and the part's own overrides (``secondary.parts.<part>.config``)."""
    if "secondary" not in current:
        raise ValueError("the current config has no `secondary` block (D61)")
    config = copy.deepcopy(frozen)
    for key in PART_KEYS:
        if key in current:
            config[key] = copy.deepcopy(current[key])
    primary = config["secondary"]["network"]
    if primary not in frozen["networks"]:
        raise ValueError(f"secondary.network {primary!r} is not among the frozen networks {sorted(frozen['networks'])}")
    config["networks"] = {primary: copy.deepcopy(frozen["networks"][primary])}
    config = merge(config, part_spec(config, part).get("config"))
    config["secondary_part"] = part
    return config


def part_tasks(config: dict[str, Any], part: str, tasks: list[str]) -> list[str]:
    """The tasks a part runs on: all of the profile's, or the part's own list (in the profile's order)."""
    wanted = part_spec(config, part).get("tasks")  # absent or null: every task; a list (even empty): those
    return list(tasks) if wanted is None else [t for t in tasks if t in wanted]


def part_repeats(config: dict[str, Any], part: str, design_repeats: int) -> list[int]:
    return list(range(int(part_spec(config, part).get("repeats") or design_repeats)))


# --- storage: a result's arrays apart from its JSON ------------------------------------------------
ARRAY = "__array__"


def split_arrays(node: Any, arrays: dict[str, np.ndarray], path: str = "r") -> Any:
    """``node`` with every ndarray moved into ``arrays`` (key = its path) and left as a reference."""
    if isinstance(node, np.ndarray):
        arrays[path] = node
        return {ARRAY: path}
    if isinstance(node, dict):
        return {str(k): split_arrays(v, arrays, f"{path}/{k}") for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [split_arrays(v, arrays, f"{path}/{i}") for i, v in enumerate(node)]
    if isinstance(node, np.integer):
        return int(node)
    if isinstance(node, np.floating):
        return float(node)
    if isinstance(node, np.bool_):
        return bool(node)
    return node


def join_arrays(node: Any, arrays: Any) -> Any:
    """The inverse of :func:`split_arrays`."""
    if isinstance(node, dict):
        if set(node) == {ARRAY}:
            return np.asarray(arrays[node[ARRAY]])
        return {k: join_arrays(v, arrays) for k, v in node.items()}
    if isinstance(node, list):
        return [join_arrays(v, arrays) for v in node]
    return node


# --- base fits: statics' ensembles, reused by the later parts (--base-run) ----------------------------
def _tensor(a: Any) -> Any:
    return None if a is None else torch.from_numpy(np.ascontiguousarray(a))


def _array(t: Any) -> Any:
    return None if t is None else t.numpy()


def ensemble_state(model: Ensemble, network: str, hyper: dict[str, Any], config: dict[str, Any],
                   data: ChronicDataset) -> dict[str, Any]:
    """Everything needed to rebuild ``model`` exactly, as plain values and tensors only (no pickled classes): the
    architecture as built (with its bin times), the hyperparameters, the input sizes, each member's weights and the
    shared scaler's fields."""
    image = model.scaler.image
    return {"format": 1, "network": network, "architecture": resolved_architecture(config, network, data),
            "hyper": hyper, "n_channels": int(data.X.shape[1]), "n_bins": int(data.X.shape[2]),
            "n_static": int(len(data.static_names) + int(np.sum(model.scaler.flagged))), "epochs": list(model.epochs),
            "states": [{k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for m in model.members],
            "scaler": {"image": {f.name: (getattr(image, f.name) if isinstance(getattr(image, f.name), str)
                                          else _tensor(getattr(image, f.name))) for f in dataclasses.fields(image)},
                       "static_mean": _tensor(model.scaler.static_mean), "static_sd": _tensor(model.scaler.static_sd),
                       "flagged": _tensor(model.scaler.flagged)}}


def save_ensemble(handle, model: Ensemble, network: str, hyper: dict[str, Any], config: dict[str, Any],
                  data: ChronicDataset) -> None:
    """Write :func:`ensemble_state` to an open binary ``handle`` (the runner's atomic write)."""
    torch.save(ensemble_state(model, network, hyper, config, data), handle)


def load_ensemble(path, device: str | torch.device = "cpu") -> tuple[Ensemble, dict[str, Any]]:
    """The ensemble :func:`save_ensemble` wrote, rebuilt (``build_network`` + the members' weights, in eval mode) on
    ``device``; and the saved metadata. Loaded with ``weights_only``: nothing but values and tensors is read."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    sc = state["scaler"]
    image = Standardiser(**{k: (v if isinstance(v, str) or v is None else _array(v)) for k, v in sc["image"].items()})
    scaler = Scaler(image, _array(sc["static_mean"]), _array(sc["static_sd"]), _array(sc["flagged"]))
    members = []
    for weights in state["states"]:
        m = build_network(state["network"], state["architecture"], state["n_channels"], state["n_bins"], state["hyper"],
                          state["n_static"])
        m.load_state_dict(weights)
        members.append(m.to(device).eval())
    meta = {k: v for k, v in state.items() if k not in ("states", "scaler")}
    return Ensemble(members, scaler, list(state["epochs"])), meta


# --- shared pieces --------------------------------------------------------------------------------
def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def comparators(config: dict[str, Any]) -> list[str]:
    return list(config["secondary"]["comparators"])


def primary(config: dict[str, Any]) -> str:
    return config["secondary"]["network"]


def _sizes(cells: list[tuple[dict, Any]]) -> tuple[float, float]:
    return (float(np.mean([r["n_train"] for r, _ in cells])), float(np.mean([r["n_test"] for r, _ in cells])))


def by_repeat(cells: list[tuple[dict, Any]]) -> dict[int, list[tuple[dict, Any]]]:
    out: dict[int, list] = {}
    for record, result in sorted(cells, key=lambda c: (c[0]["repeat"], c[0]["fold"])):
        out.setdefault(record["repeat"], []).append((record, result))
    return out


def _missing(v: Any) -> bool:
    return v is None or (_is_number(v) and not np.isfinite(v))


def over_repeats(sections: list[Any]) -> Any:
    """Per-repeat summaries reduced to one: numbers averaged, a p-value also as the share of repeats below 0.05,
    lists element by element. Suppression is never undone: a value suppressed or missing in any repeat (None,
    NaN, a "<11" count) stays so (None for a number or a map, the string for a count), so no repeat's value is
    published where another repeat withheld it. Keys missing from some repeat keep the repeats that have them."""
    if not sections:
        return None
    strings = [s for s in sections if isinstance(s, str)]
    if strings:
        suppressed = [s for s in strings if s.startswith("<")]
        return suppressed[0] if suppressed else strings[0]
    if any(s is None for s in sections):
        return None
    present = list(sections)
    first = present[0]
    if isinstance(first, dict):
        keys = list(dict.fromkeys(k for s in present if isinstance(s, dict) for k in s))
        out = {}
        for k in keys:
            values = [s.get(k) for s in present if isinstance(s, dict) and k in s]
            reduced = over_repeats(values)
            if k in ("p", "p_holm", "p_value") and reduced is not None and all(_is_number(v) for v in values):
                reduced = {"mean": reduced, "share_below_0.05": float(np.mean([v < 0.05 for v in values]))}
            out[k] = reduced
        return out
    if isinstance(first, list):
        if all(isinstance(s, list) and len(s) == len(first) for s in present):
            return [over_repeats([s[i] for s in present]) for i in range(len(first))]
        return first
    if all(_is_number(s) for s in present):
        if any(_missing(s) for s in present):
            return None
        return float(np.mean(np.array(present, dtype=float)))
    return first


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


# --- parts 1 and 7: arms refitted ------------------------------------------------------------------
def arms_of(data: ChronicDataset, config: dict[str, Any], part: str, seed: int) -> dict[str, ChronicDataset]:
    spec = part_spec(config, part)
    arms = {"original": data}
    if part == "time_order":
        for k, how in enumerate(spec["arms"]):
            arms[f"time_{how}"] = time_shuffled(data, how, np.random.default_rng(seed + 41 + k))
    elif part == "shared_rows":
        arms["shared_rows"] = kept_rows(data, list(spec["rows"]))
    return arms


Progress = Callable[[str, float], None]


def _silent(stage: str, seconds: float) -> None:
    pass


def run_arms(data: ChronicDataset, train: np.ndarray, test: np.ndarray, config: dict[str, Any], seed: int,
             part: str, progress: Progress = _silent, base: dict[str, Any] | None = None) -> dict[str, Any]:
    """Every arm: the comparators and the primary network retuned and refitted on ``train``, scored on ``test``.
    With ``base`` (``--base-run``) the original arm is the statics part's fits of this cell, not fitted again: the
    same data, rows, seeds and metrics."""
    y_test, flag = data.y[test], float(data.y[train].mean())
    inner = household_folds(data.y[train], data.household[train], config["inner_folds"], seed + 7)
    out: dict[str, Any] = {"metrics": {}, "hyperparameters": {}, "seconds": {}}
    net = primary(config)
    for arm, source in arms_of(data, config, part, seed).items():
        if arm == "original" and base is not None:
            for m in [*comparators(config), net]:
                out["metrics"][f"original/{m}"] = copy.deepcopy(base["metrics"][m])
            out["hyperparameters"]["original"] = copy.deepcopy(base["hyper"])
            out["seconds"]["original"] = 0.0
            progress("arm original (reused)", 0.0)
            continue
        start = time.perf_counter()
        p, _, _ = fit_benchmarks(source, train, test, config, seed, inner, only=tuple(comparators(config)))
        p_net, out["hyperparameters"][arm] = _networks(source, train, test, config, seed)
        for model, q in {**p, **p_net}.items():
            out["metrics"][f"{arm}/{model}"] = classification_metrics(y_test, q, flag_share=flag)
        out["seconds"][arm] = time.perf_counter() - start
        progress(f"arm {arm}", out["seconds"][arm])
    return out


def summarise_arms(cells: list[tuple[dict, Any]], config: dict[str, Any]) -> dict[str, Any]:
    """Each arm's mean metrics; per model, arm minus original; per comparator, the network's gap to it in every
    arm; and the difference in what an arm costs, network minus comparator. Corrected t over every cell."""
    n_train, n_test = _sizes(cells)
    metrics = [r["metrics"] for _, r in cells]
    keys = sorted(set.intersection(*(set(m) for m in metrics)))
    names = sorted({k.split("/")[1] for k in keys})
    arms = ["original", *(a for a in dict.fromkeys(k.split("/")[0] for k in metrics[0]) if a != "original")]
    arms = [a for a in arms if any(k.startswith(f"{a}/") for k in keys)]
    net = primary(config)

    def series(key: str, metric: str) -> np.ndarray:
        return np.array([m[key][metric] for m in metrics], dtype=float)

    def gap(a: np.ndarray) -> dict[str, Any]:
        return corrected_t(a, n_train, n_test)

    out: dict[str, Any] = {"arms": arms, "models": names, "cells": len(cells),
                           "metrics_mean": {k: {m: float(np.mean([x[k][m] for x in metrics])) for m in metrics[0][k]}
                                            for k in keys},
                           "arm_minus_original": {}, "network_minus_comparator": {}, "cost_difference": {}}
    for arm in arms[1:]:
        for model in names:
            out["arm_minus_original"][f"{arm}/{model}"] = {
                m: gap(series(f"{arm}/{model}", m) - series(f"original/{model}", m)) for m in GAP_METRICS}
    for arm in arms:
        for ref in comparators(config):
            out["network_minus_comparator"][f"{arm}/{net}-{ref}"] = {
                m: gap(series(f"{arm}/{net}", m) - series(f"{arm}/{ref}", m)) for m in GAP_METRICS}
    for arm in arms[1:]:
        for ref in comparators(config):  # (arm - original) for the network minus the same for the comparator
            out["cost_difference"][f"{arm}/{net}-{ref}"] = {
                m: gap((series(f"{arm}/{net}", m) - series(f"original/{net}", m))
                       - (series(f"{arm}/{ref}", m) - series(f"original/{ref}", m))) for m in GAP_METRICS}
    return out


# --- part 4: learning curve with a power law ---------------------------------------------------------
def power_law(n: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """AUC(n) = a - b n^-c (b > 0: rising to the asymptote a); for log loss pass -loss."""
    return a - b * np.power(n, -c)


def fit_power_law(n: np.ndarray, value: np.ndarray, ceiling: float = np.inf) -> dict[str, float]:
    """Least-squares inverse power law; NaN if the fit fails or the points cannot pin it down (< 4 shares).
    ``ceiling`` bounds the asymptote: 1 for AUC, 0 for minus the log loss."""
    from scipy.optimize import curve_fit

    n, value = np.asarray(n, dtype=float), np.asarray(value, dtype=float)
    keep = np.isfinite(value)
    n, value = n[keep], value[keep]
    nan = {"a": float("nan"), "b": float("nan"), "c": float("nan")}
    if len(np.unique(n)) < 4:
        return nan
    scale = float(n.max())
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            start = min(float(value.max()), ceiling - 1e-6)
            (a, b, c), _ = curve_fit(power_law, n / scale, value, p0=(start, max(np.ptp(value), 1e-3), 0.5),
                                     bounds=([-np.inf, 0.0, 0.01], [ceiling, np.inf, 3.0]), maxfev=20000)
    except (RuntimeError, ValueError):
        return nan
    return {"a": float(a), "b": float(b * scale ** c), "c": float(c)}  # back on the scale of n


def summarise_learning_curve(cells: list[tuple[dict, Any]], config: dict[str, Any]) -> dict[str, Any]:
    """Per model and share, the mean metric; per cell and model, the power law; the network's asymptote and its
    value at twice the largest training size, minus each comparator's (corrected t over cells)."""
    from utils.data_analysis_04_hrs_chronic_cnn_learning_curve import summarise as d32_summary

    records = []
    folds = max(r["fold"] for r, _ in cells) + 1
    skipped = 0
    for record, result in cells:
        for point in result["points"]:
            if point.get("skipped"):  # too few households of the rarer class to tune: NaN, left to the power law
                skipped += 1
                continue
            records.append({**point, "fold": record["repeat"] * folds + record["fold"], "repeat": 0})
    out: dict[str, Any] = {"d32": d32_summary(records, config), "power_law": {}, "skipped_points": skipped}
    n_train, n_test = _sizes(cells)
    net = primary(config)
    models = sorted(cells[0][1]["points"][0]["metrics"])
    for metric, sign, ceiling in (("auc", 1.0, 1.0), ("log_loss", -1.0, 0.0)):
        fits: dict[str, list[dict[str, float]]] = {m: [] for m in models}
        at_twice: dict[str, list[float]] = {m: [] for m in models}
        for _, result in cells:
            n = np.array([p["n_train"] for p in result["points"]], dtype=float)
            for m in models:
                v = sign * np.array([p["metrics"][m][metric] for p in result["points"]], dtype=float)
                fit = fit_power_law(n, v, ceiling)
                fits[m].append(fit)
                at_twice[m].append(sign * float(power_law(2 * n.max(), fit["a"], fit["b"], fit["c"])))
        section: dict[str, Any] = {"fitted_cells": {m: int(np.sum([np.isfinite(f["a"]) for f in fits[m]])) for m in models},
                                   "asymptote_mean": {m: float(np.nanmean([sign * f["a"] for f in fits[m]])) for m in models},
                                   "exponent_median": {m: float(np.nanmedian([f["c"] for f in fits[m]])) for m in models},
                                   "at_twice_n_mean": {m: float(np.nanmean(at_twice[m])) for m in models},
                                   "asymptote_gap": {}, "at_twice_n_gap": {}}
        for ref in comparators(config):
            if ref in models and net in models:
                section["asymptote_gap"][f"{net}-{ref}"] = corrected_t(
                    np.array([sign * (a["a"] - b["a"]) for a, b in zip(fits[net], fits[ref])]), n_train, n_test)
                section["at_twice_n_gap"][f"{net}-{ref}"] = corrected_t(
                    np.array(at_twice[net]) - np.array(at_twice[ref]), n_train, n_test)
        section["note"] = ("asymptotes are extrapolations far past the data; the value at twice the largest training "
                           "size is the furthest projection D61 reads")
        out["power_law"][metric] = section
    return out


# --- part 8: statics --------------------------------------------------------------------------------
def with_static(data: ChronicDataset, column: int, value: float) -> ChronicDataset:
    static = data.static.astype(np.float64).copy()
    static[:, column] = np.where(np.isnan(static[:, column]), np.nan, value)
    return dataclasses.replace(data, static=static)


def sex_flip(predict: Callable[[ChronicDataset, np.ndarray], np.ndarray], data: ChronicDataset, test: np.ndarray,
             female: int) -> tuple[dict[str, float], int]:
    """Each test person's risk with ``female`` set to 1 minus with it set to 0, on the log-odds scale: its mean, SD
    and quantiles, and its mean among women and among men; and how many people entered. Only people whose sex is
    recorded (1 or 0) enter: :func:`with_static` leaves a missing value missing, so a missing-sex person's flip
    would be 0 by construction and pull every summary toward no effect."""
    sex = data.static[test, female]
    is_female, is_male = sex == 1, sex == 0
    known = is_female | is_male
    d = (_logit(predict(with_static(data, female, 1.0), test)) - _logit(predict(with_static(data, female, 0.0), test)))
    d, women = d[known], is_female[known]
    nan = float("nan")
    return {"mean": float(d.mean()) if d.size else nan, "sd": float(d.std(ddof=1)) if d.size > 1 else nan,
            **{f"q{int(q * 100)}": float(np.quantile(d, q)) if d.size else nan for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "mean_women": float(d[women].mean()) if women.any() else nan,
            "mean_men": float(d[~women].mean()) if (~women).any() else nan}, int(known.sum())


def permuted_test(data: ChronicDataset, test: np.ndarray, perm: np.ndarray, statics: list[int] | None = None,
                  row: int | None = None) -> ChronicDataset:
    """``data`` with the test people's ``statics`` (together) or image ``row`` (values, mask and Delta together)
    moved between them by ``perm``; everyone else unchanged."""
    if statics is not None:
        static = data.static.copy()
        static[np.ix_(test, statics)] = data.static[np.ix_(test[perm], statics)]
        return dataclasses.replace(data, static=static)
    X, M, D = data.X.copy(), data.M.copy(), data.Delta.copy()
    X[test, row], M[test, row], D[test, row] = data.X[test[perm], row], data.M[test[perm], row], data.Delta[test[perm], row]
    return dataclasses.replace(data, X=X, M=M, Delta=D)


def static_sources(scaler, n_static: int) -> np.ndarray:
    """For each column of the scaled static tensor, the raw static it comes from (indicators go to their static)."""
    return np.concatenate([np.arange(n_static), np.flatnonzero(scaler.flagged)])


def collapse(attribution: np.ndarray, sources: np.ndarray, n_sources: int) -> np.ndarray:
    out = np.zeros((attribution.shape[0], n_sources))
    for j, s in enumerate(sources):
        out[:, s] += attribution[:, j]
    return out


def linear_attribution(fitted: dict[str, Any], data: ChronicDataset, rows: np.ndarray) -> np.ndarray:
    """Exact log-odds contributions of an imputer-scaler-logistic pipeline, per raw feature column (each missing
    indicator added to its column): coefficient times standardised value, so they sum to the logit minus the
    intercept."""
    pipeline = fitted["model"]
    X = fitted["features"](data, rows)
    full_width = X.shape[1]
    seen = np.arange(full_width) if fitted["seen"] is None else np.flatnonzero(fitted["seen"])
    Z = pipeline[:-1].transform(X[:, seen])
    contribution = Z * pipeline[-1].coef_[0]
    imputer = pipeline[0]
    indicator = np.asarray(imputer.indicator_.features_) if imputer.indicator_ is not None else np.array([], int)
    source = np.concatenate([np.arange(len(seen)), indicator])
    out = np.zeros((len(rows), full_width))
    for j, s in enumerate(source):
        out[:, seen[s]] += contribution[:, j]
    return out


def tree_attribution(fitted: dict[str, Any], data: ChronicDataset, rows: np.ndarray) -> np.ndarray:
    """TreeSHAP log-odds contributions of a LightGBM benchmark, per raw feature column (0 for dropped columns)."""
    X = fitted["features"](data, rows)
    seen = np.ones(X.shape[1], bool) if fitted["seen"] is None else fitted["seen"]
    contributions = fitted["model"].predict(X[:, seen], pred_contrib=True)
    out = np.zeros((len(rows), X.shape[1]))
    out[:, seen] = contributions[:, :-1]  # the last column is the expected value
    return out


def _group_sums(per_person: np.ndarray, cases: np.ndarray) -> dict[str, Any]:
    return {"cases": per_person[cases].sum(axis=0), "controls": per_person[~cases].sum(axis=0),
            "all": per_person.sum(axis=0)}


def attribution_totals(cells_attr: np.ndarray, static_attr: np.ndarray, cases: np.ndarray) -> dict[str, Any]:
    """Per-cell-run sums for the report: each image row's per-person total over bins and each static's
    attribution (signed and absolute), by cases / controls / all, and the static share of Σ|attribution|."""
    row_total = cells_attr.sum(axis=2)
    image_abs, static_abs = np.abs(cells_attr).sum(axis=(1, 2)), np.abs(static_attr).sum(axis=1)
    total = image_abs + static_abs
    share = np.divide(static_abs, total, out=np.full_like(total, np.nan), where=total > 0)
    return {"rows_signed": _group_sums(row_total, cases), "rows_abs": _group_sums(np.abs(row_total), cases),
            "statics_signed": _group_sums(static_attr, cases), "statics_abs": _group_sums(np.abs(static_attr), cases),
            "n": {"cases": int(cases.sum()), "controls": int((~cases).sum()), "all": int(len(cases))},
            "static_share_mean": float(np.nanmean(share)) if np.isfinite(share).any() else float("nan")}


def attribution_maps(per_person: np.ndarray, observed: np.ndarray, cases: np.ndarray) -> dict[str, Any]:
    """Observed-cell (C, K) sums of the signed and absolute attribution, by cases / controls / all, and their
    observer counts: the same ``map``/``map_count`` for every model, so the summary floors them alike."""
    sums = {}
    for kind, per in (("signed", per_person), ("abs", np.abs(per_person))):
        for g, rows in (("cases", cases), ("controls", ~cases), ("all", np.ones(len(cases), bool))):
            sums[f"{kind}/{g}"] = (per[rows] * observed[rows]).sum(axis=0)
    return {"map": sums, "map_count": {"cases": observed[cases].sum(axis=0), "controls": observed[~cases].sum(axis=0),
                                       "all": observed.sum(axis=0)}}


def observed_mean(total: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Per cell, the sum over its observers divided by their number; NaN where nobody observed it."""
    total, count = np.asarray(total, dtype=float), np.asarray(count, dtype=float)
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)


def rank_agreement(a: dict[str, np.ndarray], b: dict[str, np.ndarray], top_share: float = TOP_SHARE) -> dict[str, float]:
    """How alike two models' attributions rank. ``a``/``b``: ``cells_abs`` and ``cells_signed`` (C, K) means over
    observers (NaN where unobserved, so only observed cells are compared), ``rows_abs``/``rows_signed`` (C) and
    ``statics_abs``/``statics_signed`` (P) per-person means. Cells: D31's map comparison of |attribution| (Spearman,
    top-cell Jaccard, row and column profiles) and the signed Spearman; rows, statics and both together
    (the C + P vector): Spearman, absolute and signed."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a column nobody observed
        cells = compare_maps(np.asarray(a["cells_abs"], float), np.asarray(b["cells_abs"], float), top_share)
    out = {"cells_abs": cells["cells"], "cells_top_jaccard": cells["top_jaccard"],
           "cells_row_profile": cells["rows"], "cells_column_profile": cells["columns"]}
    out["cells_signed"] = _spearman(np.ravel(a["cells_signed"]).astype(float), np.ravel(b["cells_signed"]).astype(float))
    for kind in ("abs", "signed"):
        rows_a, rows_b = np.asarray(a[f"rows_{kind}"], float), np.asarray(b[f"rows_{kind}"], float)
        st_a, st_b = np.asarray(a[f"statics_{kind}"], float), np.asarray(b[f"statics_{kind}"], float)
        out[f"rows_{kind}"] = _spearman(rows_a, rows_b)
        out[f"statics_{kind}"] = _spearman(st_a, st_b)
        out[f"combined_{kind}"] = _spearman(np.concatenate([rows_a, st_a]), np.concatenate([rows_b, st_b]))
    return out


def _profile(cells_attr: np.ndarray, static_attr: np.ndarray, observed: np.ndarray) -> dict[str, np.ndarray]:
    """One cell-run's means for :func:`rank_agreement`: cells over their observers, rows and statics over people."""
    row_total = cells_attr.sum(axis=2)
    count = observed.sum(axis=0)
    return {"cells_abs": observed_mean(np.abs(cells_attr * observed).sum(axis=0), count),
            "cells_signed": observed_mean((cells_attr * observed).sum(axis=0), count),
            "rows_abs": np.abs(row_total).mean(axis=0), "rows_signed": row_total.mean(axis=0),
            "statics_abs": np.abs(static_attr).mean(axis=0), "statics_signed": static_attr.mean(axis=0)}


def control_check(reference: tuple[np.ndarray, np.ndarray], control: tuple[np.ndarray, np.ndarray],
                  observed: np.ndarray) -> dict[str, dict[str, float]]:
    """D59's sanity controls over cells and statics: each control's mass ratio (its mean |EG| summed, over the
    trained network's) and its Spearman similarity of |EG| with the trained network's, for the cells (means over
    observers, as run_fold), the statics (means over people) and the two together."""
    def vectors(cells_attr, static_attr):
        count = observed.sum(axis=0)
        cell_map = np.where(count > 0, np.abs(cells_attr * observed).sum(axis=0) / np.maximum(count, 1), 0.0)
        return {"cells": cell_map, "statics": np.abs(static_attr).mean(axis=0)}

    ref, ctl = vectors(*reference), vectors(*control)
    ref["combined"] = np.concatenate([ref["cells"].ravel(), ref["statics"]])
    ctl["combined"] = np.concatenate([ctl["cells"].ravel(), ctl["statics"]])
    out = {}
    for kind in ("cells", "statics", "combined"):
        total = float(ref[kind].sum())
        out[kind] = {"mass_ratio": float(ctl[kind].sum() / total) if total > 0 else float("nan"),
                     "similarity": map_similarity(np.ravel(ref[kind]), np.ravel(ctl[kind]))}
    return out


def run_statics(data: ChronicDataset, train: np.ndarray, test: np.ndarray, config: dict[str, Any],
                seed: int, run_controls: bool = False, progress: Progress = _silent,
                models_out: dict[str, Any] | None = None) -> dict[str, Any]:
    """The primary network and the comparators fitted once; then the sex flip, permutation importance and
    attributions over cells and statics (EG for the network, TreeSHAP for LightGBM, exact for the elastic net),
    each model's observed-cell maps, and the network's rank agreement with each comparator. ``run_controls``
    (every fold of repeat 0): D59's parameter- and label-randomised controls, EG over cells and statics jointly.

    The cell's base fits are returned for the later parts (``--base-run``): ``base_p`` (each model's test-fold
    P(case)) and ``base_member_p`` (the network members'). They are per person, so they stay in the cell's arrays in
    the blind run directory; :func:`summarise_statics` never reads them. ``models_out``, if given, receives the
    fitted network ensemble (the runner saves it beside the cell)."""
    spec = part_spec(config, "statics")
    net = primary(config)
    clock = [time.perf_counter()]

    def done(stage: str) -> None:
        now = time.perf_counter()
        progress(stage, now - clock[0])
        clock[0] = now

    y_test, flag = data.y[test], float(data.y[train].mean())
    inner = household_folds(data.y[train], data.household[train], config["inner_folds"], seed + 7)
    fitted: dict[str, Any] = {}
    fit_benchmarks(data, train, test, config, seed, inner, only=tuple(comparators(config)), models_out=fitted)
    net_seed = network_seed(seed, net)
    hyper, _ = tune(data, train, net, config, net_seed)
    model = fit_ensemble(data, train, net, hyper, config, net_seed + 1)
    done("fit")
    predictors: dict[str, Callable[[ChronicDataset, np.ndarray], np.ndarray]] = {
        name: (lambda ds, rows, f=fitted[name]: predict_benchmark(f, ds, rows)) for name in comparators(config)}
    predictors[net] = lambda ds, rows: model.predict(*tensors(ds, rows, model.scaler)[:2])
    p = {m: f(data, test) for m, f in predictors.items() if m != net}
    member_p = model.member_predictions(*tensors(data, test, model.scaler)[:2])
    p[net] = member_p.mean(axis=0)
    if models_out is not None:
        models_out[net] = model
    out: dict[str, Any] = {"metrics": {m: classification_metrics(y_test, q, flag_share=flag) for m, q in p.items()},
                           "hyperparameters": {net: hyper}, "flip": {}, "permutation": {}, "attribution": {},
                           "base_p": p, "base_member_p": {net: member_p}}

    # The sex flip: everyone's risk with female set to 1, minus with it set to 0, on the log-odds scale.
    female = data.static_names.index(spec["female"])
    for m, f in predictors.items():
        out["flip"][m], out["flip_known"] = sex_flip(f, data, test, female)
    done("flip")

    # Permutation importance: each static, each static group, each image row moved between test people.
    targets: dict[str, dict[str, Any]] = {f"static:{s}": {"statics": [j]} for j, s in enumerate(data.static_names)}
    for group, names in (spec.get("groups") or {}).items():
        cols = [data.static_names.index(s) for s in names if s in data.static_names]
        if cols:
            targets[f"group:{group}"] = {"statics": cols}
    for c, row in enumerate(data.channel_names):
        targets[f"row:{row}"] = {"row": c}
    rng = np.random.default_rng(seed + 91)
    base = {m: classification_metrics(y_test, q) for m, q in p.items()}
    for name, target in targets.items():
        drops: dict[str, dict[str, list[float]]] = {m: {"auc": [], "log_loss": []} for m in predictors}
        for _ in range(int(spec.get("shuffles", 20))):
            moved = permuted_test(data, test, rng.permutation(len(test)), **target)
            for m, f in predictors.items():
                found = classification_metrics(y_test, f(moved, test))
                drops[m]["auc"].append(base[m]["auc"] - found["auc"])
                drops[m]["log_loss"].append(found["log_loss"] - base[m]["log_loss"])
        out["permutation"][name] = {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in drops.items()}
    done("permutation")

    # Attributions over cells and statics, on the explained people and baselines run_fold draws.
    att = config["attribution"]
    draw = np.random.default_rng(seed + 2)
    explain = np.sort(draw.choice(len(test), size=min(att["n_explain"], len(test)), replace=False))
    baseline_rows = draw.choice(len(train), size=min(att["n_baselines"], len(train)), replace=False)
    rows, cases = test[explain], y_test[explain] == 1
    observed = data.M[rows]
    P = len(data.static_names)

    def joint_eg(m) -> tuple[np.ndarray, np.ndarray]:
        """EG over cells and statics jointly, on the same explained people, baselines and path seed."""
        img, st, _ = tensors(data, rows, m.scaler)
        b_img, b_st, _ = tensors(data, train, m.scaler)
        cells_attr, static_attr = m.expected_gradients(img, st, b_img[baseline_rows], att["n_samples"], net_seed + 3,
                                                       eg_observed_reference(config),
                                                       static_baselines=b_st[baseline_rows])
        return cells_attr, collapse(static_attr, static_sources(m.scaler, P), P)

    eg_cells, eg_static = joint_eg(model)
    out["attribution"][net] = {"scale": "P(case)", **attribution_totals(eg_cells, eg_static, cases),
                               **attribution_maps(eg_cells, observed, cases)}
    profiles = {net: _profile(eg_cells, eg_static, observed)}
    C, K = data.X.shape[1:]
    for name in comparators(config):
        explain_of = tree_attribution if name.startswith("lightgbm") else linear_attribution
        full = explain_of(fitted[name], data, rows)
        cells_attr, static_attr = full[:, : C * K].reshape(len(rows), C, K), full[:, C * K:]
        out["attribution"][name] = {"scale": "log-odds", **attribution_totals(cells_attr, static_attr, cases),
                                    **attribution_maps(cells_attr, observed, cases)}
        profiles[name] = _profile(cells_attr, static_attr, observed)
    out["rank_agreement"] = {f"{net}-{name}": rank_agreement(profiles[net], profiles[name]) for name in comparators(config)}
    done("attribution")

    # D59's controls, on repeat 0 only (each costs a refit or a re-draw per fold): their EG mass must stay small.
    if run_controls:
        controls = {}
        if config["sanity"].get("param_random", True):
            controls["param_random"] = control_check((eg_cells, eg_static), joint_eg(model.randomised(net_seed + 4)),
                                                     observed)
        shuffled = np.random.default_rng(seed + 5).permutation(data.y[train])
        shuffled_model = fit_ensemble(data, train, net, hyper, config, net_seed + 6, y_override=shuffled)
        controls["label_random"] = control_check((eg_cells, eg_static), joint_eg(shuffled_model), observed)
        out["controls"] = controls
        done("controls")
    return out


def summarise_statics(cells: list[tuple[dict, Any]], config: dict[str, Any], report, data: ChronicDataset) -> dict[str, Any]:
    n_train, n_test = _sizes(cells)
    results = [r for _, r in cells]
    net = primary(config)
    models = list(results[0]["metrics"])
    out: dict[str, Any] = {"models": models, "cells": len(cells),
                           "metrics_mean": {m: {k: float(np.mean([r["metrics"][m][k] for r in results]))
                                                for k in results[0]["metrics"][m]} for m in models}}
    # Sex flip: the mean over cells of each cell's summary, and the corrected t of its mean effect.
    flip = {}
    for m in models:
        stats = {k: float(np.nanmean([r["flip"][m][k] for r in results])) for k in results[0]["flip"][m]}
        flip[m] = {**stats, "mean_effect": corrected_t(np.array([r["flip"][m]["mean"] for r in results]), n_train, n_test)}
    choices = sorted({str(r["hyperparameters"][net].get("statics", "head")) for r in results})
    flip[f"{net}_by_statics"] = {c: {"cells": sum(1 for r in results if str(r["hyperparameters"][net].get("statics", "head")) == c),
                                     **{k: float(np.nanmean([r["flip"][net][k] for r in results
                                                            if str(r["hyperparameters"][net].get("statics", "head")) == c]))
                                        for k in ("mean", "sd", "q10", "q90")}} for c in choices}
    out["flip"] = flip
    repeats = [record["repeat"] for record, _ in cells]
    known = [r.get("flip_known", 0) for r in results]
    out["flip_known_per_repeat"] = report.count(min(sum(k for k, rr in zip(known, repeats) if rr == q)
                                                    for q in set(repeats)))
    out["flip_note"] = "people with sex recorded only: a missing value cannot be flipped"
    out["permutation"] = {target: {m: {k: corrected_t(np.array([r["permutation"][target][m][k] for r in results]),
                                                      n_train, n_test) for k in ("auc", "log_loss")} for m in models}
                          for target in results[0]["permutation"]}
    # Attributions: per-person means by group, and the network's maps with D60's suppression.
    attribution = {}
    for m in models:
        found = [r["attribution"][m] for r in results]
        n = {g: sum(f["n"][g] for f in found) for g in ("cases", "controls", "all")}
        # Each repeat explains everyone once, so a person is counted once per repeat: the head count shown is the
        # smallest repeat's, and a group's mean is shown only if every repeat alone reaches min_cell.
        floor = {g: min(sum(f["n"][g] for f, r in zip(found, repeats) if r == k) for k in set(repeats))
                 for g in ("cases", "controls", "all")}
        shares = [f["static_share_mean"] for f in found if np.isfinite(f["static_share_mean"])]
        section: dict[str, Any] = {"scale": found[0]["scale"],
                                   "n_per_repeat": {g: report.count(v) for g, v in floor.items()},
                                   "static_share_mean": float(np.mean(shares)) if shares else None}
        for kind in ("rows_signed", "rows_abs", "statics_signed", "statics_abs"):
            means = {}
            for g in ("cases", "controls", "all"):
                total = np.sum([np.asarray(f[kind][g]) for f in found], axis=0)
                means[g] = (total / n[g]).tolist() if floor[g] >= report.min_cell else None
            if means["cases"] is not None and means["controls"] is not None:
                means["difference"] = (np.array(means["cases"]) - np.array(means["controls"])).tolist()
            section[kind] = means
        if "map" in found[0]:
            maps = {}
            per_repeat: dict[tuple[str, int], np.ndarray] = {}
            for (record, _), f in zip(cells, found):
                for g, c in f["map_count"].items():
                    per_repeat[(g, record["repeat"])] = per_repeat.get((g, record["repeat"]), 0) + np.asarray(c)
            for key in found[0]["map"]:
                kind, g = key.split("/")
                total = np.sum([np.asarray(f["map"][key]) for f in found], axis=0)
                count = np.sum([np.asarray(f["map_count"][g]) for f in found], axis=0)
                floor = np.min([c for (gg, _), c in per_repeat.items() if gg == g], axis=0)
                maps.setdefault(kind, {})[g] = report.mean_map(total, np.where(floor >= report.min_cell, count, 0))
            for groups in maps.values():
                groups["difference"] = _plain_list(np.array(groups["cases"], dtype=float)
                                                   - np.array(groups["controls"], dtype=float))
            section["maps"] = maps
        attribution[m] = section
    out["attribution"] = attribution
    out["attribution_note"] = (
        "EG of the network gives an unobserved cell no mass (its value never moves), while TreeSHAP and the elastic "
        "net's missing indicators credit missingness itself: cell maps and their rank comparisons are therefore over "
        "observed cells only, and static_share_mean is a value-only share for the network but a value-plus-"
        "missingness share for the comparators. The network is on P(case), the comparators on the log odds: only "
        "ranks are compared across models.")
    out["rank_agreement"] = summarise_rank_agreement(results, attribution, config, n_train, n_test)
    controlled = [(record, r["controls"]) for record, r in cells if r.get("controls")]
    if controlled:
        out["controls"] = summarise_controls(controlled)
    out["static_names"] = list(data.static_names)
    out["channel_names"] = list(data.channel_names)
    K = data.X.shape[2]  # each column's age: BCS70's sweeps, or the HRS clock (bin b from 50 + 2b)
    out["bin_ages"] = ([float(a) for a in data.bin_ages] if data.bin_ages is not None
                       else [50.0 + 2 * k for k in range(K)])
    return out


def _plain_list(a: np.ndarray) -> list:
    return [[None if not np.isfinite(v) else float(v) for v in row] for row in np.atleast_2d(a)]


def summarise_rank_agreement(results: list[dict[str, Any]], attribution: dict[str, Any], config: dict[str, Any],
                             n_train: float, n_test: float) -> dict[str, Any]:
    """The network against each comparator: on the population maps and means (everyone, after suppression), and
    per cell-run (each fold's own maps), the mean over cell-runs with its corrected t."""
    net = primary(config)
    out: dict[str, Any] = {"top_share": TOP_SHARE}
    for ref in comparators(config):
        key = f"{net}-{ref}"
        population = None
        a, b = attribution.get(net, {}), attribution.get(ref, {})
        parts = {}
        for name, section in ((net, a), (ref, b)):
            maps = section.get("maps") or {}
            values = {"cells_abs": (maps.get("abs") or {}).get("all"), "cells_signed": (maps.get("signed") or {}).get("all"),
                      **{f"{kind}_{sign}": (section.get(f"{kind}_{sign}") or {}).get("all")
                         for kind in ("rows", "statics") for sign in ("abs", "signed")}}
            parts[name] = None if any(v is None for v in values.values()) else {
                k: np.array(v, dtype=float) for k, v in values.items()}
        if parts[net] is not None and parts[ref] is not None:
            population = rank_agreement(parts[net], parts[ref])
        per_cell = [r["rank_agreement"][key] for r in results if key in r.get("rank_agreement", {})]
        out[key] = {"population": population,
                    "per_cell": {m: corrected_t(np.array([c[m] for c in per_cell], dtype=float), n_train, n_test)
                                 for m in (per_cell[0] if per_cell else {})}}
    return out


def summarise_controls(controlled: list[tuple[dict, Any]]) -> dict[str, Any]:
    """D59's rule over the folds that ran the controls (repeat 0): every fold's mass ratio below
    ``CONTROL_MASS_LIMIT``, for cells, statics and both together; the similarity is reported beside it."""
    out: dict[str, Any] = {"limit": CONTROL_MASS_LIMIT, "folds": sorted({r["fold"] for r, _ in controlled}),
                           "repeats": sorted({r["repeat"] for r, _ in controlled})}
    for tag in dict.fromkeys(t for _, c in controlled for t in c):
        found = [c[tag] for _, c in controlled if tag in c]
        out[tag] = {}
        for kind in ("cells", "statics", "combined"):
            ratio = np.array([f[kind]["mass_ratio"] for f in found], dtype=float)
            similarity = np.array([f[kind]["similarity"] for f in found], dtype=float)
            out[tag][kind] = {
                "mass_ratio_by_fold": [None if not np.isfinite(v) else float(v) for v in ratio],
                "mass_ratio_max": float(np.nanmax(ratio)) if np.isfinite(ratio).any() else None,
                "similarity_by_fold": [None if not np.isfinite(v) else float(v) for v in similarity],
                "similarity_mean": float(np.nanmean(similarity)) if np.isfinite(similarity).any() else None,
                "passes": bool(np.isfinite(ratio).all() and (ratio < CONTROL_MASS_LIMIT).all())}
    return out


# --- dispatch -------------------------------------------------------------------------------------
def run_part(part: str, data: ChronicDataset, train: np.ndarray, test: np.ndarray, fold: int, config: dict[str, Any],
             seed: int, min_cell: int, repeat: int | None = None, progress: Progress = _silent,
             base: dict[str, Any] | None = None, models_out: dict[str, Any] | None = None) -> dict[str, Any]:
    """One cell of ``part``: a nested dict, arrays allowed (they stay in the run directory). ``repeat``: the cell's
    repeat; repeat 0 runs D59's controls in ``statics``. ``base`` (``--base-run``; never for statics): the same
    cell's statics fits, ``{"metrics", "p", "member_p", "hyper", "rnn_path"}``, reused wherever this part would fit
    the same model on the same rows with the same seeds. ``models_out`` (statics): receives the fitted network."""
    if base is not None and part == "statics":
        raise ValueError("statics makes the base fits; it does not reuse them")
    if part in ("time_order", "shared_rows"):
        return run_arms(data, train, test, config, seed, part, progress, base=base)
    if part == "disagreement":
        from utils.data_analysis_04_hrs_chronic_cnn_subgroups import fold_predictions
        found = fold_predictions(data, train, test, config, seed, base=_with_models(base, config, progress))
        return {"p": found["p"], "eg": found["eg"], "hyperparameters": found["hyperparameters"]}
    if part == "life_course":
        from utils.data_analysis_04_hrs_chronic_cnn_patterns import patterns_fold
        return patterns_fold(data, train, test, config, seed, base=base, progress=progress)
    if part == "learning_curve":
        from utils.data_analysis_04_hrs_chronic_cnn_learning_curve import learning_curve_fold
        return {"points": learning_curve_fold(data, fold, train, test, config, seed, progress=progress, base=base)}
    if part == "stability":
        from utils.data_analysis_04_hrs_chronic_cnn_stability import stability_fold
        return stability_fold(data, fold, train, test, config, min_cell, seed=seed,
                              hyper_override=None if base is None else base["hyper"])
    if part == "pathways":
        from utils.data_analysis_04_hrs_chronic_cnn_pathways import fold_maps
        found = fold_maps(data, train, test, config, seed, base=_with_models(base, config, progress))
        return {k: v for k, v in found.items() if k != "baseline_rows"}
    if part == "statics":
        return run_statics(data, train, test, config, seed, run_controls=repeat == 0, progress=progress,
                           models_out=models_out)
    raise ValueError(f"part must be one of {PARTS}, got {part!r}")


def _with_models(base: dict[str, Any] | None, config: dict[str, Any], progress: Progress) -> dict[str, Any] | None:
    """``base`` with the statics ensemble loaded (``models``), for the parts that draw EG maps from it."""
    if base is None:
        return None
    from utils.data_analysis_02_pseudo_image_cnn_model import resolve_device

    start = time.perf_counter()
    model, meta = load_ensemble(base["rnn_path"], resolve_device(config["device"]))
    if json.loads(json.dumps(meta["hyper"])) != base["hyper"][meta["network"]]:
        raise ValueError(f"{base['rnn_path']} holds other hyperparameters than its cell's record")
    progress("base ensemble loaded", time.perf_counter() - start)
    return {**base, "models": {meta["network"]: model}}


def _folds_and_found(group: list[tuple[dict, Any]], tests: dict[tuple[int, int], np.ndarray], n: int):
    folds, found = [], []
    for record, result in group:
        test = tests[(record["repeat"], record["fold"])]
        folds.append((np.setdiff1d(np.arange(n), test), test))
        found.append(result)
    return folds, found


def summarise_part(part: str, data: ChronicDataset, cells: list[tuple[dict, Any]], tests: dict[tuple[int, int], np.ndarray],
                   config: dict[str, Any], report) -> dict[str, Any]:
    """A task's cells reduced to an aggregate section. ``tests``: each (repeat, fold)'s test rows."""
    if part in ("time_order", "shared_rows"):
        return summarise_arms(cells, config)
    if part == "learning_curve":
        return summarise_learning_curve(cells, config)
    if part == "statics":
        return summarise_statics(cells, config, report, data)
    per_repeat = []
    for repeat, group in by_repeat(cells).items():
        folds, found = _folds_and_found(group, tests, data.n)
        if part == "disagreement":
            from utils.data_analysis_04_hrs_chronic_cnn_subgroups import summarise
            per_repeat.append(summarise(data, folds, found, config, report))
        elif part == "life_course":
            from utils.data_analysis_04_hrs_chronic_cnn_patterns import summarise
            per_repeat.append(summarise(data, folds, found, config, report))
        elif part == "stability":
            from utils.data_analysis_04_hrs_chronic_cnn_stability import summarise
            per_repeat.append(summarise(found, config))
        elif part == "pathways":
            from utils.data_analysis_04_hrs_chronic_cnn_pathways import summarise
            per_repeat.append(summarise(data, folds, found, config, report, list(data.channel_domains)))
        else:
            raise ValueError(f"part must be one of {PARTS}, got {part!r}")
    if part == "pathways":  # cluster labels differ between repeats: each repeat in full, never averaged
        return {"repeats": len(per_repeat), "by_repeat": per_repeat}
    return {"repeats": len(per_repeat), "over_repeats": over_repeats(per_repeat),
            "note": "numbers averaged over repeats; a p-value also as the share of repeats below 0.05"}


# --- part 7: the same outcome in both cohorts (reads reports only) -----------------------------------
def cohort_pairs(reports: dict[str, dict[str, Any]], pairs: list[list[str]], config_net: str = "rnn") -> dict[str, Any]:
    """For each (HRS task, BCS70 task) pair, the relative quantities D61 compares, from the secondary reports
    (``reports``: part -> {cohort -> report body}). Raw AUCs are not compared."""
    out: dict[str, Any] = {}
    for hrs_task, bcs_task in pairs:
        row: dict[str, Any] = {}
        for cohort, task in (("hrs", hrs_task), ("bcs70", bcs_task)):
            entry: dict[str, Any] = {"task": task}
            body = reports.get("time_order", {}).get(cohort)
            section = (body or {}).get("tasks", {}).get(task, {}).get("time_order")
            if section:
                entry["gap_original"] = {k: v["auc"] for k, v in section["network_minus_comparator"].items()
                                         if k.startswith("original/")}
                entry["time_order_cost_difference"] = {k: v["auc"] for k, v in section["cost_difference"].items()}
            body = reports.get("learning_curve", {}).get(cohort)
            section = (body or {}).get("tasks", {}).get(task, {}).get("learning_curve")
            if section:
                entry["at_twice_n_gap"] = section["power_law"]["auc"]["at_twice_n_gap"]
            body = reports.get("statics", {}).get(cohort)
            section = (body or {}).get("tasks", {}).get(task, {}).get("statics")
            if section:
                entry["static_share"] = {m: s["static_share_mean"] for m, s in section["attribution"].items()}
            body = reports.get("shared_rows", {}).get(cohort)
            section = (body or {}).get("tasks", {}).get(task, {}).get("shared_rows")
            if section:
                entry["shared_rows_gap"] = {k: v["auc"] for k, v in section["network_minus_comparator"].items()
                                            if k.startswith("shared_rows/")}
            row[cohort] = entry
        out[f"{hrs_task} ~ {bcs_task}"] = row
    return out


# --- figures ----------------------------------------------------------------------------------------
def static_band_figure(section: dict[str, Any], style: dict[str, Any], title: str, network: str = "rnn",
                       group: str = "difference"):
    """The network's signed EG map (cases minus controls) with the statics as a band below it: each static one
    cell spanning every bin, on the map's colour scale, its value printed in it. A margin column on the right holds
    each image row's per-person total over bins and each static's attribution, on a scale of their own, so a static
    is compared with a whole row rather than one cell."""
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.figure import Figure

    att = section["attribution"][network]
    cells = np.array(att["maps"]["signed"][group], dtype=float)
    rows_total = np.array(att["rows_signed"].get(group) or np.full(cells.shape[0], np.nan), dtype=float)
    statics = np.array(att["statics_signed"].get(group) or np.full(len(section["static_names"]), np.nan), dtype=float)
    channel_names, static_names = section["channel_names"], section["static_names"]
    C, K = cells.shape
    P = len(static_names)
    limit = float(np.nanmax(np.abs(np.concatenate([cells.ravel(), statics])))) or 1e-9
    margin_limit = float(np.nanmax(np.abs(np.concatenate([rows_total, statics])))) or 1e-9
    cmap = style.get("diverging_cmap", "RdBu_r")
    norm, margin_norm = TwoSlopeNorm(0, -limit, limit), TwoSlopeNorm(0, -margin_limit, margin_limit)
    fig = Figure(figsize=(12, 0.24 * (C + P) + 1.6), dpi=style.get("dpi", 150))
    grid = fig.add_gridspec(2, 3, height_ratios=[C, P], width_ratios=[K, 1.2, 0.35], hspace=0.06, wspace=0.05,
                            top=0.94, bottom=0.07, left=0.16, right=0.93)

    def label(ax, x, y, v, scale_limit, fmt):
        dark = abs(v) > 0.6 * scale_limit
        ax.text(x, y, fmt(v), ha="center", va="center", fontsize=7, color="white" if dark else "black")
    ax_map, ax_band = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])
    ax_rows, ax_static = fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
    missing = style.get("missing_color", "#B7B7B7")
    for ax in (ax_map, ax_band, ax_rows, ax_static):
        ax.set_facecolor(missing)
    mesh = ax_map.imshow(np.ma.masked_invalid(cells), aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)
    ax_map.set_yticks(range(C), channel_names, fontsize=7)
    ax_map.set_xticks([])
    ax_band.imshow(np.ma.masked_invalid(statics[:, None]), aspect="auto", interpolation="nearest", cmap=cmap, norm=norm,
                   extent=(-0.5, K - 0.5, P - 0.5, -0.5))
    for j, v in enumerate(statics):
        if np.isfinite(v):
            label(ax_band, (K - 1) / 2, j, v, limit, lambda x: f"{x:+.2g}")
    ax_band.set_yticks(range(P), static_names, fontsize=7)
    ages = section.get("bin_ages") or list(range(K))
    ax_band.set_xlabel("age at the start of the column", fontsize=8)
    ax_band.set_xticks(range(K), [f"{a:g}" for a in ages])
    ax_band.tick_params(axis="x", labelsize=7)
    ax_band.spines["top"].set_color(style.get("separator_color", "#E5E5E5"))
    ax_band.spines["top"].set_linewidth(3)
    ax_rows.imshow(np.ma.masked_invalid(rows_total[:, None]), aspect="auto", interpolation="nearest", cmap=cmap,
                   norm=margin_norm)
    ax_static.imshow(np.ma.masked_invalid(statics[:, None]), aspect="auto", interpolation="nearest", cmap=cmap,
                     norm=margin_norm)
    for ax, values in ((ax_rows, rows_total), (ax_static, statics)):
        ax.set_xticks([])
        ax.set_yticks([])
        for j, v in enumerate(values):
            if np.isfinite(v):
                label(ax, 0, j, v, margin_limit, lambda x: f"{x:+.1g}")
    ax_rows.set_title("row total", fontsize=8)
    cax = fig.add_subplot(grid[:, 2])
    fig.colorbar(mesh, cax=cax).set_label(f"EG on P(case), {group}", fontsize=8)
    fig.suptitle(title, fontsize=11)
    return fig


def gap_forest(section: dict[str, Any], title: str, key: str = "cost_difference", metric: str = "auc", style=None):
    """Each entry of an arms section's ``key`` with its 95% corrected-t interval, against zero."""
    from matplotlib.figure import Figure

    found = section[key]
    labels = list(found)
    fig = Figure(figsize=(9, 0.35 * len(labels) + 1.4), dpi=(style or {}).get("dpi", 150))
    ax = fig.add_subplot()
    ys = np.arange(len(labels))[::-1]
    colour = ((style or {}).get("series_colors") or (style or {}).get("colors") or ["#416FA0"])[0]
    for y, label in zip(ys, labels):
        g = found[label][metric]
        if "ci95" in g:
            ax.plot(g["ci95"], [y, y], color=colour, linewidth=1.5)
        ax.plot(g["mean"], y, "o", color=colour, markersize=4)
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set_yticks(ys, labels, fontsize=7)
    ax.set_xlabel(f"{metric} difference (corrected-t 95%)", fontsize=8)
    ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    return fig
