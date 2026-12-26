"""Life patterns and predictability: accumulation of risk factors, and sudden changes in a sensitive period (D55).

Owned by ``04_hrs_chronic_cnn.py patterns`` (HRS) and ``05_bcs70_cnn.py patterns`` (BCS70). One pass over the run's
outer folds and seeds: the benchmarks in ``patterns.benchmarks`` and every network (``networks`` plus
``patterns.extra_networks``, e.g. the D53 records GRU) are fitted on each training fold and give each test person an
out-of-fold P(case). The CNN and RNN keep the run's seeds, so their overall AUC should reproduce the run's. Per-person
arrays stay on the machine (D22); the report holds group means over at least ``min_cell`` cases and controls.

People are grouped from their image, never from a model's errors (D34):

* **Accumulation.** Each risk factor is a row and a rule: ``at_least`` / ``at_most`` a raw value, or the ``top`` /
  ``bottom`` share of the cohort at each age (for rows whose instrument changes between sweeps). It marks each observed
  cell exposed or not. A factor is *persistent* when exposed in at least ``persistent_share`` of its observed cells. A
  person's accumulation level is the number of persistent factors (0, 1, ..., ``levels`` and over), among people with
  at least ``min_factors_observed`` factors observed at all.
* **Events.** A sudden change: a row moves by at least ``rise`` / ``fall`` from its previous observed value (raw
  units, or SD of the cohort at each age with ``scale: z``), dated at the later observation. Per event and age window
  (``windows``, ``[lo, hi)`` on the column ages): ``in_<window>`` (an event there) and ``none`` (2+ observations of the
  row, no event); for the window named ``sensitive``, ``sensitive_only`` and ``outside_only``. ``any`` pools the events.

Per group and model: ROC AUC; F1, precision and recall of a flag that marks, in each test fold, the share of people
with the highest predicted risk equal to the training fold's prevalence (the same flags for every group, so a group's
F1 also depends on its rate); the observed rate against the mean predicted risk (O - E), the mean *concordance* of its cases and
of its controls (each person against the whole test fold's other class, so it traces where the model ranks them among
everyone), and the AUC within the group. Per network and comparator, fold-paired gaps in those. Per contrast (a level
against 0, a window against ``none``, ``sensitive_only`` against ``outside_only``) the difference between the two groups'
gaps, fold-paired, with Holm over the contrasts of each network, comparator and metric; and each model's O - E
difference (does it miss the extra risk the pattern carries?). If a network reads timing that the summary benchmarks
cannot, its gap should be larger in the event groups than in ``none``; if the summaries carry accumulation, the
accumulation levels should leave it nothing.
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from utils.data_analysis_04_hrs_chronic_cnn import household_folds
from utils.data_analysis_04_hrs_chronic_cnn_benchmarks import fit_benchmarks
from utils.data_analysis_04_hrs_chronic_cnn_comparisons import _networks, paired_gap
from utils.data_analysis_04_hrs_chronic_cnn_subgroups import concordance, holm
from utils.shared_hrs_chronic import AGE_AT_FIRST_BIN, YEARS_PER_BIN, ChronicDataset

METRICS = ("auc", "f1", "conc_cases", "conc_controls")


# --- groups from the image (stay local) -----------------------------------------------------------
def column_ages(data: ChronicDataset) -> np.ndarray:
    """Age at the start of each image column: the BCS70 sweep ages, or the HRS two-year bins from 50."""
    if data.bin_ages is not None:
        return np.asarray(data.bin_ages, dtype=float)
    return AGE_AT_FIRST_BIN + YEARS_PER_BIN * np.arange(data.X.shape[2], dtype=float)


def _values(data: ChronicDataset, row: str, scale: str = "raw") -> np.ndarray:
    """(n, K) a row's observed values, NaN elsewhere; with ``scale='z'``, SD from the cohort mean at each column."""
    k = data.channel_names.index(row)
    x = np.where(data.M[:, k], data.X[:, k], np.nan)
    if scale == "z":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a column nobody observed
            mean, sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
        x = (x - mean) / np.where(sd > 0, sd, np.nan)
    elif scale != "raw":
        raise ValueError(f"scale must be raw or z, got {scale!r}")
    return x


def exposure(data: ChronicDataset, rule: dict[str, Any]) -> np.ndarray:
    """(n, K) 1 where a risk factor's rule holds in an observed cell, 0 where it does not, NaN where unobserved."""
    x = _values(data, rule["row"])
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns in nanquantile
        if "at_least" in rule:
            hit = x >= rule["at_least"]
        elif "at_most" in rule:
            hit = x <= rule["at_most"]
        elif "top" in rule:
            hit = x >= np.nanquantile(x, 1 - rule["top"], axis=0)
        elif "bottom" in rule:
            hit = x <= np.nanquantile(x, rule["bottom"], axis=0)
        else:
            raise ValueError(f"a risk factor needs at_least, at_most, top or bottom: {rule}")
    return np.where(np.isnan(x), np.nan, hit.astype(float))


def accumulation(data: ChronicDataset, spec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Per person: the number of persistent factors, whether enough factors were observed, and each factor's flag."""
    persistent, observed = {}, []
    for name, rule in spec["factors"].items():
        e = exposure(data, rule)
        seen = np.isfinite(e).sum(axis=1)
        share = np.nansum(e, axis=1) / np.maximum(seen, 1)
        persistent[name] = (seen > 0) & (share >= spec["persistent_share"])
        observed.append(seen > 0)
    count = np.sum(list(persistent.values()), axis=0)
    enough = np.sum(observed, axis=0) >= spec["min_factors_observed"]
    return count, enough, persistent


def change_events(data: ChronicDataset, rule: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """(n, K) True where the row moved by the rule's size from its previous observed value; (n,) 2+ observations."""
    if ("rise" in rule) == ("fall" in rule):
        raise ValueError(f"an event needs exactly one of rise or fall: {rule}")
    x = _values(data, rule["row"], rule.get("scale", "raw"))
    seen = np.isfinite(x)
    K = x.shape[1]
    last = np.maximum.accumulate(np.where(seen, np.arange(K), -1), axis=1)  # latest observed column so far
    previous = np.concatenate([np.full((len(x), 1), -1), last[:, :-1]], axis=1)  # strictly before each column
    step = np.where(seen & (previous >= 0), x - np.take_along_axis(x, np.maximum(previous, 0), axis=1), np.nan)
    with np.errstate(invalid="ignore"):
        hit = step <= -rule["fall"] if "fall" in rule else step >= rule["rise"]
    return hit & np.isfinite(step), seen.sum(axis=1) >= 2


def pattern_groups(data: ChronicDataset, spec: dict[str, Any]) -> tuple[dict[str, np.ndarray], list[tuple[str, str]],
                                                                       dict[str, Any]]:
    """The groups as name -> mask, the contrasts as (group, reference) pairs, and raw counts for the report."""
    groups: dict[str, np.ndarray] = {}
    contrasts: list[tuple[str, str]] = []
    counts: dict[str, Any] = {}
    acc = spec.get("accumulation")
    if acc:
        count, enough, persistent = accumulation(data, acc)
        top = acc["levels"]
        for level in range(top + 1):
            name = f"accumulation/{level}+" if level == top else f"accumulation/{level}"
            groups[name] = enough & ((count >= level) if level == top else (count == level))
            if level:
                contrasts.append((name, "accumulation/0"))
        counts["accumulation"] = {"enough_factors_observed": int(enough.sum()),
                                  "persistent": {k: int((v & enough).sum()) for k, v in persistent.items()}}
    events = spec.get("events")
    if events:
        ages = column_ages(data)
        windows = {w: (ages >= lo) & (ages < hi) for w, (lo, hi) in spec["windows"].items()}
        sensitive = spec.get("sensitive")
        if sensitive is not None and sensitive not in windows:
            raise ValueError(f"sensitive window {sensitive!r} is not one of {list(windows)}")
        hits, eligible = {}, {}
        for name, rule in events.items():
            hits[name], eligible[name] = change_events(data, rule)
        hits["any"] = np.logical_or.reduce(list(hits.values()))
        eligible["any"] = np.logical_or.reduce(list(eligible.values()))
        counts["windows"] = {w: [float(a) for a in ages[cols]] for w, cols in windows.items()}
        for name in [*events, "any"]:
            h, e, base = hits[name], eligible[name], f"events/{name}"
            groups[f"{base}/none"] = e & ~h.any(axis=1)
            for w, cols in windows.items():
                groups[f"{base}/in_{w}"] = e & h[:, cols].any(axis=1)
                contrasts.append((f"{base}/in_{w}", f"{base}/none"))
            if sensitive is not None:
                inside, outside = h[:, windows[sensitive]].any(axis=1), h[:, ~windows[sensitive]].any(axis=1)
                groups[f"{base}/sensitive_only"] = e & inside & ~outside
                groups[f"{base}/outside_only"] = e & outside & ~inside
                contrasts.append((f"{base}/sensitive_only", f"{base}/outside_only"))
    return groups, contrasts, counts


# --- per fold: out-of-fold predictions (stay local) -----------------------------------------------
def pattern_networks(config: dict[str, Any]) -> dict[str, Any]:
    """The run's networks first (so they keep the run's seeds), then the extra ones.

    An extra network the run already fits (records, once it is a main network) is fitted once, as
    the run's; an extra of the same name with another specification is refused, not overwritten.
    """
    out = dict(config["networks"])
    for name, spec in (config["patterns"].get("extra_networks") or {}).items():
        if name in out and out[name] != spec:
            raise ValueError(f"patterns.extra_networks.{name} differs from networks.{name}; rename one")
        out.setdefault(name, spec)
    return out


def patterns_fold(data: ChronicDataset, train: np.ndarray, test: np.ndarray, config: dict[str, Any],
                  seed: int, base: dict[str, Any] | None = None, progress=None) -> dict[str, Any]:
    """Every benchmark's and network's P(case) on ``test``, with the run's seeds. ``base`` (D61, ``--base-run``):
    ``{"p", "hyper"}`` of the same cell's statics fits; a model found there is not refitted. ``progress(stage,
    seconds)``, if given, hears the benchmarks' and the networks' ends."""
    spec = config["patterns"]
    base_p, base_hyper = (base or {}).get("p", {}), (base or {}).get("hyper", {})
    start = time.perf_counter()
    missing = [b for b in spec["benchmarks"] if b not in base_p]
    p: dict[str, np.ndarray] = {}
    if missing:
        inner = household_folds(data.y[train], data.household[train], config["inner_folds"], seed + 7)
        p, _, _ = fit_benchmarks(data, train, test, config, seed, inner, only=tuple(missing))
    p.update({b: base_p[b] for b in spec["benchmarks"] if b in base_p})
    if progress:
        progress(f"benchmarks ({len(spec['benchmarks']) - len(missing)} reused)", time.perf_counter() - start)
    start = time.perf_counter()
    networks = pattern_networks(config)
    reused = {n: base_p[n] for n in networks if n in base_p and n in base_hyper}
    p_net, hyper = _networks(data, train, test, {**config, "networks": {n: v for n, v in networks.items()
                                                                        if n not in reused}}, seed)
    p_net.update(reused)
    hyper.update({n: base_hyper[n] for n in reused})
    if progress:
        progress(f"networks ({len(reused)} reused)", time.perf_counter() - start)
    return {"p": {**p, **{n: p_net[n] for n in networks}}, "hyperparameters": {n: hyper[n] for n in networks}}


# --- summary -------------------------------------------------------------------------------------
def flags(y: np.ndarray, p: np.ndarray, fold: np.ndarray, prevalence: dict[int, float]) -> np.ndarray:
    """Per test fold, 1 for the top ``prevalence[fold]`` share of predicted risk (ties at the cut flagged)."""
    out = np.zeros(len(y), dtype=int)
    for f, share in prevalence.items():
        m = fold == f
        out[m] = p[m] >= np.quantile(p[m], 1 - share)
    return out


def _per_fold(mask: np.ndarray, y: np.ndarray, p: dict[str, np.ndarray], conc: dict[str, np.ndarray],
              fold: np.ndarray, models: list[str], min_cell: int,
              flag: dict[str, np.ndarray]) -> dict[int, dict[str, dict[str, float]]]:
    """Per fold with ``min_cell`` cases and controls in the group: each model's O - E parts, concordances, AUC, F1."""
    case = y == 1
    out = {}
    for f in np.unique(fold):
        g = mask & (fold == f)
        if (g & case).sum() < min_cell or (g & ~case).sum() < min_cell:
            continue
        out[int(f)] = {m: {"observed": float(y[g].mean()), "predicted": float(p[m][g].mean()),
                           "conc_cases": float(conc[m][g & case].mean()),
                           "conc_controls": float(conc[m][g & ~case].mean()),
                           "auc": float(roc_auc_score(y[g], p[m][g])),
                           "f1": float(f1_score(y[g], flag[m][g], zero_division=0))} for m in models}
    return out


def _gap(per: dict[int, dict], net: str, ref: str, metric: str, folds: list[int]) -> np.ndarray:
    return np.array([per[f][net][metric] - per[f][ref][metric] for f in folds])


def _oe(per: dict[int, dict], model: str, folds: list[int]) -> np.ndarray:
    return np.array([per[f][model]["observed"] - per[f][model]["predicted"] for f in folds])


def describe(mask: np.ndarray, per: dict[int, dict], y: np.ndarray, p: dict[str, np.ndarray],
             conc: dict[str, np.ndarray], models: list[str], networks: list[str], comparators: list[str],
             report, flag: dict[str, np.ndarray], n_folds: int) -> dict[str, Any]:
    """A group's size, rate, each model's O - E, concordances, AUC and F1, its per-fold AUC and F1 (group-level
    aggregates over ``min_cell``+ cases and controls, so any pair of models can be compared fold by fold), and each
    network's gaps.

    Fold-paired statistics (per-fold AUC and F1, the O - E interval, the gaps) only when every one of the
    ``n_folds`` folds has ``min_cell`` cases and controls in the group (``complete_folds``, D59). Keeping only
    the folds that pass would keep the folds with more cases than average, which biases O - E upward on a
    small group and leaves a 1-2 df interval. Every group that passes ``min_cell`` overall gets the pooled
    ``oe_pooled`` (observed rate minus mean predicted risk) instead, with no interval.
    """
    case = y == 1
    out: dict[str, Any] = {"n": report.count(int(mask.sum())), "cases": report.count(int((mask & case).sum()))}
    if (mask & case).sum() < report.min_cell or (mask & ~case).sum() < report.min_cell:
        return out
    complete = len(per) == n_folds
    folds = sorted(per) if complete else []
    out["rate"] = float(y[mask].mean())
    out["folds"] = len(per)
    out["complete_folds"] = complete
    out["models"] = {m: {"mean_p": float(p[m][mask].mean()), "auc": float(roc_auc_score(y[mask], p[m][mask])),
                         "conc_cases": float(conc[m][mask & case].mean()),
                         "conc_controls": float(conc[m][mask & ~case].mean()),
                         "f1": float(f1_score(y[mask], flag[m][mask], zero_division=0)),
                         "precision": float(precision_score(y[mask], flag[m][mask], zero_division=0)),
                         "recall": float(recall_score(y[mask], flag[m][mask], zero_division=0)),
                         "flagged": float(flag[m][mask].mean()),
                         "oe_pooled": float(y[mask].mean() - p[m][mask].mean()),
                         **({"fold": {metric: [per[f][m][metric] for f in folds] for metric in ("auc", "f1")}}
                            if complete else {}),
                         **({"oe": paired_gap([per[f][m]["observed"] for f in folds],
                                              [per[f][m]["predicted"] for f in folds])} if len(folds) > 1 else {})}
                     for m in models}
    if len(folds) > 1:
        out["gaps"] = {net: {ref: {metric: paired_gap(_gap(per, net, ref, metric, folds), np.zeros(len(folds)))
                                   for metric in METRICS} for ref in comparators if ref != net} for net in networks}
    return out


def contrast(per_a: dict[int, dict], per_b: dict[int, dict], models: list[str], networks: list[str],
             comparators: list[str], n_folds: int) -> dict[str, Any]:
    """Group a minus group b over the folds, each network's gaps and each model's O - E: only when both groups
    pass ``min_cell`` in every fold (D59), so no fold is kept for having more cases than average."""
    folds = sorted(set(per_a) & set(per_b))
    out: dict[str, Any] = {"folds": len(folds), "complete_folds": len(folds) == n_folds}
    if len(folds) < n_folds or len(folds) < 2:
        return out
    out["gaps"] = {net: {ref: {metric: paired_gap(_gap(per_a, net, ref, metric, folds), _gap(per_b, net, ref, metric, folds))
                               for metric in METRICS} for ref in comparators if ref != net} for net in networks}
    out["oe"] = {m: paired_gap(_oe(per_a, m, folds), _oe(per_b, m, folds)) for m in models}
    return out


def summarise(data: ChronicDataset, folds: list[tuple[np.ndarray, np.ndarray]], found: list[dict[str, Any]],
              config: dict[str, Any], report) -> dict[str, Any]:
    """Assemble the out-of-fold arrays and reduce them to group summaries (the only thing reported)."""
    spec = config["patterns"]
    networks = list(pattern_networks(config))
    models = [*spec["benchmarks"], *networks]
    comparators = list(spec["comparators"])
    y = data.y.astype(int)
    fold = np.empty(data.n, int)
    p = {m: np.empty(data.n) for m in models}
    conc = {m: np.empty(data.n) for m in models}
    for f, ((_, test), result) in enumerate(zip(folds, found)):
        fold[test] = f
        for m in models:
            p[m][test] = result["p"][m]
            conc[m][test] = concordance(y[test], result["p"][m])

    prevalence = {f: float(y[train].mean()) for f, (train, _) in enumerate(folds)}
    flag = {m: flags(y, p[m], fold, prevalence) for m in models}
    groups, pairs, counts = pattern_groups(data, spec)
    k = report.min_cell
    everyone = np.ones(data.n, dtype=bool)
    per = {name: _per_fold(mask, y, p, conc, fold, models, k, flag) for name, mask in {"all": everyone, **groups}.items()}
    out: dict[str, Any] = {
        "models": models, "networks": networks, "comparators": comparators, "primary": spec["primary"],
        "sensitive": spec.get("sensitive"), "gap_models": spec.get("gap_models"),
        "flag_share": prevalence,
        "auc": {m: float(np.mean([roc_auc_score(y[fold == f], p[m][fold == f]) for f in range(len(folds))]))
                for m in models},
        "definitions": {"accumulation": spec.get("accumulation"), "events": spec.get("events"),
                        "windows": spec.get("windows"), "column_ages": counts.get("windows")},
        "hyperparameters": [r["hyperparameters"] for r in found],
    }
    if "accumulation" in counts:
        acc = counts["accumulation"]
        out["accumulation_counts"] = {"enough_factors_observed": report.count(acc["enough_factors_observed"]),
                                      "persistent": report.counts(acc["persistent"])}
    out["all"] = describe(everyone, per["all"], y, p, conc, models, networks, comparators, report, flag, len(folds))
    out["groups"] = {name: describe(mask, per[name], y, p, conc, models, networks, comparators, report, flag,
                                    len(folds)) for name, mask in groups.items()}
    bins_seen = data.M.any(axis=1).sum(axis=1)  # events are easier to see with more observations
    for name, mask in {"all": everyone, **groups}.items():
        if mask.sum() >= k:
            (out["all"] if name == "all" else out["groups"][name])["observed_bins"] = float(bins_seen[mask].mean())
    compared = {f"{a} vs {b}": {"group": a, "reference": b,
                                **contrast(per[a], per[b], models, networks, comparators, len(folds))}
                for a, b in pairs}
    for net in networks:  # Holm over the contrasts of each network, comparator and metric
        for ref in comparators:
            for metric in METRICS:
                found_p = {name: c["gaps"][net][ref][metric]["p"] for name, c in compared.items()
                           if ref in c.get("gaps", {}).get(net, {})}
                for name, value in holm(found_p).items():
                    compared[name]["gaps"][net][ref][metric]["p_holm"] = value
    out["contrasts"] = compared
    return out


# --- figures --------------------------------------------------------------------------------------
def _title(section: dict[str, Any]) -> str:
    d = section["dataset"]
    return d.get("title", d.get("condition", ""))


def _num(v: Any) -> float:
    return float(v) if isinstance(v, (int, float)) else float("nan")


def accumulation_figure(section: dict[str, Any], style: dict[str, Any]):
    """Left: observed rate and each model's mean predicted risk by accumulation level. Right: each network minus the
    primary comparator, AUC within the level (fold-paired 95%)."""
    from matplotlib.figure import Figure

    s = section["summary"]
    names = [g for g in s["groups"] if g.startswith("accumulation/")]
    fig = Figure(figsize=(style["figsize"][0], style["figsize"][1] * 0.8), dpi=style["dpi"])
    left, right = fig.subplots(1, 2)
    colors = style["series_colors"]
    x = np.arange(len(names))
    rate = [_num(s["groups"][g].get("rate")) for g in names]
    left.plot(x, rate, "k-o", label="observed", linewidth=2)
    for i, m in enumerate(s["models"]):
        left.plot(x, [_num(s["groups"][g].get("models", {}).get(m, {}).get("mean_p")) for g in names], "--",
                  marker=".", color=colors[i % len(colors)], label=m)
    labels = [f"{g.split('/', 1)[1]}\n(n {s['groups'][g]['n']})" for g in names]
    left.set_xticks(x, labels, fontsize=style["legend_fs"])
    left.set_xlabel("persistent risk factors", fontsize=style["label_fs"])
    left.set_ylabel("risk", fontsize=style["label_fs"])
    left.legend(fontsize=style["legend_fs"] * 0.8)
    ref = s["primary"]
    for i, net in enumerate(s["networks"]):
        offset, label = (i - (len(s["networks"]) - 1) / 2) * 0.12, net
        for j, g in enumerate(names):
            gap = s["groups"][g].get("gaps", {}).get(net, {}).get(ref, {}).get("auc")
            if gap:
                right.errorbar(j + offset, gap["mean"], yerr=[[gap["mean"] - gap["lo"]], [gap["hi"] - gap["mean"]]],
                               fmt="o", color=colors[i % len(colors)], capsize=2, label=label)
                label = None
    right.axhline(0, color="#888888", linewidth=0.8)
    right.set_xticks(x, labels, fontsize=style["legend_fs"])
    right.set_ylabel(f"AUC within the level, network - {ref}", fontsize=style["label_fs"])
    if right.get_legend_handles_labels()[0]:
        right.legend(fontsize=style["legend_fs"])
    fig.suptitle(f"Accumulation: {_title(section)}", fontsize=style["title_fs"])
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def events_figure(section: dict[str, Any], style: dict[str, Any], metric: str = "auc"):
    """Forest: per event and window, each network's gap to the primary comparator there minus in ``none`` (or
    sensitive only minus outside only); large markers where Holm p < 0.05."""
    from matplotlib.figure import Figure

    s = section["summary"]
    names = [c for c in s["contrasts"] if c.startswith("events/")]
    fig = Figure(figsize=(style["figsize"][0] * 0.75, max(4, 0.24 * len(names) + 1.5)), dpi=style["dpi"])
    ax = fig.subplots()
    colors = style["series_colors"]
    ref = s["primary"]
    for i, net in enumerate(s["networks"]):
        offset, label = (i - (len(s["networks"]) - 1) / 2) * 0.22, net
        for j, name in enumerate(names):
            g = s["contrasts"][name].get("gaps", {}).get(net, {}).get(ref, {}).get(metric)
            if not g:
                continue
            strong = g.get("p_holm") is not None and g["p_holm"] < 0.05
            ax.errorbar(g["mean"], j + offset, xerr=[[g["mean"] - g["lo"]], [g["hi"] - g["mean"]]], fmt="o",
                        color=colors[i % len(colors)], markersize=7 if strong else 4, capsize=2, label=label)
            label = None
    ax.axvline(0, color="#888888", linewidth=0.8)
    group_n = {n: s["groups"][s["contrasts"][n]["group"]]["n"] for n in names}
    ax.set_yticks(range(len(names)), [f"{n.removeprefix('events/')}  (n {group_n[n]})" for n in names],
                  fontsize=style["legend_fs"] * 0.85)
    ax.invert_yaxis()
    ax.set_xlabel(f"{metric}: (network - {ref}) in the group minus in its reference (fold-paired 95%)",
                  fontsize=style["label_fs"])
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=style["legend_fs"])
    fig.suptitle(f"Events by age window: {_title(section)} (sensitive: {s.get('sensitive')}; large: Holm p < 0.05)",
                 fontsize=style["title_fs"])
    fig.tight_layout()
    return fig


# Fixed colours by model, never by rank (dataviz reference palette, light mode; each panel's set validated).
MODEL_COLORS = {"logistic_static": "#257de0", "lightgbm_static": "#ec4647", "logistic_summary": "#6a4ce2",
                "lightgbm_summary": "#f47230", "lightgbm_cells": "#00b894", "cnn": "#f2a600", "rnn": "#ee7fac",
                "records": "#008a17"}
MODEL_LABELS = {"logistic_static": "logistic, fixed traits", "lightgbm_static": "LightGBM, fixed traits",
                "logistic_summary": "logistic, summaries", "lightgbm_summary": "LightGBM, summaries",
                "lightgbm_cells": "LightGBM, cells", "cnn": "CNN", "rnn": "RNN", "records": "records GRU"}
METRIC_LABELS = {"auc": "ROC AUC", "f1": "F1 (top share flagged = training prevalence)"}


def model_gap(group: dict[str, Any], model: str, reference: str, metric: str) -> dict[str, float] | None:
    """``model - reference`` in ``metric`` within a group, fold-paired (mean, 95% t interval), from its per-fold values."""
    models = group.get("models", {})
    if model not in models or reference not in models or not group.get("complete_folds"):
        return None
    return paired_gap(models[model]["fold"][metric], models[reference]["fold"][metric])


def gap_figure(section: dict[str, Any], style: dict[str, Any], metric: str = "auc"):
    """Per pattern family, each shown model minus the reference (the primary comparator) within every group, with
    fold-paired 95% intervals. Two panels per family on their own scales: models on the fixed traits only, and the
    image-based models; the scales are shared down each column."""
    from matplotlib.figure import Figure

    s = section["summary"]
    reference = s["primary"]
    blocks = s.get("gap_models") or {"fixed traits": [m for m in s["models"] if m.endswith("_static")],
                                     "image-based": list(s["networks"])}
    blocks = {k: [m for m in v if m in s["models"]] for k, v in blocks.items()}
    families: dict[str, list[str]] = {"everyone": ["all"]}
    groups = {"all": s["all"], **s["groups"]}
    for g, d in s["groups"].items():
        if d.get("complete_folds"):
            fam = "accumulation" if g.startswith("accumulation/") else g.split("/")[1]
            families.setdefault(fam, []).append(g)
    gaps = {(g, m): model_gap(groups[g], m, reference, metric) for names in families.values() for g in names
            for ms in blocks.values() for m in ms}
    limits = {}
    for block, ms in blocks.items():
        ends = [v for (g, m), x in gaps.items() if x and m in ms for v in (x["lo"], x["hi"])]
        lo, hi = (min(ends + [0.0]), max(ends + [0.0])) if ends else (-0.05, 0.05)
        pad = 0.05 * (hi - lo or 0.1)
        limits[block] = (lo - pad, hi + pad)
    heights = [len(v) + 0.6 for v in families.values()]
    fig = Figure(figsize=(12, 0.34 * sum(heights) + 1.8), dpi=style["dpi"])
    axes = fig.subplots(len(families), len(blocks), squeeze=False, gridspec_kw={"height_ratios": heights})
    for r, (fam, names) in enumerate(families.items()):
        for c, (block, ms) in enumerate(blocks.items()):
            ax = axes[r, c]
            step = 0.8 / max(len(ms), 1)
            for i, m in enumerate(ms):
                for j, g in enumerate(names):
                    x = gaps[(g, m)]
                    if not x:
                        continue
                    y = j + (i - (len(ms) - 1) / 2) * step
                    ax.barh(y, x["mean"], height=step * 0.8, color=MODEL_COLORS.get(m, "#888888"),
                            label=MODEL_LABELS.get(m, m) if (r == 0 and j == 0) else None)
                    ax.errorbar(x["mean"], y, xerr=[[x["mean"] - x["lo"]], [x["hi"] - x["mean"]]], fmt="none",
                                ecolor="#333333", elinewidth=0.8, capsize=1.5)
            ax.axvline(0, color="#333333", linewidth=0.8)
            ax.set_xlim(*limits[block])
            ax.set_ylim(len(names) - 0.5, -0.5)
            ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="x", labelsize=7)
            if c == 0:
                labels = [f"{g.split('/')[-1].replace('_', ' ')}  (n {groups[g]['n']}, {groups[g]['cases']} cases)"
                          for g in names]
                ax.set_yticks(range(len(names)), labels, fontsize=7.5)
                ax.set_title(fam.replace("_", " "), fontsize=9, loc="left", fontweight="bold")
            else:
                ax.set_yticks(range(len(names)), [""] * len(names))
            if r == len(families) - 1:
                ax.set_xlabel(f"{block} (own scale); bars: mean gap, whiskers: fold-paired 95% interval", fontsize=8)
    handles, labels = [], []
    for ax in axes[0]:
        h, l = ax.get_legend_handles_labels()
        handles, labels = handles + h, labels + l
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"{_title(section)}\n{METRIC_LABELS.get(metric, metric)}: each model minus "
                 f"{MODEL_LABELS.get(reference, reference)} within the group", fontsize=10, y=0.999)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def pattern_figures(section: dict[str, Any], style: dict[str, Any]) -> dict[str, Any]:
    figs = {}
    if any("fold" in v for v in section["summary"]["all"].get("models", {}).values()):  # reports from 2026-12-08 on
        figs["gaps_auc"] = gap_figure(section, style, "auc")
        figs["gaps_f1"] = gap_figure(section, style, "f1")
    if any(g.startswith("accumulation/") for g in section["summary"]["groups"]):
        figs["accumulation"] = accumulation_figure(section, style)
    if any(c.startswith("events/") for c in section["summary"]["contrasts"]):
        figs["events_auc"] = events_figure(section, style, "auc")
        figs["events_concordance_cases"] = events_figure(section, style, "conc_cases")
    return figs
