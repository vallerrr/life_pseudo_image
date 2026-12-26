"""The rerun's statistics (D60): intervals over repeated folds, the lockbox bootstrap, and win / tie / loss.

* **Development.** Each (repeat, fold) gives one paired difference per metric, network minus comparator. Folds of
  one repeat share training people and repeats share everyone, so the naive t is too narrow; the corrected
  resampled t (Nadeau & Bengio 2003) inflates the variance by ``n_test / n_train``.
* **Lockbox.** One test set, scored with the frozen recipe once per lockbox seed. The gap is the mean over seeds of
  each seed's gap (Gate 2, 2026-12-14: this measures the recipe development measured, a K = 5 ensemble, not a
  seeds x K one, and averages out seed noise). Its interval resamples the lockbox's households with replacement,
  one draw shared by every seed and model (``seed_mean_gaps``).
* **Secondary networks** (CNN, records GRU): each gap's p-value is Holm-adjusted across them, per comparator and
  metric (``add_holm``). Reported beside the verdict; the verdict reads the image GRU only.
* **Verdict** (written in D60 before any lockbox was opened): **win** if the 95% interval of the AUC gap lies above
  0 on at least 2 tasks and below 0 on none; **tie** if the 90% interval lies within +/-``TIE_MARGIN`` on more than
  half the tasks; **inconclusive** otherwise (named "loss" in D60 as written; relabelled 2026-12-25, after the
  lockboxes were opened, rule unchanged). A win for the image GRU needs a win against both comparators.

Nothing here reads a person-level array into a report: the functions return interval endpoints and counts of tasks.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

PRIMARY = "rnn"  # the image GRU (D24, D60)
COMPARATORS = ("lightgbm_cells", "elastic_net_cells")  # D60, third round: a win needs both
GAP_METRICS = ("auc", "average_precision", "log_loss", "brier")  # gaps reported for each; the verdict reads AUC
TIE_MARGIN = 0.01  # AUC
# D60: dementia has ~33 lockbox cases, so its lockbox result is descriptive only: reported, never counted in the verdict.
DESCRIPTIVE_ONLY = ("dementia",)
LEVELS = (0.95, 0.90)


def _ci_name(level: float) -> str:
    return f"ci{round(level * 100)}"


def corrected_t(differences: np.ndarray, n_train: float, n_test: float, levels=LEVELS) -> dict[str, Any]:
    """Mean of ``differences`` (one per repeat x fold) with Nadeau-Bengio corrected-t intervals."""
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    k = d.size
    out: dict[str, Any] = {"k": int(k), "mean": float(d.mean()) if k else float("nan")}
    if k < 2:
        return out
    variance = (1.0 / k + n_test / n_train) * d.var(ddof=1)
    se = float(np.sqrt(variance))
    out["se"] = se
    out["p"] = float(2 * stats.t.sf(abs(out["mean"]) / se, k - 1)) if se > 0 else float("nan")
    for level in levels:
        half = float(stats.t.ppf(0.5 + level / 2, k - 1)) * se
        out[_ci_name(level)] = [out["mean"] - half, out["mean"] + half]
    return out


METRIC_FUNCTIONS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "auc": roc_auc_score,
    "average_precision": average_precision_score,
    "log_loss": lambda y, p: log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]),
    "brier": brier_score_loss,
}


def household_bootstrap(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, household: np.ndarray, metric: str = "auc",
                        n_boot: int = 2000, seed: int = 0, levels=LEVELS) -> dict[str, Any]:
    """metric(p_a) - metric(p_b) on one test set, with percentile intervals over resampled households."""
    score = METRIC_FUNCTIONS[metric]
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    groups, inverse = np.unique(np.asarray(household), return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(groups))]
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(n_boot):
        rows = np.concatenate([members[g] for g in rng.integers(0, len(groups), len(groups))])
        if y[rows].min() == y[rows].max():  # one class only: no AUC
            continue
        gaps.append(score(y[rows], p_a[rows]) - score(y[rows], p_b[rows]))
    gaps = np.asarray(gaps)
    out: dict[str, Any] = {"gap": float(score(y, p_a) - score(y, p_b)), "n_boot": int(gaps.size)}
    for level in levels:
        out[_ci_name(level)] = [float(np.quantile(gaps, 0.5 - level / 2)), float(np.quantile(gaps, 0.5 + level / 2))]
    return out


def _scores(metric: str, y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """``metric`` of each row of ``p`` (seeds x people) against ``y``; AUC from ranks, so ties count half."""
    if metric == "auc":
        positive = y == 1
        n1, n0 = int(positive.sum()), int((~positive).sum())
        ranks = stats.rankdata(p, axis=1)
        return (ranks[:, positive].sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    if metric == "log_loss":
        q = np.clip(p, 1e-6, 1 - 1e-6)
        return -(y * np.log(q) + (1 - y) * np.log(1 - q)).mean(axis=1)
    if metric == "brier":
        return ((p - y) ** 2).mean(axis=1)
    return np.array([METRIC_FUNCTIONS[metric](y, row) for row in p])


def bootstrap_p(draws: np.ndarray) -> float:
    """Two-sided p of a gap of 0 from its bootstrap draws (the percentile interval's inversion)."""
    n = draws.size
    tail = min(np.sum(draws <= 0), np.sum(draws >= 0))
    return float(min(1.0, 2 * (tail + 1) / (n + 1)))


def seed_mean_gaps(y: np.ndarray, predictions: dict[str, np.ndarray], household: np.ndarray,
                   pairs: list[tuple[str, str]], metrics=GAP_METRICS, n_boot: int = 2000, seed: int = 0,
                   levels=LEVELS) -> dict[str, Any]:
    """The lockbox gaps. ``predictions`` maps a model to its P(case), seeds x people, row k from lockbox seed k.
    For each pair (a, b) and metric: the mean over seeds of metric(a_k) - metric(b_k), and percentile intervals and
    a p-value over ``n_boot`` household resamples, each one shared by every seed and model."""
    y = np.asarray(y)
    models = sorted({m for pair in pairs for m in pair})
    seeds = {len(predictions[m]) for m in models}
    if len(seeds) != 1:
        raise ValueError(f"models have different numbers of lockbox seeds: {seeds}")
    n_seeds = seeds.pop()

    def gaps(rows: np.ndarray) -> dict[tuple[tuple[str, str], str], float]:
        scores = {(m, metric): _scores(metric, y[rows], predictions[m][:, rows]) for m in models for metric in metrics}
        return {(pair, metric): float(np.mean(scores[pair[0], metric] - scores[pair[1], metric]))
                for pair in pairs for metric in metrics}

    point = gaps(np.arange(len(y)))
    groups, inverse = np.unique(np.asarray(household), return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(groups))]
    rng = np.random.default_rng(seed)
    draws: dict[tuple[tuple[str, str], str], list[float]] = {key: [] for key in point}
    for _ in range(n_boot):
        rows = np.concatenate([members[g] for g in rng.integers(0, len(groups), len(groups))])
        if y[rows].min() == y[rows].max():  # one class only: no AUC
            continue
        for key, value in gaps(rows).items():
            draws[key].append(value)
    out: dict[str, Any] = {}
    for (pair, metric), value in point.items():
        d = np.asarray(draws[pair, metric])
        entry = {"gap": value, "seeds": n_seeds, "n_boot": int(d.size), "p": bootstrap_p(d)}
        for level in levels:
            entry[_ci_name(level)] = [float(np.quantile(d, 0.5 - level / 2)), float(np.quantile(d, 0.5 + level / 2))]
        out.setdefault(f"{pair[0]}-{pair[1]}", {})[metric] = entry
    return out


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm's step-down adjustment of a family of p-values (NaN ones are left out and stay NaN)."""
    finite = sorted((p, k) for k, p in pvalues.items() if np.isfinite(p))
    out = {k: float("nan") for k in pvalues}
    running = 0.0
    for rank, (p, k) in enumerate(finite):
        running = max(running, min(1.0, (len(finite) - rank) * p))
        out[k] = running
    return out


def add_holm(gaps: dict[str, Any], networks: list[str], comparators=COMPARATORS, metrics=GAP_METRICS,
             primary: str = PRIMARY) -> None:
    """Add ``p_holm`` to each secondary network's gap: the family is the secondary networks, per comparator and
    metric. The primary network's gaps are left as they are (its verdict has no family)."""
    secondary = [n for n in networks if n != primary]
    for comparator in comparators:
        for metric in metrics:
            family = {n: gaps[f"{n}-{comparator}"][metric].get("p", float("nan"))
                      for n in secondary if f"{n}-{comparator}" in gaps}
            for network, adjusted in holm(family).items():
                gaps[f"{network}-{comparator}"][metric]["p_holm"] = adjusted


def verdict(intervals: dict[str, dict[str, Any]], margin: float = TIE_MARGIN,
            descriptive: tuple[str, ...] = DESCRIPTIVE_ONLY) -> dict[str, Any]:
    """D60's rule over tasks; ``intervals`` maps task (or ``cohort/task``) -> an AUC gap with ``ci95`` and ``ci90``.
    Tasks named in ``descriptive`` are left out of every count, the tie denominator included."""
    left_out = sorted(t for t in intervals if t.rsplit("/", 1)[-1] in descriptive)
    usable = {t: g for t, g in intervals.items() if g.get("ci95") and g.get("ci90") and t not in left_out}
    above = sorted(t for t, g in usable.items() if g["ci95"][0] > 0)
    below = sorted(t for t, g in usable.items() if g["ci95"][1] < 0)
    within = sorted(t for t, g in usable.items() if -margin <= g["ci90"][0] and g["ci90"][1] <= margin)
    if len(above) >= 2 and not below:
        call = "win"
    elif len(within) > len(usable) / 2:
        call = "tie"
    else:
        call = "inconclusive"
    return {"verdict": call, "tasks": len(usable), "above_zero_95": above, "below_zero_95": below,
            f"within_{margin}_90": within, "descriptive_only": left_out}


def overall(by_comparator: dict[str, dict[str, Any]]) -> str:
    """The image GRU wins only if it wins against every comparator (D60); otherwise each call stands on its own."""
    calls = {c: v["verdict"] for c, v in by_comparator.items()}
    if calls and all(v == "win" for v in calls.values()):
        return "win"
    return "; ".join(f"{v} against {c}" for c, v in calls.items())
