"""Does order matter from birth? The analysis-04 comparisons on BCS70, plus two childhood-timing tests (D51).

Owned by ``src/data_analysis/05_bcs70_cnn.py comparisons``. Per outer fold (the run's folds,
seeds and grids):

* **The analysis-04 parts** (``comparisons_fold``, D38-D40, D47), unchanged: ``time_order``
  (``history``: earlier sweeps shuffled per person, latest kept; ``person``: every observed
  sweep shuffled), ``inputs`` (image only, statics only), ``ensemble`` (stacks and averages
  of the networks and benchmarks). ``strata`` splits the time-order gaps by how much the
  socioeconomic rows changed, as D42.
* **Childhood rows rewritten** (``childhood``). The childhood socioeconomic rows
  (``childhood.rows``, at sweeps up to ``childhood.until``) are rewritten and the networks and
  the named benchmarks retuned and refitted; every adult cell stays as it was.
  ``none``: removed. ``level``: the person's childhood mean in every childhood sweep they were
  seen (accumulation: how much, not when). ``shuffled``: the rows' childhood sweeps permuted
  together per person (when is lost, the rows stay aligned). ``only_<age>``: kept at that
  sweep alone (a critical period at that age). If ``only_a`` matches the original for one ``a``
  and the others fall short, that age carries it; if ``level`` matches and every ``only_a``
  falls short, it accumulates; if ``none`` matches, childhood socioeconomic rows add nothing
  given the rest. ``childhood.groups`` runs the same arms on other childhood rows, one group at a
  time (the ``childhood_rows`` profile: cognition at 5/10/16, BMI at 10/16), keyed ``<group>_<arm>``;
  ``only_<age>`` is made only for sweeps where the group is observed.
* **Structured life course** (``lifecourse``; Mishra et al. 2009, Smith et al. 2015). An
  unpenalised logistic regression on the statics (without ``birth_class``, which is class at 0)
  plus one encoding of parental manual class (``lifecourse.row`` == ``disadvantaged``) at
  0, 5, 10 and 16, among people seen at all four: ``critical_<age>`` (that age's indicator),
  ``early`` / ``late`` (sum at 0-5 / 10-16), ``accumulation`` (the count), ``mobility``
  (the four paths between 0 and 16), ``additive`` (the four indicators), ``saturated`` (one
  term per path through the four ages: 2^4 - 1 = 15, D59), and ``null`` (statics alone).
  Every hypothesis is a function of the path, so each is nested in ``saturated``. Each is
  scored on the test fold; the likelihood-ratio test against ``saturated`` is run once, on
  every complete case (:func:`lifecourse_lrt`), not averaged over overlapping training folds.

Every arm's metrics are keyed ``<arm>/<model>``; ``summarise`` adds the childhood and
life-course gaps to analysis 04's. Per-person predictions stay on the machine (D22).
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any

import numpy as np
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils.data_analysis_04_hrs_chronic_cnn import classification_metrics, household_folds, member_metrics, seed_for
from utils.data_analysis_04_hrs_chronic_cnn_benchmarks import fit_benchmarks
from utils.data_analysis_04_hrs_chronic_cnn_comparisons import _networks, comparisons_fold, paired_gap, summarise
from utils.shared_hrs_chronic import ChronicDataset
from utils.shared_hrs_ingest import _delta

OWN_PARTS = ("childhood", "lifecourse")
CHILD_ARMS = ("none", "level", "shuffled")


# --- childhood rows rewritten ----------------------------------------------------------------------
def childhood_bins(data: ChronicDataset, until: int) -> np.ndarray:
    return np.flatnonzero(np.asarray(data.bin_ages) <= until)


def childhood_variant(data: ChronicDataset, rows: list[str], how: str, until: int,
                      rng: np.random.Generator) -> ChronicDataset:
    """``data`` with ``rows`` rewritten at the childhood sweeps (ages <= ``until``); adult cells untouched."""
    unknown = [r for r in rows if r not in data.channel_names]
    if unknown:
        raise ValueError(f"rows {unknown} are not in the image: {data.channel_names}")
    bins = childhood_bins(data, until)
    ages = np.asarray(data.bin_ages)[bins].astype(int)
    c = [data.channel_names.index(r) for r in rows]
    X, M = data.X.copy(), data.M.copy()
    sub_x, sub_m = X[:, c][:, :, bins], M[:, c][:, :, bins]  # copies (n, rows, child bins)
    if how == "none":
        sub_m[:] = False
    elif how == "level":
        seen = sub_m.any(axis=2)
        total = np.where(sub_m, sub_x, 0).sum(axis=2)
        mean = np.divide(total, sub_m.sum(axis=2), out=np.zeros_like(total), where=seen)
        sub_x = np.where(sub_m, mean[:, :, None], sub_x)
    elif how == "shuffled":
        seen = sub_m.any(axis=1)  # (n, child bins): any of the rows observed
        new_x, new_m = sub_x.copy(), sub_m.copy()
        for i in np.flatnonzero(seen.sum(axis=1) > 1):
            k = np.flatnonzero(seen[i])
            order = rng.permutation(k)
            new_x[i][:, k], new_m[i][:, k] = sub_x[i][:, order], sub_m[i][:, order]
        sub_x, sub_m = new_x, new_m
    elif how.startswith("only_"):
        age = int(how.removeprefix("only_"))
        if age not in ages:
            raise ValueError(f"{how}: age {age} is not a childhood sweep of this image {list(ages)}")
        sub_m[:, :, ages != age] = False
    else:
        raise ValueError(f"childhood arm must be one of {CHILD_ARMS} or only_<age>, got {how!r}")
    sub_x = np.where(sub_m, sub_x, np.nan)
    for j, row in enumerate(c):
        X[:, row, bins], M[:, row, bins] = sub_x[:, j], sub_m[:, j]
    return dataclasses.replace(data, X=X.astype(data.X.dtype), M=M, Delta=_delta(M).astype(data.Delta.dtype))


def childhood_groups(spec: dict[str, Any]) -> dict[str, list[str]]:
    """Arm prefix -> rows rewritten together. ``rows`` alone is the socioeconomic test (prefix ``child``);
    ``groups`` names several, each rewritten on its own with the rest of the image as it was."""
    if "groups" in spec:
        return {name: list(rows) for name, rows in spec["groups"].items()}
    return {"child": list(spec["rows"])}


def childhood_arms(data: ChronicDataset, spec: dict[str, Any], rows: list[str] | None = None) -> list[str]:
    """The arms for ``rows`` (default: every group's rows): ``only_<age>`` for each childhood sweep where
    any of the rows is observed for someone (BMI has none at 0 or 5, so no only_0 / only_5)."""
    if rows is None:
        rows = [r for g in childhood_groups(spec).values() for r in g]
    bins = childhood_bins(data, spec["until"])
    c = [data.channel_names.index(r) for r in rows if r in data.channel_names]
    seen = data.M[:, c][:, :, bins].any(axis=(0, 1)) if c else np.zeros(len(bins), bool)
    ages = np.asarray(data.bin_ages)[bins].astype(int)[seen]
    return [*spec["arms"], *(f"only_{a}" for a in ages if spec.get("single_ages", True))]


# --- structured life course --------------------------------------------------------------------
LIFECOURSE_AGES = (0, 5, 10, 16)


def lifecourse_indicators(data: ChronicDataset, spec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """(n, 4) disadvantage indicators at 0/5/10/16 and who has all four observed."""
    r = data.channel_names.index(spec["row"])
    ages = list(np.asarray(data.bin_ages).astype(int))
    k = [ages.index(a) for a in LIFECOURSE_AGES]
    x, m = data.X[:, r, k], data.M[:, r, k]
    d = np.isin(x, spec["disadvantaged"]).astype(float)
    return np.where(m, d, np.nan), m.all(axis=1)


def hypotheses(d: np.ndarray) -> dict[str, np.ndarray]:
    """Each structured life-course hypothesis as its design columns (people x terms)."""
    d0, d5, d10, d16 = d.T
    out = {"null": np.zeros((len(d), 0))}
    for j, a in enumerate(LIFECOURSE_AGES):
        out[f"critical_{a}"] = d[:, [j]]
    out["early"] = (d0 + d5)[:, None]
    out["late"] = (d10 + d16)[:, None]
    out["accumulation"] = d.sum(axis=1)[:, None]
    # paths between birth and 16: up (manual -> not), down (not -> manual), stable manual; stable non-manual is the base
    out["mobility"] = np.column_stack([(d0 == 1) & (d16 == 0), (d0 == 0) & (d16 == 1), (d0 == 1) & (d16 == 1)]).astype(float)
    out["additive"] = d
    # every path through 0/5/10/16 its own term, never disadvantaged the base: every hypothesis above is nested in it
    path = (d @ (2 ** np.arange(len(LIFECOURSE_AGES))[::-1])).astype(int)
    out["saturated"] = (path[:, None] == np.arange(1, 2 ** len(LIFECOURSE_AGES))[None, :]).astype(float)
    return out


def lifecourse_lrt(data: ChronicDataset, spec: dict[str, Any]) -> dict[str, Any]:
    """Each hypothesis against ``saturated`` on every complete case, once: deviance above it, df, chi-square p, AIC.

    One fit per hypothesis on the whole task sample (in-sample inference, as Mishra et al. 2009), not an
    average of p-values over the outer folds' overlapping training sets. Raw ``n`` / ``cases``: suppress
    before writing. A path nobody took adds a term with no data; it is left out of ``saturated``'s df.
    """
    d, complete = lifecourse_indicators(data, spec)
    keep_static = [i for i, s in enumerate(data.static_names) if s not in spec.get("drop_statics", [])]
    rows = np.flatnonzero(complete)
    y = data.y[rows]
    designs = hypotheses(d[rows])
    designs["saturated"] = designs["saturated"][:, designs["saturated"].any(axis=0)]  # paths someone took
    deviance, terms = {}, {}
    for name, design in designs.items():
        Z = np.column_stack([data.static[rows][:, keep_static], design])
        p = np.clip(_unpenalised().fit(Z, y).predict_proba(Z)[:, 1], 1e-9, 1 - 1e-9)
        deviance[name] = float(2 * log_loss(y, p, normalize=False))
        terms[name] = int(design.shape[1])
    out = {"n": int(len(rows)), "cases": int(y.sum()), "saturated_terms": terms["saturated"], "against_saturated": {}}
    for name in designs:
        if name == "saturated":
            continue
        chi, df = deviance[name] - deviance["saturated"], terms["saturated"] - terms[name]
        out["against_saturated"][name] = {"deviance_above_saturated": chi, "df": df,
                                          "p": float(stats.chi2.sf(max(chi, 0.0), df)) if df > 0 else None,
                                          "aic_above_saturated": chi - 2 * df}
    return out


def _unpenalised() -> Any:
    return make_pipeline(SimpleImputer(strategy="mean", add_indicator=True, keep_empty_features=True), StandardScaler(),
                         LogisticRegression(C=np.inf, max_iter=5000))


def lifecourse_fold(data: ChronicDataset, train: np.ndarray, test: np.ndarray, spec: dict[str, Any]) -> dict[str, Any]:
    """Test metrics and training deviance of each hypothesis, on the fold's complete cases."""
    d, complete = lifecourse_indicators(data, spec)
    keep_static = [i for i, s in enumerate(data.static_names) if s not in spec.get("drop_statics", [])]
    tr, te = train[complete[train]], test[complete[test]]
    out = {"metrics": {}, "deviance": {}, "terms": {}, "n_train": int(len(tr)), "n_test": int(len(te)),
           "cases_test": int(data.y[te].sum())}
    for name, design in hypotheses(d).items():
        Z = np.column_stack([data.static[:, keep_static], design])
        model = _unpenalised().fit(Z[tr], data.y[tr])
        p_tr = np.clip(model.predict_proba(Z[tr])[:, 1], 1e-9, 1 - 1e-9)
        out["metrics"][f"lifecourse/{name}"] = classification_metrics(data.y[te], model.predict_proba(Z[te])[:, 1])
        out["deviance"][name] = float(2 * log_loss(data.y[tr], p_tr, normalize=False))
        out["terms"][name] = int(design.shape[1])
    return out


# --- one outer fold ---------------------------------------------------------------------------------
def bcs70_comparisons_fold(data: ChronicDataset, fold: int, train: np.ndarray, test: np.ndarray,
                           config: dict[str, Any]) -> dict[str, Any]:
    spec = config["comparisons"]
    parts = spec["parts"]
    shared = [p for p in parts if p not in OWN_PARTS]
    if shared:
        out = comparisons_fold(data, fold, train, test, {**config, "comparisons": {**spec, "parts": shared}})
    else:  # the originals alone, as comparisons_fold fits them
        out = comparisons_fold(data, fold, train, test, {**config, "comparisons": {**spec, "parts": [], "strata": None}})
    seed = seed_for(data.condition, data.status_bin, f"fold{fold}")
    y_test = data.y[test]
    inner = household_folds(data.y[train], data.household[train], config["inner_folds"], seed + 7)

    if "childhood" in parts:
        child = spec["childhood"]
        jobs = [(prefix, rows, how) for prefix, rows in childhood_groups(child).items()
                for how in childhood_arms(data, child, rows)]
        for k, (prefix, rows, how) in enumerate(jobs):
            start = time.perf_counter()
            arm = f"{prefix}_{how}"
            varied = childhood_variant(data, rows, how, child["until"], np.random.default_rng(seed + 81 + k))
            members: dict[str, np.ndarray] = {}
            p, out["hyperparameters"][arm] = _networks(varied, train, test, config, seed, members=members)
            out["members"].update({f"{arm}/{net}": member_metrics(y_test, q) for net, q in members.items()})
            if child["benchmarks"]:
                p_b, _, _ = fit_benchmarks(varied, train, test, config, seed, inner, only=tuple(child["benchmarks"]))
                p.update(p_b)
            for model, q in p.items():
                out["metrics"][f"{arm}/{model}"] = classification_metrics(y_test, q)
            out["seconds"][arm] = time.perf_counter() - start

    if "lifecourse" in parts:
        start = time.perf_counter()
        found = lifecourse_fold(data, train, test, spec["lifecourse"])
        out["metrics"].update(found.pop("metrics"))
        out["lifecourse"] = found
        out["seconds"]["lifecourse"] = time.perf_counter() - start
    return out


# --- summary --------------------------------------------------------------------------------------
def _gaps(per_fold: list[dict[str, Any]], pairs: list[tuple[str, str]]) -> dict[str, Any]:
    return {f"{a} - {b}": {m: paired_gap([f["metrics"][a][m] for f in per_fold], [f["metrics"][b][m] for f in per_fold])
                           for m in ("auc", "log_loss", "brier")} for a, b in pairs}


def bcs70_summarise(per_fold: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    out = summarise(per_fold, config)
    keys = set(out["models"])
    spec = config["comparisons"]
    if "childhood" in spec["parts"]:
        child = spec["childhood"]
        models = [*config["networks"], *child["benchmarks"]]
        pairs = []
        for prefix in childhood_groups(child):
            arms = sorted({k.split("/")[0] for k in keys if k.startswith(f"{prefix}_")})
            pairs += [(f"{arm}/{m}", f"original/{m}") for m in models for arm in arms]
            pairs += [(f"{arm}/{m}", f"{prefix}_none/{m}") for m in models for arm in arms if arm != f"{prefix}_none"]
        out["gaps"]["childhood"] = _gaps(per_fold, [(a, b) for a, b in pairs if a in keys and b in keys])
    if "lifecourse" in spec["parts"]:
        names = list(per_fold[0]["lifecourse"]["deviance"])
        pairs = [(f"lifecourse/{h}", "lifecourse/saturated") for h in names if h != "saturated"]
        pairs += [(f"lifecourse/{h}", "lifecourse/null") for h in names if h != "null"]
        terms = per_fold[0]["lifecourse"]["terms"]
        lr = {}
        for h in names:
            if h == "saturated":
                continue
            chi = np.array([f["lifecourse"]["deviance"][h] - f["lifecourse"]["deviance"]["saturated"] for f in per_fold])
            df = terms["saturated"] - terms[h]
            # descriptive only: the test is `lifecourse_lrt`, once on every complete case
            lr[h] = {"deviance_above_saturated": float(chi.mean()), "df": int(df),
                     "aic_above_saturated": float(np.mean(chi - 2 * df))}
        out["lifecourse"] = {
            "gaps": _gaps(per_fold, pairs),
            "against_saturated": lr,
            "n_train": [f["lifecourse"]["n_train"] for f in per_fold],
            "n_test": [f["lifecourse"]["n_test"] for f in per_fold],
            "cases_test": [f["lifecourse"]["cases_test"] for f in per_fold],
            "note": "against_saturated: training-fold deviance and AIC, averaged over folds, descriptive. The test is "
                    "lrt (every complete case, once): a hypothesis whose deviance is near the saturated model's (one "
                    "term per path through 0/5/10/16) on fewer terms explains the timing pattern. Every hypothesis is "
                    "nested in saturated (D59).",
        }
    return out
