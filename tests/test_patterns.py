"""D55: life patterns (accumulation of risk factors, events by age window) and their summary, on hand-built images."""

from pathlib import Path

import numpy as np
import pytest

from utils.data_analysis_04_hrs_chronic_cnn_patterns import (
    accumulation,
    change_events,
    column_ages,
    exposure,
    flags,
    model_gap,
    pattern_groups,
    summarise,
)
from utils.shared_hrs_chronic import ChronicDataset
from utils.shared_secure_report import SecureReport

NAN = np.nan


def dataset(rows: dict[str, list[list[float]]], y=None, bin_ages=None) -> ChronicDataset:
    """People x columns per row; NaN is unobserved."""
    names = tuple(rows)
    X = np.stack([np.asarray(rows[r], float) for r in names], axis=1)
    M = np.isfinite(X)
    n = X.shape[0]
    return ChronicDataset(X=np.nan_to_num(X), M=M, Delta=np.zeros_like(X), static=np.zeros((n, 1)), static_names=("s",),
                          channel_names=names, channel_domains=("d",) * len(names),
                          y=np.zeros(n) if y is None else np.asarray(y), household=np.arange(n), condition="t",
                          status_bin=X.shape[2] + 1, report={},
                          bin_ages=None if bin_ages is None else np.asarray(bin_ages, float))


def test_events_are_dated_at_the_later_observation_across_gaps() -> None:
    data = dataset({"work": [[1, NAN, 1, 0, NAN],    # left at column 3
                             [1, NAN, NAN, NAN, 0],  # left, seen only at column 4 (the gap is not filled)
                             [0, 1, 0, 1, 0],        # two falls
                             [1, NAN, NAN, NAN, NAN],  # one observation: not eligible
                             [0, 0, 1, 1, 1]]})      # a rise, not a fall
    hit, eligible = change_events(data, {"row": "work", "fall": 1})
    assert hit.tolist()[0] == [False, False, False, True, False]
    assert hit.tolist()[1] == [False, False, False, False, True]
    assert hit.tolist()[2] == [False, False, True, False, True]
    assert not hit[3].any() and not hit[4].any()
    assert eligible.tolist() == [True, True, True, False, True]
    rise, _ = change_events(data, {"row": "work", "rise": 1})
    assert rise[4].tolist() == [False, False, True, False, False]
    with pytest.raises(ValueError):
        change_events(data, {"row": "work"})


def test_z_scaled_events_compare_people_with_their_cohort_at_each_age() -> None:
    # The second column is on a 100-times larger scale; in z, person 0 moves from the bottom to the top.
    data = dataset({"m": [[0.0, 300.0], [1.0, 100.0], [2.0, 200.0]]})
    raw, _ = change_events(data, {"row": "m", "rise": 1.0})
    z, _ = change_events(data, {"row": "m", "rise": 1.0, "scale": "z"})
    assert raw[:, 1].tolist() == [True, True, True]
    assert z[:, 1].tolist() == [True, False, False]


def test_exposure_rules_and_cohort_shares() -> None:
    data = dataset({"bmi": [[24, 31, NAN], [30, 29, 33]], "mal": [[0.1, 0.9, NAN], [0.5, 0.2, NAN]]})
    e = exposure(data, {"row": "bmi", "at_least": 30})
    assert e[0, :2].tolist() == [0, 1] and np.isnan(e[0, 2]) and e[1].tolist() == [1, 0, 1]
    top = exposure(data, {"row": "mal", "top": 0.5})  # the higher of the two at each column
    assert top[:, :2].tolist() == [[0, 1], [1, 0]] and np.isnan(top[:, 2]).all()


def test_accumulation_counts_persistent_factors_among_people_observed_enough() -> None:
    data = dataset({"smoke": [[1, 1, 0], [1, 0, 0], [NAN, NAN, NAN], [1, 1, 1]],
                    "poor": [[1, NAN, 1], [0, 0, 1], [1, 1, 1], [NAN, NAN, NAN]]})
    spec = {"persistent_share": 0.5, "min_factors_observed": 2,
            "factors": {"smoking": {"row": "smoke", "at_least": 1}, "poverty": {"row": "poor", "at_least": 1}}}
    count, enough, persistent = accumulation(data, spec)
    assert persistent["smoking"].tolist() == [True, False, False, True]  # 2/3, 1/3, unobserved, 3/3
    assert persistent["poverty"].tolist() == [True, False, True, False]  # 2/2 observed, 1/3
    assert count.tolist() == [2, 0, 1, 1] and enough.tolist() == [True, True, False, False]


def test_groups_windows_sensitive_and_any() -> None:
    work = [[1, 0, 0, 0],  # fall seen at age 5 (window early)
            [1, 1, 0, 0],  # at 10 (late)
            [1, 1, 1, 1],  # none
            [1, 0, 1, 0],  # early and late
            [1, NAN, NAN, NAN]]  # one observation: in no group
    data = dataset({"work": work, "home": [[1, 1, 1, 1]] * 4 + [[1, 0, NAN, NAN]]}, bin_ages=[0, 5, 10, 16])
    assert column_ages(data).tolist() == [0, 5, 10, 16]
    spec = {"events": {"left": {"row": "work", "fall": 1}, "moved": {"row": "home", "fall": 1}},
            "windows": {"early": [0, 6], "late": [6, 17]}, "sensitive": "early"}
    groups, contrasts, counts = pattern_groups(data, spec)
    as_list = {k: v.tolist() for k, v in groups.items()}
    assert as_list["events/left/in_early"] == [True, False, False, True, False]
    assert as_list["events/left/in_late"] == [False, True, False, True, False]
    assert as_list["events/left/none"] == [False, False, True, False, False]
    assert as_list["events/left/sensitive_only"] == [True, False, False, False, False]
    assert as_list["events/left/outside_only"] == [False, True, False, False, False]
    assert as_list["events/any/in_early"] == [True, False, False, True, True]  # the last person moved at 5
    assert ("events/left/sensitive_only", "events/left/outside_only") in contrasts
    assert ("events/any/in_late", "events/any/none") in contrasts
    assert counts["windows"] == {"early": [0.0, 5.0], "late": [10.0, 16.0]}
    with pytest.raises(ValueError):
        pattern_groups(data, {**spec, "sensitive": "middle"})


def test_hrs_columns_are_two_year_bins_from_50() -> None:
    data = dataset({"r": [[0, 0, 0]]})
    assert column_ages(data).tolist() == [50, 52, 54]


def test_summary_finds_a_planted_advantage_in_the_event_group_only(tmp_path) -> None:
    """A network that ranks people with an event better than the benchmark: its gap is larger there than in `none`."""
    rng = np.random.default_rng(3)
    n, folds_k = 4000, 5
    event_at = rng.integers(0, 3, n)  # 0 no event, 1 early, 2 late
    work = np.ones((n, 3))
    work[event_at == 1, 1:] = 0
    work[event_at == 2, 2] = 0
    risk = rng.normal(0, 1, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(risk - 1)))).astype(float)
    data = dataset({"work": work.tolist()}, y=y, bin_ages=[0, 5, 10])
    noise = rng.normal(0, 1.5, n)
    p_bench = 1 / (1 + np.exp(-(risk + noise - 1)))
    p_net = np.where(event_at > 0, 1 / (1 + np.exp(-(risk + 0.2 * noise - 1))), p_bench)  # better only with an event
    order = rng.permutation(n)
    folds = [(np.setdiff1d(order, part), part) for part in np.array_split(order, folds_k)]
    found = [{"p": {"bench": p_bench[test], "net": p_net[test]}, "hyperparameters": {}} for _, test in folds]
    config = {"networks": {"net": {}}, "patterns": {
        "benchmarks": ["bench"], "comparators": ["bench"], "primary": "bench", "extra_networks": None,
        "events": {"left": {"row": "work", "fall": 1}}, "windows": {"early": [0, 6], "late": [6, 11]},
        "sensitive": "early"}}
    report = SecureReport("t", source="simulation", out_dir=tmp_path)
    s = summarise(data, folds, found, config, report)
    assert s["groups"]["events/left/none"]["gaps"]["net"]["bench"]["auc"]["mean"] == pytest.approx(0.0)
    late = s["contrasts"]["events/left/in_late vs events/left/none"]["gaps"]["net"]["bench"]
    assert late["auc"]["lo"] > 0 and late["conc_cases"]["mean"] > 0 and "p_holm" in late["auc"]
    assert s["all"]["models"]["bench"]["oe"]["mean"] == pytest.approx(
        float(np.mean([y[t].mean() - p_bench[t].mean() for _, t in folds])))
    assert "events/any/none" in s["groups"]
    none = s["groups"]["events/left/none"]
    assert len(none["models"]["net"]["fold"]["f1"]) == none["folds"] == 5
    assert model_gap(none, "net", "bench", "auc")["mean"] == pytest.approx(0.0)  # the same predictions there
    assert np.isfinite(model_gap(none, "net", "bench", "f1")["mean"])  # F1 is not: the flag cut is fold-wide
    assert model_gap(s["groups"]["events/left/in_late"], "net", "bench", "auc")["lo"] > 0
    assert 0 < s["all"]["models"]["bench"]["f1"] < 1
    assert s["groups"]["events/left/none"]["observed_bins"] == 3 and s["all"]["observed_bins"] == 3
    # nothing per person: every array in the summary is short
    def sizes(node):
        if isinstance(node, dict):
            return [x for v in node.values() for x in sizes(v)]
        return [len(node)] if isinstance(node, (list, np.ndarray)) else []
    assert max(sizes(s)) < 50


def test_small_groups_report_only_suppressed_counts(tmp_path) -> None:
    y = np.array([1, 0] * 30, float)
    work = np.ones((60, 2))
    work[:5, 1] = 0  # five people left work: under min_cell
    data = dataset({"work": work.tolist()}, y=y, bin_ages=[0, 5])
    p = np.linspace(0.1, 0.9, 60)
    folds = [(np.arange(30, 60), np.arange(30)), (np.arange(30), np.arange(30, 60))]
    found = [{"p": {"bench": p[t], "net": p[t]}, "hyperparameters": {}} for _, t in folds]
    config = {"networks": {"net": {}}, "patterns": {"benchmarks": ["bench"], "comparators": ["bench"], "primary": "bench",
                                                    "events": {"left": {"row": "work", "fall": 1}},
                                                    "windows": {"all": [0, 10]}}}
    s = summarise(data, folds, found, config, SecureReport("t", source="simulation", out_dir=tmp_path))
    assert s["groups"]["events/left/in_all"] == {"n": "<11", "cases": "<11"}
    assert s["contrasts"]["events/left/in_all vs events/left/none"]["folds"] == 0


def test_flags_mark_the_training_prevalence_share_of_each_test_fold() -> None:
    p = np.array([0.1, 0.9, 0.5, 0.3, 0.8, 0.2, 0.7, 0.4])
    fold = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    out = flags(np.zeros(8), p, fold, {0: 0.25, 1: 0.5})
    assert out.tolist() == [0, 1, 0, 0, 1, 0, 1, 0]


def test_fold_paired_statistics_need_every_fold() -> None:
    """D59: a group short of min_cell cases in one fold gets no fold-paired O - E or gaps, only the pooled O - E."""
    from utils.data_analysis_04_hrs_chronic_cnn_patterns import _per_fold, concordance, contrast, describe
    from utils.shared_secure_report import SecureReport

    rng = np.random.default_rng(0)
    n, folds = 1000, 5
    fold = np.arange(n) % folds
    y = (rng.random(n) < 0.3).astype(int)
    p = {"a": np.clip(0.3 + 0.2 * (y - 0.3) + rng.normal(0, 0.1, n), 0.01, 0.99), "b": np.full(n, 0.3)}
    conc = {m: concordance(y, v) for m, v in p.items()}
    flag = {m: (v > 0.35).astype(int) for m, v in p.items()}
    report = SecureReport("t", "test", out_dir=Path("/nonexistent"))
    small = np.zeros(n, bool)
    for f in range(folds):  # 12 cases and 30 controls a fold, but only 5 cases in fold 0
        in_f = np.flatnonzero(fold == f)
        small[in_f[y[in_f] == 1][: 5 if f == 0 else 12]] = True
        small[in_f[y[in_f] == 0][:30]] = True
    everyone = np.ones(n, bool)
    per_small = _per_fold(small, y, p, conc, fold, ["a", "b"], 11, flag)
    per_all = _per_fold(everyone, y, p, conc, fold, ["a", "b"], 11, flag)
    assert sorted(per_small) == [1, 2, 3, 4]
    found = describe(small, per_small, y, p, conc, ["a", "b"], ["a"], ["b"], report, flag, folds)
    assert found["folds"] == 4 and found["complete_folds"] is False
    assert "gaps" not in found and "oe" not in found["models"]["a"] and "fold" not in found["models"]["a"]
    assert np.isclose(found["models"]["a"]["oe_pooled"], y[small].mean() - p["a"][small].mean())
    full = describe(everyone, per_all, y, p, conc, ["a", "b"], ["a"], ["b"], report, flag, folds)
    assert full["complete_folds"] and "gaps" in full and "oe" in full["models"]["a"]
    assert contrast(per_small, per_all, ["a", "b"], ["a"], ["b"], folds) == {"folds": 4, "complete_folds": False}
