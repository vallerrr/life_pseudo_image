"""The blind-data protocol and the chronic-disease task, on hand-built rows and the fixture.

Nothing here reads ``data/hrs/``: HRS is blind (D07, D22).
"""

import importlib.util
import json

import numpy as np
import pytest
import torch

from fixtures import rand_hrs_fixture as fx
from utils import shared_paths as P
from utils.data_analysis_04_hrs_chronic_cnn import (
    RecurrentClassifier,
    average_image,
    average_image_figure,
    build_classifier,
    household_folds,
)
from utils.data_creation_01_hrs_schema_report import schema_report, stem_of
from utils.data_analysis_04_hrs_chronic_cnn_benchmarks import BENCHMARKS, window_features
from utils.shared_hrs_chronic import (CONDITIONS, build_canvas_dataset, build_chronic_dataset, canvas_counts, chronic_columns,
                                      image_variant)
from utils.shared_hrs_ingest import CHANNELS
from utils.shared_hrs_variables import DOMAINS, EXTENDED, EXTENDED_VARIABLES, STATICS
from utils.shared_hrs_ingest import RandFrame, read_rand
from utils.shared_secure_report import SecureReport, guarded


@pytest.fixture(scope="module")
def fixture():
    return fx.build_fixture(1200)


@pytest.fixture(scope="module")
def fixture_path(fixture, tmp_path_factory):
    return fx.write_fixture(tmp_path_factory.mktemp("rand") / "randhrs_fixture.dta", fixture)


def person(waves: dict[int, dict], hhidpn: int = 1010, **static) -> dict:
    """One RAND row; ``waves[w]`` holds ``age`` in years and any ``"r{w}..."`` stem -> value."""
    record = {"hhidpn": hhidpn, "hacohort": 3, "rabyear": 1930, "ragender": 1, "radage_m": ".x", **static}
    for w in range(1, 17):
        spec = dict(waves.get(w, {"status": 0}))
        record[f"r{w}iwstat"] = spec.pop("status", 1)
        if "age" in spec:
            record[f"r{w}agem_e"] = round(spec.pop("age") * 12)
            record[f"r{w}iwendy"] = 2000
            for condition in CONDITIONS:
                record[f"r{w}{condition}"] = spec.pop(condition, 0)
        for stem, value in spec.items():
            record[stem.format(w=w)] = value
    return record


def chronic(*records: dict, condition: str = "diabe", status_bin: int = 13):
    frame = RandFrame.from_records(list(records), columns=chronic_columns())
    return build_chronic_dataset(frame, condition, status_bin)


# --- the report --------------------------------------------------------------------
def test_small_counts_and_thin_cells_are_suppressed(tmp_path) -> None:
    report = SecureReport("t", "hrs", out_dir=tmp_path)
    assert report.count(0) == 0 and report.count(10) == "<11" and report.count(11) == 11
    assert report.summary(np.arange(5.0)) == {"n": "<11"}
    summary = report.summary(np.arange(100.0))
    assert summary["n"] == 100 and "min" not in summary and "max" not in summary
    mean = report.mean_map(np.array([[20.0, 5.0]]), np.array([[20, 5]]))
    assert mean == [[1.0, None]]


def test_a_failure_is_reported_by_place_never_by_message(tmp_path) -> None:
    report = SecureReport("t", "hrs", out_dir=tmp_path)
    with pytest.raises(SystemExit):
        with guarded(report):
            raise ValueError("secret value 123456")
    written = next(tmp_path.glob("t_*.json")).read_text()
    assert "123456" not in written and "secret" not in written
    error = json.loads(written)["error"]
    assert error["type"] == "ValueError" and error["file"] == "tests/test_hrs_chronic.py"


# --- the task ------------------------------------------------------------------------
def test_label_is_the_status_interview_and_the_image_stops_before_it() -> None:
    case = person({5: {"age": 62, "r{w}bmi": 30.0}, 6: {"age": 64}, 11: {"age": 75, "diabe": 1}}, hhidpn=1010)
    control = person({8: {"age": 70}, 11: {"age": 74.5}}, hhidpn=2010)
    data = chronic(case, control, status_bin=13)  # ages 74-76
    assert data.n == 2 and data.y.tolist() == [1, 0]
    assert data.X.shape[2] == 12  # bins 1-12, ages 50-74
    assert data.X[0, 8, 6] == pytest.approx(30.0)  # BMI at 62 sits in bin 7
    assert data.household.tolist() == [1, 2]


def test_status_answers_are_not_in_the_image() -> None:
    record = person({8: {"age": 70}, 11: {"age": 75, "diabe": 1, "r{w}bmi": 40.0}})
    data = chronic(record, status_bin=13)
    assert not np.isclose(data.X, 40.0).any()


def test_without_an_interview_at_the_age_a_person_is_left_out() -> None:
    data = chronic(person({8: {"age": 70}, 11: {"age": 77}}), status_bin=13)
    assert data.n == 0 and data.report["excluded"]["no_interview_in_status_bin"] == 1


def test_prevalent_cases_stay_in() -> None:
    # Diabetic from the first interview on: a case, as the task is prevalence by A (D23).
    data = chronic(person({6: {"age": 64, "diabe": 1}, 11: {"age": 75, "diabe": 1}}), status_bin=13)
    assert data.y.tolist() == [1]


def test_controls_with_an_earlier_yes_are_counted_by_age() -> None:
    clean = person({8: {"age": 70}, 11: {"age": 75}}, hhidpn=1010)
    flipped = person({3: {"age": 48, "diabe": 1}, 6: {"age": 64, "diabe": 1}, 11: {"age": 75}}, hhidpn=2010)
    in_bin = person({8: {"age": 70}, 10: {"age": 74.2, "diabe": 1}, 11: {"age": 75.8}}, hhidpn=3010)
    case = person({6: {"age": 64, "diabe": 1}, 11: {"age": 75, "diabe": 1}}, hhidpn=4010)
    data = chronic(clean, flipped, in_bin, case, status_bin=13)
    assert data.y.tolist() == [0, 0, 0, 1]
    assert data.report["controls_with_earlier_yes"] == {
        "before_50": 1, "in_image_ages": 1, "earlier_in_status_bin": 1, "age_unknown": 0, "any": 2}


def test_dementia_is_read_only_where_it_was_asked() -> None:
    # RwDEMENE exists from wave 10: a status interview in wave 9 is left out under its own reason.
    case = person({8: {"age": 70}, 11: {"age": 75, "r{w}demene": 1}}, hhidpn=1010)
    control = person({8: {"age": 70}, 11: {"age": 75, "r{w}demene": 0}}, hhidpn=2010)
    too_early = person({6: {"age": 64}, 9: {"age": 75}}, hhidpn=3010)
    data = chronic(case, control, too_early, condition="dementia", status_bin=13)
    assert data.y.tolist() == [1, 0]
    assert data.report["excluded"]["status_interview_without_the_question"] == 1
    assert data.report["excluded"]["no_interview_in_status_bin"] == 0


def test_adl_is_ever_any_difficulty_up_to_the_status_interview() -> None:
    now = person({8: {"age": 70, "r{w}adl5a": 0}, 11: {"age": 75, "r{w}adl5a": 2}}, hhidpn=1010)
    recovered = person({4: {"age": 48, "r{w}adl5a": 1}, 8: {"age": 70, "r{w}adl5a": 0}, 11: {"age": 75, "r{w}adl5a": 0}},
                       hhidpn=2010)  # a difficulty before 50 counts
    never = person({8: {"age": 70, "r{w}adl5a": 0}, 11: {"age": 75, "r{w}adl5a": 0}}, hhidpn=3010)
    later = person({8: {"age": 70, "r{w}adl5a": 0}, 11: {"age": 75, "r{w}adl5a": 0}, 13: {"age": 79, "r{w}adl5a": 3}},
                   hhidpn=4010)  # a difficulty after the status interview does not
    unanswered = person({8: {"age": 70, "r{w}adl5a": 1}, 11: {"age": 75}}, hhidpn=5010)
    data = chronic(now, recovered, never, later, unanswered, condition="adl", status_bin=13)
    assert data.y.tolist() == [1, 1, 0, 0]
    assert data.report["excluded"]["status_interview_without_the_question"] == 1
    assert data.report["controls_with_earlier_yes"]["any"] == 0
    assert data.X.shape[2] == 12  # labelled at the status interview, so it stays out of the image


def test_cases_are_counted_by_the_age_of_their_first_yes() -> None:
    at_entry = person({6: {"age": 64, "diabe": 1}, 11: {"age": 75, "diabe": 1}}, hhidpn=1010)
    in_panel = person({5: {"age": 62}, 7: {"age": 66.5, "diabe": 1}, 11: {"age": 75, "diabe": 1}}, hhidpn=2010)
    at_status = person({8: {"age": 70}, 11: {"age": 75, "diabe": 1}}, hhidpn=3010)
    control = person({8: {"age": 70}, 11: {"age": 75}}, hhidpn=4010)
    bands = chronic(at_entry, in_panel, at_status, control, status_bin=13).report["cases_by_first_yes_age"]
    assert list(bands["entered_with_it"])[:2] == ["before_50", "50-52"] and list(bands["entered_with_it"])[-2:] == ["74+", "age_unknown"]
    assert bands["entered_with_it"]["64-66"] == 1 and sum(bands["entered_with_it"].values()) == 1
    assert bands["first_reported_in_panel"]["66-68"] == 1 and bands["first_reported_in_panel"]["74+"] == 1
    assert sum(bands["first_reported_in_panel"].values()) == 2


# death within the horizon (D25): status interview at 75, horizon 10 years -> age 85
def test_death_inside_the_horizon_is_a_case() -> None:
    data = chronic(person({8: {"age": 70}, 11: {"age": 75}}, radage_m=80 * 12), condition="death", status_bin=13)
    assert data.y.tolist() == [1]


def test_known_alive_past_the_horizon_is_a_control() -> None:
    by_death = person({8: {"age": 70}, 11: {"age": 75}}, hhidpn=1010, radage_m=90 * 12)
    by_interview = person({8: {"age": 70}, 11: {"age": 75}, 16: {"age": 86}}, hhidpn=2010)
    # Alive but not interviewed in wave 16 (2022), nominal age 2022 - 1930 = 92.
    by_status = person({8: {"age": 70}, 11: {"age": 75}, 16: {"status": 4}}, hhidpn=3010)
    data = chronic(by_death, by_interview, by_status, condition="death", status_bin=13)
    assert data.y.tolist() == [0, 0, 0]


def test_vital_status_unknown_at_the_horizon_is_left_out() -> None:
    lost = person({8: {"age": 70}, 11: {"age": 75}, 13: {"status": 7}})  # dropped, no death date
    data = chronic(lost, condition="death", status_bin=13)
    assert data.n == 0 and data.report["excluded"]["vital_status_unknown_at_horizon"] == 1


def test_an_undated_death_counts_when_its_wave_proves_it_inside_the_horizon() -> None:
    """D60: no RADAGE_M, but the wave first reporting the death bounds it. Status interview ended in 2012 (wave
    11), horizon 6 years: a death reported in wave 13 (2016 fieldwork, before 2018) is a case; one reported in
    wave 14 (2018 fieldwork, before 2020) may fall after 2018, so it stays unknown."""
    status = {"age": 75, "r{w}iwendy": 2012}
    two_waves = person({8: {"age": 70}, 11: status, 13: {"status": 5}, 14: {"status": 6}}, hhidpn=1010)
    three_waves = person({8: {"age": 70}, 11: status, 14: {"status": 5}}, hhidpn=2010)
    dated_late = person({8: {"age": 70}, 11: status, 13: {"status": 5}}, hhidpn=3010, radage_m=82 * 12)
    frame = RandFrame.from_records([two_waves, three_waves, dated_late], columns=chronic_columns())
    data = build_chronic_dataset(frame, "death", 13, death_horizon_years=6)
    assert data.y.tolist() == [1, 0]  # the dated death keeps its date (82 > 81): a control
    assert data.report["excluded"]["vital_status_unknown_at_horizon"] == 1
    assert data.report["details"]["undated_deaths_labelled"] == 1


def test_new_diabetes_is_a_first_report_within_three_waves_among_people_free_of_it() -> None:
    """D60: free of diabetes at the status interview (wave 11, age 75); a "yes" in waves 12-14 is a case, a "no" at
    wave 14 a control ("ever had" covers the waves between); diabetic now, no answer at 14, or a status interview
    with fewer than 3 waves left are left out."""
    w = lambda age, d=0: {"age": age, "diabe": d}  # noqa: E731
    case = person({8: w(70), 11: w(75), 13: w(79, 1), 14: w(81, 1)}, hhidpn=1010)
    control = person({8: w(70), 11: w(75), 14: w(81)}, hhidpn=2010)
    prevalent = person({8: w(70), 11: w(75, 1), 14: w(81, 1)}, hhidpn=3010)
    died = person({8: w(70), 11: w(75), 12: w(77), 13: {"status": 5}}, hhidpn=4010)
    late = person({11: w(67), 14: w(75), 15: w(77, 1)}, hhidpn=5010, rabyear=1939)  # waves 15-17: past the file
    frame = RandFrame.from_records([case, control, prevalent, died, late], columns=chronic_columns())
    data = build_chronic_dataset(frame, "new_diabe", 13, image_through_status=True)
    assert data.y.tolist() == [1, 0]
    excluded = data.report["excluded"]
    assert excluded["diabetic_at_status_interview"] == 1 and excluded["no_answer_at_window_end"] == 1
    assert excluded["status_interview_too_late_for_full_follow_up"] == 1
    assert data.report["details"]["window_end_missing"]["died"] == 1
    assert data.X.shape[2] == 13  # the status interview is in the image, as for new depression


# --- the prediction test: new depression, the status interview in the image, full follow-up ---
def test_new_depression_is_cesd_4_plus_at_the_next_wave_among_people_under_4_now() -> None:
    w = lambda age, cesd: {"age": age, "r{w}cesd": cesd}  # noqa: E731
    case = person({8: w(70, 1), 11: w(75, 1), 12: w(77, 5)}, hhidpn=1010)
    control = person({8: w(70, 1), 11: w(75, 2), 12: w(77, 2), 13: w(79, 6)}, hhidpn=2010)  # 4+ only two waves on
    recurrence = person({8: w(70, 6), 11: w(75, 2), 12: w(77, 4)}, hhidpn=3010)  # depressed before, kept
    depressed_now = person({8: w(70, 1), 11: w(75, 5), 12: w(77, 5)}, hhidpn=4010)
    died = person({8: w(70, 1), 11: w(75, 1), 12: {"status": 5}}, hhidpn=5010)
    skipped = person({8: w(70, 1), 11: w(75, 1), 13: w(79, 6)}, hhidpn=6010)  # no interview at the next wave
    data = chronic(case, control, recurrence, depressed_now, died, skipped, condition="depression")
    assert data.y.tolist() == [1, 0, 1]
    excluded = data.report["excluded"]
    assert excluded["depressed_at_status_interview"] == 1 and excluded["no_cesd_at_next_interview"] == 2
    details = data.report["details"]
    assert details["next_interview_missing"]["died"] == 1 and details["next_interview_missing"]["alive_not_interviewed"] == 0
    assert details["earlier_depression"] == {"cases": 1, "controls": 0}
    assert details["two_wave_window"] == {"cases": 4, "controls": 0}  # case, control, recurrence, skipped
    assert data.report["image_bins"] == 12  # the status interview stays out by default


def test_the_status_interview_goes_into_the_image_when_asked() -> None:
    w = lambda age, cesd: {"age": age, "r{w}cesd": cesd}  # noqa: E731
    one = person({8: w(70, 1), 11: w(75, 3), 12: w(77, 5)})
    frame = RandFrame.from_records([one], columns=chronic_columns())
    data = build_chronic_dataset(frame, "depression", 13, channel_set="extended", static_set="core",
                                 image_through_status=True)
    c = data.channel_names.index("depressive_symptoms")
    assert data.report["image_bins"] == 13 and data.X.shape[2] == 13
    assert data.X[0, c, 12] == 3 and data.X[0, c, 10] == 1  # 74-76 and 70-72
    assert not data.M[0, :, 11].any()  # 72-74 not interviewed; nothing from the label wave (77) anywhere
    condition = build_chronic_dataset(frame, "diabe", 13, channel_set="extended", static_set="core",
                                      image_through_status=True)
    assert condition.report["image_bins"] == 12 and condition.report["image_through_status"] is False  # labelled at it


def test_full_follow_up_keeps_only_status_interviews_a_horizon_before_the_last_wave() -> None:
    early = person({8: {"age": 70}, 11: {"age": 75}}, hhidpn=1010, radage_m=90 * 12)  # 2012 + 6 <= 2022
    late = person({11: {"age": 69}, 14: {"age": 75}}, hhidpn=2010, rabyear=1943, radage_m=78 * 12)  # 2018 + 6 > 2022
    frame = RandFrame.from_records([early, late], columns=chronic_columns())
    data = build_chronic_dataset(frame, "death", 13, 6, death_full_follow_up=True)
    assert data.y.tolist() == [0]
    assert data.report["excluded"]["status_interview_too_late_for_full_follow_up"] == 1
    assert data.report["details"]["full_follow_up"]["last_status_wave_year"] == 2016
    kept_all = build_chronic_dataset(frame, "death", 13, 6)
    assert kept_all.y.tolist() == [0, 1]  # without it, the recent death stays and recent survivors would not


def test_the_prediction_test_runs_on_the_fixture(fixture_path, tmp_path) -> None:
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    smoke, config = module.load_config("smoke"), module.load_config("prediction_test")
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "networks", "training", "benchmarks", "attribution")})
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.counts(args, config)
    counts = json.loads(next(tmp_path.glob("04_hrs_chronic_cnn_counts_*.json")).read_text())
    assert set(counts["prediction"]) == {"death", "depression"}
    assert "two_wave_window" in counts["prediction"]["depression"]["details"]
    module.run(args, config)
    body = json.loads(next(tmp_path.glob("04_hrs_chronic_cnn_run_*.json")).read_text())
    for outcome in ("death", "depression"):
        section = body["conditions"][outcome]
        assert section["dataset"]["image_bins"] == 13 and section["dataset"]["image_through_status"] is True
        assert np.array(section["maps"]["rnn"]["eg_abs"]["all"], dtype=float).shape[1] == 13
    module.comparisons(args, config)
    found = json.loads(next(tmp_path.glob("04_hrs_chronic_cnn_comparisons_*.json")).read_text())
    assert "time_history/cnn - original/cnn" in found["conditions"]["depression"]["summary"]["gaps"]["time_order"]


# --- the canvas design (counts only) ----------------------------------------------------
def canvas(*records: dict, horizons=(10,)):
    frame = RandFrame.from_records(list(records), columns=chronic_columns())
    return canvas_counts(frame, ["diabe"], list(horizons))


def test_canvas_condition_is_read_at_the_last_interview_at_any_age() -> None:
    late = person({3: {"age": 58}, 6: {"age": 64}, 9: {"age": 70, "diabe": 1}}, hhidpn=1010)  # no 74-76 interview
    young = person({12: {"age": 56}, 14: {"age": 60}}, hhidpn=2010, rabyear=1962)
    entry_case = person({5: {"age": 60, "diabe": 1}, 7: {"age": 64, "diabe": 1}}, hhidpn=3010)
    single = person({8: {"age": 80}}, hhidpn=4010)
    teen = person({8: {"age": 45}, 9: {"age": 47}}, hhidpn=5010)  # never 50+
    out = canvas(late, young, entry_case, single, teen)["conditions"]["diabe"]
    assert (out["kept"], out["cases"], out["controls"]) == (3, 2, 1)
    assert out["excluded"]["one_interview_only"] == 1 and out["excluded"]["no_interview_from_50"] == 1
    assert out["cases_already_at_first_interview"] == 1 and out["cases_first_reported_in_the_panel"] == 1
    assert out["by_age_at_label"]["60-70"] == {"n": 2, "cases": 1} and out["by_age_at_label"]["70-80"] == {"n": 1, "cases": 1}
    assert out["by_interviews_before_label"]["2"] == {"n": 1, "cases": 1}


def test_canvas_death_landmarks_are_every_interview_with_one_before_it() -> None:
    # Interviews at 60, 64 and 70; dies at 72. Landmarks at 64 (dies within 10 y) and 70 (dies within 10 y).
    died = person({5: {"age": 60}, 7: {"age": 64}, 10: {"age": 70}}, hhidpn=1010, radage_m=72 * 12)
    # Interviews at 60, 64; alive and interviewed at 76: the landmark at 64 is a known survivor at 10 y.
    alive = person({5: {"age": 60}, 7: {"age": 64}, 13: {"age": 76}}, hhidpn=2010)
    out = canvas(died, alive, horizons=(4, 10))["death_landmark"]
    ten = out["10y"]["every_landmark"]
    assert ten["landmarks"] == 4 and ten["deaths"] == 2 and ten["known_alive"] == 1 and ten["vital_status_unknown"] == 1
    assert ten["people"] == 2 and ten["people_who_died"] == 1
    first = out["10y"]["first_landmark_per_person"]
    assert (first["people_with_a_landmark"], first["deaths"], first["known_alive"]) == (2, 1, 1)
    four = out["4y"]["every_landmark"]  # 64 -> 68: alive at 70 for the first, a death at 72 within 70 -> 74
    assert four["deaths"] == 1
    # Waves 5, 7, 10, 13 are 2000, 2004, 2010, 2016: with h = 10 only landmarks up to 2012 have full follow-up.
    full = out["10y"]["full_follow_up"]
    assert full["last_landmark_wave_year"] == 2012
    assert (full["every_landmark"]["landmarks"], full["every_landmark"]["vital_status_unknown"]) == (3, 0)


def test_canvas_dataset_puts_every_interview_in_its_bin_the_label_one_included() -> None:
    case = person({3: {"age": 58, "r{w}bmi": 31.0}, 6: {"age": 64}, 9: {"age": 70, "diabe": 1, "r{w}bmi": 40.0}},
                  hhidpn=1010)
    old = person({10: {"age": 92, "r{w}bmi": 22.0}, 12: {"age": 99, "r{w}bmi": 21.0}}, hhidpn=2010, rabyear=1910)
    single = person({8: {"age": 66, "r{w}bmi": 27.0}}, hhidpn=3010)  # one interview: left out
    frame = RandFrame.from_records([case, old, single], columns=chronic_columns())
    data = build_canvas_dataset(frame, "diabe", channel_set="core", static_set="core")
    bmi = data.channel_names.index("bmi")
    assert data.X.shape[2] == 25 and data.y.tolist() == [1, 0]
    assert data.report["excluded"]["one_interview_only"] == 1
    assert data.X[0, bmi, 4] == pytest.approx(31.0)  # 58 is bin 5 (58-60)
    assert data.X[0, bmi, 10] == pytest.approx(40.0)  # the label interview, 70, is in view: bin 11
    assert data.X[1, bmi, 21] == pytest.approx(22.0)  # 92 is bin 22 (92-94)
    assert data.X[1, bmi, 24] == pytest.approx(21.0)  # 99 is in the open last bin, 98+
    assert data.label_age.tolist() == pytest.approx([70, 99]) and data.static_names[-1] == "age_at_label"
    assert data.static[:, -1].tolist() == pytest.approx([70, 99])


def test_window_means_follow_the_age_clock() -> None:
    # BMI 30 at 52 and 34 at 56 (window 50-59), 40 at 62 (60-69), nothing at 70+.
    record = person({2: {"age": 52, "r{w}bmi": 30.0}, 4: {"age": 56, "r{w}bmi": 34.0},
                     7: {"age": 62, "r{w}bmi": 40.0}, 11: {"age": 75}})
    data = chronic(record, status_bin=13)
    features = window_features(data, np.arange(data.n), [[50, 60], [60, 70], [70, 200]])
    C = data.X.shape[1]
    bmi = list(data.channel_names).index("bmi")
    assert features[0, bmi] == pytest.approx(32.0)
    assert features[0, C + bmi] == pytest.approx(40.0)
    assert np.isnan(features[0, 2 * C + bmi])


def test_households_never_straddle_folds() -> None:
    rng = np.random.default_rng(0)
    household = np.repeat(np.arange(200), 2)
    y = rng.integers(0, 2, size=400)
    for train, test in household_folds(y, household, 5, seed=1):
        assert not set(household[train]) & set(household[test])


# --- the extended dictionary (D26) --------------------------------------------------
def extended(*records: dict, status_bin: int = 13):
    frame = RandFrame.from_records(list(records), columns=chronic_columns())
    return build_chronic_dataset(frame, "diabe", status_bin, channel_set="extended", static_set="extended")


ROW = {c.name: i for i, c in enumerate(EXTENDED)}
STATIC = {s.varname: j for j, s in enumerate(STATICS)}


def test_extended_set_contains_the_core_and_is_grouped_by_domain() -> None:
    assert {c.name for c in CHANNELS} <= set(ROW)
    domains = [c.stream for c in EXTENDED]
    assert domains == sorted(domains, key=DOMAINS.index)  # rows contiguous by domain, in DOMAINS order


def test_extended_waves_match_the_fixture() -> None:
    for variable in EXTENDED_VARIABLES:
        for source in variable.sources:
            for stem in (source.stem, *source.extra):
                assert set(source.waves) == set(fx.COLUMN_WAVES[stem]), stem  # equal, so a missing wave fails here


def test_extended_dictionary_is_documented() -> None:
    text = (P.PROJECT_ROOT / "doc" / "data" / "hrs.md").read_text()
    for variable in EXTENDED_VARIABLES:
        assert f"`{variable.varname}`" in text, variable.varname
    for static in STATICS:
        assert f"`{static.varname}`" in text, static.varname


def test_extended_recodes() -> None:
    record = person({
        5: {"age": 62, "r{w}unemp": ".x", "h{w}ahous": 0.0, "r{w}mstat": 5, "r{w}mnev": ".n", "r{w}jlocc": 12},
        6: {"age": 64, "r{w}unemp": 1, "h{w}ahous": 250000.0, "r{w}mstat": 1,
            "r{w}sleepfal": 1, "r{w}sleepwkn": 1, "r{w}sleepwke": 3, "r{w}sleeprt": ".d"},  # sleep from wave 6
        7: {"age": 66, "r{w}sleepfal": 2, "r{w}sleeprt": ".d"},
        11: {"age": 75},
    }, rabplace=13, raracem=2, rahispan=0, raedyrs=12, rafeduc=".d", rameduc=8.5)
    data = extended(record)
    X = data.X[0]
    assert X[ROW["unemployed"], 6] == 0.0 and X[ROW["unemployed"], 7] == 1.0  # .x is not unemployed
    assert X[ROW["not_homeowner"], 6] == 1.0 and X[ROW["not_homeowner"], 7] == 0.0
    assert X[ROW["separated_divorced"], 6] == 1.0 and X[ROW["separated_divorced"], 7] == 0.0
    assert X[ROW["married_partnered"], 6] == 0.0 and X[ROW["married_partnered"], 7] == 1.0
    assert np.isnan(X[ROW["sleep_problems"], 6])  # wave 5 predates the sleep items
    assert X[ROW["sleep_problems"], 7] == pytest.approx((1 + 1 + 0) / 3)  # three items answered
    assert np.isnan(X[ROW["sleep_problems"], 8])  # one item only
    S = data.static[0]
    assert S[STATIC["foreign_born"]] == 1 and S[STATIC["black"]] == 1 and S[STATIC["hispanic"]] == 0
    assert S[STATIC["never_married"]] == 1  # .N counts as never married
    assert S[STATIC["lower_occupation"]] == 1  # 12 construction: manual
    assert np.isnan(S[STATIC["father_education"]]) and S[STATIC["mother_education"]] == 8.5


# --- the network --------------------------------------------------------------------------
def test_rnn_reads_the_first_and_the_last_bin() -> None:
    torch.manual_seed(0)
    model = RecurrentClassifier(12, 2, 8, 1, 0.0).eval()
    image, static = torch.randn(3, 3, 12, 12), torch.randn(3, 2)
    for t in (0, 11):  # first and last bin both reach the logit (bidirectional)
        changed = image.clone()
        changed[:, :, :, t] += 1.0
        with torch.no_grad():
            assert not torch.allclose(model(image, static), model(changed, static))


def test_classifier_must_see_the_whole_image() -> None:
    architecture = {"kernels": [[4, 5]], "dilations": [1], "hidden": 8, "causal": False}
    with pytest.raises(ValueError, match="receptive field"):
        build_classifier(architecture, 12, 12, {"width": 8, "dropout": 0.0})


# --- end to end on the fixture ----------------------------------------------------------
def test_schema_report_on_the_fixture_has_no_rows(fixture, fixture_path, tmp_path) -> None:
    report = SecureReport("schema", "hrs", out_dir=tmp_path)
    schema_report(fixture_path, chronic_columns() + ["notacolumn"], report)
    body = json.loads(report.write().read_text())
    assert body["requested"]["absent"] == ["notacolumn"]
    assert body["file"]["stems"]["r{w}diabe"]["waves"] == list(range(1, 17))
    assert "levels" in body["requested"]["columns"]["r3diabe"]
    assert set(body["requested"]["columns"]["rabyear"]["summary"]) >= {"n", "p50"}
    ids = {str(int(v)) for v in fixture.columns["hhidpn"][0]}
    assert not any(i in json.dumps(body) for i in ids if len(i) > 6)  # no person id anywhere
    assert stem_of("r12bmi") == ("r{w}bmi", 12) and stem_of("rabyear") == ("rabyear", None)


def test_counts_on_the_fixture_has_the_canvas_and_no_small_cells(fixture_path, tmp_path) -> None:
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("smoke")
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True})()
    module.counts(args, config)
    body = json.loads(next(tmp_path.glob("04_hrs_chronic_cnn_counts_*.json")).read_text())
    canvas_section = body["canvas"]
    assert set(canvas_section["conditions"]) == set(config["canvas_counts"]["conditions"])
    assert set(canvas_section["death_landmark"]) == {f"{h}y" for h in config["canvas_counts"]["death_horizons"]}

    def leaves(node):
        if isinstance(node, dict):
            for value in node.values():
                yield from leaves(value)
        else:
            yield node
    assert not [v for v in leaves(canvas_section) if isinstance(v, int) and not isinstance(v, bool) and 0 < v < 11]


def test_the_canvas_test_runs_on_the_fixture(fixture_path, tmp_path) -> None:
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    smoke, config = module.load_config("smoke"), module.load_config("canvas_test")
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "networks", "training", "benchmarks", "attribution")})
    config["networks"]["cnn"]["architecture"]["dilations"] = [1, 2, 4, 8]  # as canvas_test: 25 bins in view
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.run(args, config)
    body = json.loads(next(tmp_path.glob("04_hrs_chronic_cnn_run_*.json")).read_text())
    section = body["conditions"]["diabe"]
    assert section["dataset"]["image_bins"] == 25 and section["static_names"][-1] == "age_at_label"
    assert set(section["metrics_mean"]) == ({*BENCHMARKS, "lightgbm_mask", "cnn", "rnn"} - {"elastic_net_cells"})
    assert "elastic_net_cells" not in section["folds"][0]["metrics"]
    assert section["auc_by_age_mean"] and all("lightgbm_mask" in v for v in section["auc_by_age_mean"].values())
    assert np.array(section["maps"]["cnn"]["eg_signed"]["all"], dtype=float).shape[1] == 25


def test_image_variant_keeps_only_the_latest_value_of_each_row_and_drops_rows(fixture_path) -> None:
    frame = read_rand(fixture_path, columns=chronic_columns(["diabe"], "extended"))
    data = build_canvas_dataset(frame, "diabe", "extended", "extended")
    latest = image_variant(data, drop_rows=["bmi"], latest_only=True)
    assert "bmi" not in latest.channel_names and latest.X.shape[1] == data.X.shape[1] - 1
    assert len(latest.channel_domains) == len(latest.channel_names)
    assert np.array_equal(latest.y, data.y) and np.array_equal(latest.static, data.static, equal_nan=True)
    keep = [data.channel_names.index(c) for c in latest.channel_names]
    before = data.M[:, keep, :]
    assert latest.M.sum(axis=2).max() == 1  # one cell per person and row at most
    assert np.array_equal(latest.M.any(axis=2), before.any(axis=2))  # whoever had the row still has it
    K = data.M.shape[2]
    last_before = K - 1 - np.argmax(before[:, :, ::-1], axis=2)
    i, c = np.nonzero(latest.M.any(axis=2))
    assert np.array_equal(np.argmax(latest.M, axis=2)[i, c], last_before[i, c])  # in the latest bin, same value
    assert np.allclose(latest.X[i, c, last_before[i, c]], data.X[:, keep, :][i, c, last_before[i, c]])
    assert np.isnan(latest.X[~latest.M]).all()
    with pytest.raises(Exception):
        image_variant(data, drop_rows=["not_a_row"])


def test_the_canvas_no_bmi_latest_variant_runs_on_the_fixture(fixture_path, tmp_path) -> None:
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    smoke, config = module.load_config("smoke"), module.load_config("canvas_no_bmi")
    config["image_variant"] = {"drop_rows": ["bmi"], "latest_only": True}  # the dropped profile's variant (D60)
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "networks", "training", "benchmarks", "attribution")})
    config["networks"]["cnn"]["architecture"]["dilations"] = [1, 2, 4, 8]
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.run(args, config)
    body = json.loads(next(tmp_path.glob("04_hrs_chronic_cnn_run_*.json")).read_text())
    section = body["conditions"]["diabe"]
    assert "bmi" not in section["channel_names"] and section["image_variant"]["latest_only"] is True
    rows = len(section["channel_names"])
    assert np.array(section["maps"]["rnn"]["eg_abs"]["all"], dtype=float).shape == (rows, 25)


def test_the_history_shuffle_keeps_the_latest_wave_in_place(fixture_path) -> None:
    from utils.data_analysis_04_hrs_chronic_cnn_comparisons import time_shuffled
    frame = read_rand(fixture_path, columns=chronic_columns(["diabe"], "extended"))
    data = build_canvas_dataset(frame, "diabe", "extended", "extended")
    shuffled = time_shuffled(data, "history", np.random.default_rng(0))
    seen = data.M.any(axis=1)
    K = seen.shape[1]
    last = K - 1 - np.argmax(seen[:, ::-1], axis=1)
    rows = np.arange(data.n)
    assert np.array_equal(shuffled.M[rows, :, last], data.M[rows, :, last])
    assert np.allclose(shuffled.X[rows, :, last], data.X[rows, :, last], equal_nan=True)
    assert np.array_equal(shuffled.M.any(axis=1), seen)  # the same bins observed
    many = seen.sum(axis=1) >= 3
    assert not np.array_equal(shuffled.M[many], data.M[many]) or not np.allclose(
        shuffled.X[many], data.X[many], equal_nan=True)  # something earlier moved


def test_the_canvas_time_order_comparison_runs_on_the_fixture(fixture_path, tmp_path) -> None:
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    smoke, config = module.load_config("smoke"), module.load_config("canvas_time_order")
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "networks", "training", "benchmarks", "attribution")})
    config["networks"]["cnn"]["architecture"]["dilations"] = [1, 2, 4, 8]
    config["conditions"] = ["diabe"]
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.comparisons(args, config)
    body = json.loads(next(tmp_path.glob("04_hrs_chronic_cnn_comparisons_*.json")).read_text())
    summary = body["conditions"]["diabe"]["summary"]
    gaps = summary["gaps"]["time_order"]
    assert "time_history/rnn - original/rnn" in gaps and "time_history/lightgbm_cells - original/lightgbm_cells" in gaps
    assert "time_person/cnn - time_history/cnn" in gaps
    assert not any(k.startswith("time_fixed") for k in summary["models"])


def test_the_analysis_runs_end_to_end_on_the_fixture(fixture_path, tmp_path) -> None:
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("smoke")
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.run(args, config)
    body = json.loads(next(tmp_path.glob("04_hrs_chronic_cnn_run_*.json")).read_text())
    assert set(body["conditions"]) == {"diabe", "death"}
    section = body["conditions"]["diabe"]
    assert set(section["metrics_mean"]) == {*BENCHMARKS, "cnn", "rnn"}
    tuning = section["folds"][0]["benchmarks"]
    assert {"lightgbm_snapshot", "lightgbm_summary", "lightgbm_cells", "elastic_net_cells"} <= set(tuning)
    rows = len(EXTENDED)
    assert np.array(section["maps"]["cnn"]["eg_abs"]["difference"], dtype=float).shape == (rows, 12)
    assert np.array(section["maps"]["rnn"]["eg_signed"]["all"], dtype=float).shape == (rows, 12)
    assert len(body["meta"]["channel_domains"]) == rows and len(body["meta"]["static_names"]) == len(STATICS)
    assert set(section["dataset"]["static_missing_fraction"]) == set(body["meta"]["static_names"])
    assert all(set(kinds) == {"eg_signed", "eg_abs"} for kinds in section["maps"].values())  # no Grad-CAM (D58)
    assert body["config"]["attribution"]["reference"] == "observed"
    sanity = section["folds"][0]["sanity"]
    assert {"cnn_param_random_eg_mass_ratio", "rnn_label_random_eg_similarity"} <= set(sanity)
    # D56: every network an ensemble of ensemble_folds members, each also scored alone
    k = config["training"]["ensemble_folds"]
    assert set(section["members_mean"]) == {"cnn", "rnn"} and "auc" in section["members_mean"]["cnn"]
    fold0 = section["folds"][0]["cnn"]
    assert fold0["members"]["n"] == len(fold0["members"]["auc"]) == len(fold0["best_epoch"]) == k


def test_average_image_is_peer_standardised_and_suppressed(fixture_path, tmp_path) -> None:
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("smoke")
    frame = read_rand(fixture_path, columns=chronic_columns(["diabe"], config["channel_set"]))
    data = build_chronic_dataset(frame, "diabe", 13, 10, config["channel_set"], config["static_set"])
    totals = average_image(data, 11)
    thick = totals["all/count"] >= 11
    mean_all = totals["all/total"][thick] / totals["all/count"][thick]
    assert np.allclose(mean_all, 0.0, atol=1e-9)  # everyone together sits at their peers' mean

    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": ["diabe"], "status_bin": 13})()
    module.images(args, config)
    path = next(tmp_path.glob("04_hrs_chronic_cnn_images_*.json"))
    images = json.loads(path.read_text())["conditions"]["diabe"]["images"]
    cases = np.array(images["cases"], dtype=float)
    assert cases.shape == (len(EXTENDED), 12)
    thin = (totals["cases/count"] < 11) | ~np.isfinite(totals["peer_sd"])
    assert np.isnan(cases[thin]).all()
    difference = np.array(images["difference"], dtype=float)
    both = np.isfinite(cases) & np.isfinite(np.array(images["controls"], dtype=float))
    assert np.allclose(difference[both], (cases - np.array(images["controls"], dtype=float))[both])
    share = np.array(images["observed_share"], dtype=float)
    assert np.nanmax(share) <= 1.0 and np.isnan(share[totals["all/count"] < 11]).all()

    out = tmp_path / "figures"
    style = module.load_style(module.NOTEBOOK)
    fig = average_image_figure(json.loads(path.read_text())["conditions"]["diabe"],
                               json.loads(path.read_text())["meta"]["channel_names"], style,
                               json.loads(path.read_text())["meta"]["channel_domains"])
    out.mkdir()
    fig.savefig(out / "average.png")
    assert (out / "average.png").stat().st_size > 0


def test_kernel_experiment_runs_every_arm_on_the_fixture(fixture_path, tmp_path) -> None:
    """D30: the `kernels` profile, shrunk to seconds, end to end with its figures."""
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("kernels")
    smoke = module.load_config("smoke")
    assert config["run_benchmarks"] is False and len(config["networks"]) == 15 and config["conditions"] == ["diabe"]
    for arm in config["networks"].values():
        arm["grid"] = {"width": [6], "lr": [0.003], "weight_decay": [0.0001], "dropout": [0.1]}
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "training", "attribution", "device")})
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.run(args, config)
    report = next(tmp_path.glob("04_hrs_chronic_cnn_run_*.json"))
    body = json.loads(report.read_text())
    section = body["conditions"]["diabe"]
    assert set(section["metrics_mean"]) == set(config["networks"])  # no benchmarks, no RNN
    for arm in config["networks"]:
        assert np.array(section["maps"][arm]["eg_abs"]["difference"], dtype=float).shape == (len(EXTENDED), 12)
    figures = type("Args", (), {"report": str(report), "reference": [("rnn", "0.750")]})()
    style_dir = tmp_path / "figs"
    module.savedir = lambda style: style_dir  # keep the test's figures out of output/
    module.figures(figures)
    assert len(list(style_dir.glob("kernels_diabe_*"))) == 2 * len(module.load_style(module.NOTEBOOK)["formats"])  # AUC, |EG|


def test_row_permutation_round_trips() -> None:
    from utils.data_analysis_04_hrs_chronic_cnn_stability import domain_permutation, unpermute

    domains = tuple(c.stream for c in EXTENDED)
    order = domain_permutation(domains, np.random.default_rng(0))
    assert [domains[i] for i in order] == list(domains)  # rows stay inside their domain
    original = np.arange(len(domains) * 3, dtype=float).reshape(len(domains), 3)
    assert np.array_equal(unpermute(original[order], order), original)


def test_stability_runs_on_the_fixture(fixture_path, tmp_path) -> None:
    """D31: the `stability` command, shrunk to seconds, end to end with its figures."""
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("stability")
    smoke = module.load_config("smoke")
    for name, net in config["networks"].items():
        net["grid"] = smoke["networks"]["rnn" if name == "rnn" else "cnn"]["grid"]
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "training", "attribution", "device", "benchmarks")})
    config["stability"].update({"seeds": 2, "permutations": 1, "deletion_k": [1, 3], "random_draws": 1})
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.stability(args, config)
    report = next(tmp_path.glob("04_hrs_chronic_cnn_stability_*.json"))
    body = json.loads(report.read_text())
    summary = body["conditions"]["diabe"]["summary"]
    assert {"cnn/eg", "rnn/eg", "k1x5/eg"} <= set(summary["seed"])
    assert not any("gradcam" in key for key in summary["seed"])  # D58
    assert "rnn/eg ~ lightgbm_cells/shap" in summary["cross_model"]
    assert len(summary["faithfulness"]["cnn"]["top_auc"]) == 2
    style_dir = tmp_path / "figs"
    module.savedir = lambda style: style_dir
    module.figures(type("Args", (), {"report": str(report), "reference": None})())
    assert len(list(style_dir.glob("stability_diabe_*"))) == 4 * len(module.load_style(module.NOTEBOOK)["formats"])


def test_household_subsample_is_nested_and_whole_households() -> None:
    from utils.data_analysis_04_hrs_chronic_cnn_learning_curve import household_subsample

    household = np.repeat(np.arange(50), 2)  # two people per household
    rows = np.arange(100)
    rng = np.random.default_rng(0)
    small, order = household_subsample(rows, household, 0.2, rng)
    large, _ = household_subsample(rows, household, 0.6, rng, order)
    assert set(small) < set(large)  # the larger share holds the smaller one
    assert len(small) == 20 and len(large) == 60
    assert all((household[small] == h).sum() == 2 for h in np.unique(household[small]))  # never half a household


def test_learning_curve_runs_on_the_fixture(fixture_path, tmp_path) -> None:
    """D32: the `learning-curve` command, shrunk to seconds, end to end with its figure."""
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("learning_curve")
    smoke = module.load_config("smoke")
    config["networks"] = smoke["networks"]
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "training", "device", "benchmarks")})
    config["conditions"] = ["diabe"]
    config["learning_curve"].update({"shares": [0.5, 1.0], "repeats": 2,
                                     "benchmarks": ["logistic_static", "lightgbm_summary"]})
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.learning_curve(args, config)
    report = next(tmp_path.glob("04_hrs_chronic_cnn_learning_curve_*.json"))
    body = json.loads(report.read_text())
    section = body["conditions"]["diabe"]
    summary = section["summary"]
    assert set(summary["curve"]) == {"logistic_static", "lightgbm_summary", "cnn", "rnn"}
    assert summary["curve"]["cnn"]["share"] == [0.5, 1.0]
    # 2 folds x (2 repeats at 50% + 1 at 100%)
    assert len(section["units"]) == 6 and summary["curve"]["rnn"]["units"] == [4, 2]
    assert summary["curve"]["cnn"]["n_train"][0] < summary["curve"]["cnn"]["n_train"][1]
    assert {"logistic_static", "lightgbm_summary", "best"} == set(summary["gaps"]["rnn"])
    assert "per_doubling" in summary["gaps"]["cnn"]["best"]
    assert {"cnn", "rnn"} == set(section["units"][0]["members"])  # D56: the members alone, per share
    style_dir = tmp_path / "figs"
    module.savedir = lambda style: style_dir
    module.figures(type("Args", (), {"report": str(report), "reference": None})())
    assert len(list(style_dir.glob("learning_curve_diabe_*"))) == len(module.load_style(module.NOTEBOOK)["formats"])


def test_concordance_averages_to_the_auc() -> None:
    from sklearn.metrics import roc_auc_score
    from utils.data_analysis_04_hrs_chronic_cnn_subgroups import concordance

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.round(rng.random(200) + 0.3 * y, 1)  # rounded, so there are ties
    c = concordance(y, p)
    assert np.isclose(c[y == 1].mean(), roc_auc_score(y, p)) and np.isclose(c[y == 0].mean(), roc_auc_score(y, p))
    assert ((c >= 0) & (c <= 1)).all()


def test_subgroups_runs_on_the_fixture(fixture_path, tmp_path) -> None:
    """D34: the `subgroups` command, shrunk to seconds, end to end with its figures."""
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("subgroups")
    smoke = module.load_config("smoke")
    config["networks"] = smoke["networks"]
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "training", "device", "benchmarks", "attribution")})
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.subgroups(args, config)
    report = next(tmp_path.glob("04_hrs_chronic_cnn_subgroups_*.json"))
    body = json.loads(report.read_text())
    summary = body["conditions"]["diabe"]["summary"]
    groups = summary["predictability"]["groups"]
    assert {f"cases_q{k}" for k in range(1, 6)} | {"cases", "controls"} <= set(groups)
    assert "sex/female" in summary["subgroups"] and "static_risk/q5" in summary["subgroups"]
    assert set(summary["disagreement"]["cnn"]["groups"]) == {
        "cases_network_better", "cases_reference_better", "controls_network_better", "controls_reference_better"}
    text = report.read_text()
    assert "hhidpn" not in text and '"p": {' not in text  # no per-person arrays
    style_dir = tmp_path / "figs"
    module.savedir = lambda style: style_dir
    module.figures(type("Args", (), {"report": str(report), "reference": None})())
    assert len(list(style_dir.glob("subgroups_diabe_*"))) == 3 * len(module.load_style(module.NOTEBOOK)["formats"])


def test_patterns_runs_on_the_fixture(fixture_path, tmp_path) -> None:
    """D55: the `patterns` command on 6-year death, shrunk to seconds, end to end with its figures."""
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("patterns")
    smoke = module.load_config("smoke")
    config["networks"] = smoke["networks"]
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "training", "device", "benchmarks")})
    config["patterns"]["extra_networks"] = {"records": {"architecture": {"type": "records", "layers": 1, "bidirectional": True},
                                                        "grid": {"hidden": [8], "lr": [0.003], "weight_decay": [0.0001],
                                                                 "dropout": [0.1]}}}
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.patterns(args, config)
    report = next(tmp_path.glob("04_hrs_chronic_cnn_patterns_*.json"))
    body = json.loads(report.read_text())
    assert "error" not in body, body.get("error")
    summary = body["conditions"]["death"]["summary"]
    assert summary["networks"] == ["cnn", "rnn", "records"]
    assert "lightgbm_static" in summary["models"] and "f1" in summary["all"]["models"]["lightgbm_static"]
    assert {"accumulation/0", "accumulation/3+", "events/left_work/in_60_67", "events/any/sensitive_only"} <= set(
        summary["groups"])
    assert summary["definitions"]["column_ages"]["68_76"] == [68.0, 70.0, 72.0, 74.0]  # the status interview's bin
    assert "events/bmi_loss/in_68_76 vs events/bmi_loss/none" in summary["contrasts"]
    text = report.read_text()
    assert "hhidpn" not in text and '"p": {' not in text  # no per-person arrays
    style_dir = tmp_path / "figs"
    module.savedir = lambda style: style_dir
    module.figures(type("Args", (), {"report": str(report), "reference": None})())
    assert len(list(style_dir.glob("patterns_death_*"))) == 5 * len(module.load_style(module.NOTEBOOK)["formats"])


def test_pathway_stability_finds_planted_pathways_and_not_noise() -> None:
    """D35: two planted pathways recur under seeds, bootstrap and folds at k = 2; pure noise does not."""
    from utils.data_analysis_04_hrs_chronic_cnn_pathways import kmeans, pathway_vectors, stability

    rng = np.random.default_rng(0)
    n, C, T = 600, 6, 4
    M = np.ones((n, C, T))
    path = rng.integers(0, 2, n)
    eg = rng.normal(0, 0.05, (n, C, T))
    eg[path == 0, 0] += 1.0   # pathway A: row 0 pushes up
    eg[path == 1, 3] += 1.0   # pathway B: row 3 pushes up
    V = pathway_vectors(eg, M)
    assert np.allclose(np.abs(V).sum(axis=1) <= 1 + 1e-9, True)
    replicate = pathway_vectors(eg + rng.normal(0, 0.05, eg.shape), M)
    fold = np.arange(n) % 5
    spec = {"n_init": 5, "bootstrap": 5, "stable": {"jaccard": 0.75, "cosine": 0.8}}
    labels, centroids = kmeans(V, 2, 0, 5)
    st = stability(V, labels, centroids, [replicate], fold, 2, spec, 0)
    assert all(st["stable"]) and st["seed_ari"] > 0.95
    noise = rng.normal(0, 1, (n, C))
    labels, centroids = kmeans(noise, 4, 0, 5)
    st = stability(noise, labels, centroids, [rng.normal(0, 1, (n, C))], fold, 4, spec, 0)
    assert not all(st["stable"])


def test_dropping_a_dominant_row_lets_smaller_pathways_separate() -> None:
    """D36: a dominant row splits cases on its sign; left out, two planted pathways in smaller rows come back."""
    from utils.data_analysis_04_hrs_chronic_cnn_pathways import kmeans, pathway_vectors, stability

    rng = np.random.default_rng(1)
    n, C, T = 600, 6, 4
    M = np.ones((n, C, T))
    path = rng.integers(0, 2, n)
    eg = rng.normal(0, 0.02, (n, C, T))
    eg[:, 0] += rng.choice([-2.0, 2.0], n)[:, None]   # dominant row, sign unrelated to the pathway
    eg[path == 0, 2] += 0.3
    eg[path == 1, 4] += 0.3
    kept = [1, 2, 3, 4, 5]
    V = pathway_vectors(eg, M, rows_kept=kept)
    assert V.shape == (n, 5) and np.all(np.abs(V).sum(axis=1) <= 1 + 1e-9)
    with_row = kmeans(pathway_vectors(eg, M), 2, 0, 5)[0]
    labels, centroids = kmeans(V, 2, 0, 5)
    agree = lambda a: max((a == path).mean(), (a != path).mean())
    assert agree(with_row) < 0.7 and agree(labels) > 0.95
    replicate = pathway_vectors(eg + rng.normal(0, 0.02, eg.shape), M, rows_kept=kept)
    spec = {"n_init": 5, "bootstrap": 5, "stable": {"jaccard": 0.75, "cosine": 0.8}}
    assert all(stability(V, labels, centroids, [replicate], np.arange(n) % 5, 2, spec, 0)["stable"])


@pytest.mark.parametrize("profile", ["pathways", "pathways_no_bmi"])
def test_pathways_runs_on_the_fixture(fixture_path, tmp_path, profile) -> None:
    """D35, D36: the `pathways` command, shrunk to seconds, end to end with its figures."""
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config(profile)
    smoke = module.load_config("smoke")
    config["networks"] = smoke["networks"]
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "training", "device", "benchmarks", "attribution")})
    config["pathways"] = {**config["pathways"], "k": [2, 3], "seeds": 1, "bootstrap": 2, "n_init": 2}
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.pathways(args, config)
    report = next(tmp_path.glob("04_hrs_chronic_cnn_pathways_*.json"))
    body = json.loads(report.read_text())
    summary = body["conditions"]["diabe"]["summary"]
    assert set(summary["by_k"]) == {"cnn", "rnn"} and set(summary["cross_model"]) == {"2", "3"}
    dropped = ["bmi"] if profile == "pathways_no_bmi" else []
    assert summary["dropped_rows"] == dropped and ("bmi" in summary["vector_names"]) == (not dropped)
    assert len(summary["vector_names"]) == len(body["meta"]["channel_names"]) - len(dropped)
    for net in ("cnn", "rnn"):
        assert len(summary["by_k"][net]["3"]["clusters"]) == 3
        assert summary["chosen_k"][net] in (None, 2, 3)
    text = report.read_text()
    assert "hhidpn" not in text and '"labels"' not in text and '"p": {' not in text  # no per-person arrays
    style_dir = tmp_path / "figs"
    module.savedir = lambda style: style_dir
    module.figures(type("Args", (), {"report": str(report), "reference": None})())
    stem = "pathways_no_bmi_diabe_*" if dropped else "pathways_diabe_*"
    assert len(list(style_dir.glob(stem))) == 5 * len(module.load_style(module.NOTEBOOK)["formats"])


def test_scaling_profile_runs_every_arm_on_the_fixture(fixture_path, tmp_path) -> None:
    """D33: the `scaling` profile, shrunk to seconds; per-channel arms report their parameters."""
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("scaling")
    smoke = module.load_config("smoke")
    assert config["run_benchmarks"] is False and len(config["networks"]) == 6
    for name, arm in config["networks"].items():
        kind = "rnn" if name.startswith("rnn") else "cnn"
        arm["architecture"] = {**smoke["networks"][kind]["architecture"], "type": kind}
        arm["grid"] = smoke["networks"][kind]["grid"]
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "training", "attribution", "device")})
    config["conditions"] = ["diabe"]
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.run(args, config)
    report = next(tmp_path.glob("04_hrs_chronic_cnn_run_*.json"))
    section = json.loads(report.read_text())["conditions"]["diabe"]
    assert set(section["metrics_mean"]) == set(config["networks"])
    fold = section["folds"][0]
    assert "image_scaling" not in fold["cnn"]
    scaling = fold["cnn_minmax"]["image_scaling"]
    assert scaling["method"] == "channel_minmax" and len(scaling["lower"]) == len(EXTENDED)
    assert "minimum" not in scaling and "maximum" not in scaling  # one person's values stay local (D22)
    figures = type("Args", (), {"report": str(report), "reference": None})()
    style_dir = tmp_path / "figs"
    module.savedir = lambda style: style_dir
    module.figures(figures)
    assert len(list(style_dir.glob("scaling_diabe_*"))) == 2 * len(module.load_style(module.NOTEBOOK)["formats"])


# --- D38-D40: time order, inputs, stacking ------------------------------------------------------
@pytest.fixture(scope="module")
def extended_diabetes(fixture_path):
    frame = read_rand(fixture_path, columns=chronic_columns(["diabe"], "extended"))
    return build_chronic_dataset(frame, "diabe", 13, 10, "extended", "extended")


def test_time_shuffles_keep_each_persons_values(extended_diabetes) -> None:
    """D38: ``fixed`` moves every person's bins the same way; ``person`` shuffles only observed bins."""
    from utils.data_analysis_04_hrs_chronic_cnn_comparisons import time_shuffled
    from utils.shared_hrs_ingest import _delta

    data = extended_diabetes
    seen = data.M.any(axis=1)
    fixed = time_shuffled(data, "fixed", np.random.default_rng(0))
    order = [next(j for j in range(data.X.shape[2]) if np.array_equal(fixed.M[:, :, k], data.M[:, :, j])
                  and np.allclose(fixed.X[:, :, k], data.X[:, :, j], equal_nan=True)) for k in range(data.X.shape[2])]
    assert sorted(order) == list(range(data.X.shape[2])) and order != sorted(order)
    person = time_shuffled(data, "person", np.random.default_rng(0))
    assert np.array_equal(person.M.any(axis=1), seen)  # whole-bin gaps (before entry, after exit) stay put
    for shuffled in (fixed, person):
        assert np.array_equal(shuffled.Delta, _delta(shuffled.M))
        assert np.array_equal(shuffled.M.sum(axis=2), data.M.sum(axis=2))  # each row keeps its observations
        assert np.allclose(np.nansum(shuffled.X, axis=2), np.nansum(data.X, axis=2))
    moved = [(person.M[i] != data.M[i]).any() for i in range(data.n) if seen[i].sum() > 2]
    assert np.mean(moved) > 0.5
    with pytest.raises(ValueError):
        time_shuffled(data, "reverse", np.random.default_rng(0))


def test_row_variants_rewrite_only_the_bmi_row(extended_diabetes) -> None:
    """D41: each arm touches the BMI row alone, as defined; people never observed are unchanged."""
    from utils.data_analysis_04_hrs_chronic_cnn_comparisons import row_variant
    from utils.shared_hrs_ingest import _delta

    data = extended_diabetes
    c = data.channel_names.index("bmi")
    others = np.arange(len(data.channel_names)) != c
    x, m = data.X[:, c, :], data.M[:, c, :]
    seen = m.any(axis=1)
    assert seen.mean() > 0.5 and (m.sum(axis=1) > 1).mean() > 0.3
    arms = {how: row_variant(data, "bmi", how, np.random.default_rng(0)) for how in ("none", "single", "level", "shuffled")}
    for how, varied in arms.items():
        assert np.array_equal(varied.M[:, others], data.M[:, others]), how
        assert np.allclose(varied.X[:, others], data.X[:, others], equal_nan=True), how
        assert np.array_equal(varied.Delta, _delta(varied.M)), how
        assert np.isnan(varied.X[:, c][~varied.M[:, c]]).all(), how
    assert not arms["none"].M[:, c].any()
    single = arms["single"]
    assert np.array_equal(single.M[:, c].sum(axis=1), seen.astype(int))
    last = data.X.shape[2] - 1 - np.argmax(m[:, ::-1], axis=1)
    rows = np.flatnonzero(seen)
    assert np.allclose(single.X[rows, c, last[rows]], x[rows, last[rows]])
    for how in ("level", "shuffled"):
        assert np.array_equal(arms[how].M[:, c], m), how  # observation pattern kept
    level = arms["level"].X[:, c]
    for i in rows[:200]:
        assert np.allclose(level[i, m[i]], x[i, m[i]].mean())
        assert np.allclose(np.sort(arms["shuffled"].X[i, c, m[i]]), np.sort(x[i, m[i]]))
    moved = [not np.allclose(arms["shuffled"].X[i, c, m[i]], x[i, m[i]]) for i in rows if np.unique(x[i, m[i]]).size > 2]
    assert np.mean(moved) > 0.5
    with pytest.raises(ValueError):
        row_variant(data, "bmi", "reverse", np.random.default_rng(0))
    with pytest.raises(ValueError):
        row_variant(data, "not_a_row", "none", np.random.default_rng(0))


def test_image_only_drops_the_statics_from_every_input(extended_diabetes) -> None:
    """D39: no static column reaches the networks' heads or the benchmarks' features."""
    from utils.data_analysis_04_hrs_chronic_cnn import build_network, fit_scaler, tensors
    from utils.data_analysis_04_hrs_chronic_cnn_benchmarks import cell_features, summary_features
    from utils.data_analysis_04_hrs_chronic_cnn_comparisons import image_only

    data, bare = extended_diabetes, image_only(extended_diabetes)
    rows = np.arange(50)
    P_ = data.static.shape[1]
    assert bare.static.shape == (data.n, 0) and bare.static_names == ()
    assert summary_features(bare, rows).shape[1] == summary_features(data, rows).shape[1] - P_
    assert cell_features(bare, rows).shape[1] == cell_features(data, rows).shape[1] - P_
    image, static, _ = tensors(bare, rows, fit_scaler(bare, rows))
    assert static.shape == (50, 0)
    for network, arch, hyper in (("cnn", {"kernels": [[4, 5]], "dilations": [1, 2, 4], "hidden": 8, "causal": False},
                                  {"width": 4, "dropout": 0.0}),
                                 ("rnn", {"layers": 1, "bidirectional": True}, {"hidden": 4, "dropout": 0.0})):
        model = build_network(network, arch, image.shape[2], image.shape[3], hyper, n_static=0)
        assert model(image, static).shape == (50,)


def test_stack_weighs_the_informative_model_and_gaps_are_paired() -> None:
    """D40: inner predictions alone set the weights; a gap's interval is over folds."""
    from utils.data_analysis_04_hrs_chronic_cnn_comparisons import paired_gap, stack

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    signal = lambda: 1 / (1 + np.exp(-(2 * y - 1) * 1.5 + rng.normal(0, 1, len(y))))  # noqa: E731
    p_inner = {"good": signal(), "noise": rng.uniform(0.05, 0.95, len(y))}
    p_test = {"good": signal(), "noise": rng.uniform(0.05, 0.95, len(y))}
    p, weights = stack(p_inner, y, p_test, ["good", "noise"], C=1.0)
    assert weights["good"] > 0.5 and abs(weights["noise"]) < 0.2 and p.shape == y.shape
    gap = paired_gap([0.71, 0.72, 0.70, 0.73, 0.72], [0.70, 0.71, 0.70, 0.71, 0.71])
    assert gap["mean"] == pytest.approx(0.01) and gap["lo"] < gap["mean"] < gap["hi"] and 0 < gap["p"] < 1


def test_comparisons_runs_on_the_fixture(fixture_path, tmp_path) -> None:
    """D38-D40: the `comparisons` command, shrunk to seconds, end to end with its figure."""
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("full")
    smoke = module.load_config("smoke")
    config["networks"] = smoke["networks"]
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "training", "device", "benchmarks")})
    config["conditions"] = ["diabe"]
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.comparisons(args, config)
    report = next(tmp_path.glob("04_hrs_chronic_cnn_comparisons_*.json"))
    body = json.loads(report.read_text())
    summary = body["conditions"]["diabe"]["summary"]
    for key in ("original/cnn", "original/logistic_static", "time_history/rnn", "time_person/lightgbm_cells",
                "time_history/lightgbm_cells",
                "image_only/cnn", "image_only/lightgbm_summary", "statics_only/lightgbm_static",
                "stack/all", "stack/benchmarks", "stack/networks", "average/all"):
        assert key in summary["models"], key
    assert not any(k.startswith("time_fixed") for k in summary["models"])  # v2 default arms: person, history (D47)
    assert "stack/all - stack/benchmarks" in summary["gaps"]["ensemble"]
    assert "image_only/rnn - original/rnn" in summary["gaps"]["inputs"]
    assert set(summary["stack_weights"]["all"]) == {"logistic_summary", "lightgbm_summary", "lightgbm_cells", "cnn", "rnn"}
    assert len(body["conditions"]["diabe"]["folds"]) == config["outer_folds"]
    assert {"original/cnn", "original/rnn", "time_history/rnn", "image_only/cnn"} <= set(summary["members_mean"])
    text = report.read_text()
    assert "hhidpn" not in text and '"p": [' not in text  # no per-person arrays
    style_dir = tmp_path / "figs"
    module.savedir = lambda style: style_dir
    module.figures(type("Args", (), {"report": str(report), "reference": None})())
    assert len(list(style_dir.glob("comparisons_diabe_*"))) == len(module.load_style(module.NOTEBOOK)["formats"])


def test_format_profile_runs_on_the_fixture(fixture_path, tmp_path) -> None:
    """D53: the `format` profile, shrunk to seconds: the flat MLP and the records GRU on the HRS clock."""
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("format")
    assert config["comparisons"]["parts"] == ["format"] and set(config["comparisons"]["format"]["networks"]) == {"flat", "records"}
    smoke = module.load_config("smoke")
    config["networks"] = smoke["networks"]
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "training", "device", "benchmarks")})
    for net in config["comparisons"]["format"]["networks"].values():
        net["grid"] = {**net["grid"], "hidden": [8], "lr": [0.003], "dropout": [0.1]}
    config["conditions"] = ["diabe"]
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.comparisons(args, config)
    body = json.loads(next(tmp_path.glob("04_hrs_chronic_cnn_comparisons_*.json")).read_text())
    gaps = body["conditions"]["diabe"]["summary"]["gaps"]["format"]
    assert {"format/flat - original/cnn", "format/records - original/rnn",
            "format/records - original/lightgbm_cells", "format/flat - original/logistic_summary"} <= set(gaps)


def test_bmi_trajectory_profile_runs_on_the_fixture(fixture_path, tmp_path) -> None:
    """D41: the `bmi_trajectory` profile, shrunk to seconds: only its part, gaps to the original and to no BMI."""
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("bmi_trajectory")
    smoke = module.load_config("smoke")
    config["networks"] = smoke["networks"]
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "training", "device", "benchmarks")})
    config["conditions"] = ["diabe"]
    assert config["comparisons"]["parts"] == ["bmi_trajectory"] and "time_order" in config["comparisons"]
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.comparisons(args, config)
    report = next(tmp_path.glob("04_hrs_chronic_cnn_comparisons_*.json"))
    body = json.loads(report.read_text())
    summary = body["conditions"]["diabe"]["summary"]
    for how in ("none", "single", "level", "shuffled"):
        for m in ("cnn", "rnn", "lightgbm_summary", "lightgbm_cells"):
            assert f"bmi_{how}/{m}" in summary["models"], (how, m)
    assert not any(k.startswith(("time_", "image_only", "stack/")) for k in summary["models"])
    gaps = summary["gaps"]["bmi_trajectory"]
    assert "bmi_level/rnn - original/rnn" in gaps and "bmi_single/lightgbm_cells - bmi_none/lightgbm_cells" in gaps
    assert "bmi_none/cnn - bmi_none/cnn" not in gaps
    assert not summary["gaps"]["time_order"] and not summary["gaps"]["ensemble"]
    style_dir = tmp_path / "figs"
    module.savedir = lambda style: style_dir
    module.figures(type("Args", (), {"report": str(report), "reference": None})())
    assert len(list(style_dir.glob("comparisons_diabe_*"))) == len(module.load_style(module.NOTEBOOK)["formats"])


@pytest.mark.parametrize("profile, condition, row", [("row_trajectory_heart", "hearte", "depressive_symptoms"),
                                                     ("row_trajectory_death_activity", "death", "vigorous_activity"),
                                                     ("row_trajectory_death_smoking", "death", "smoking"),
                                                     ("row_trajectory_depression", "depression", "depressive_symptoms")])
def test_row_trajectory_profiles_run_on_the_fixture(fixture_path, tmp_path, profile, condition, row) -> None:
    """D41's arms on another outcome's top row, shrunk to seconds: the arms are named by that row."""
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config(profile)
    assert config["conditions"] == [condition] and config["comparisons"]["bmi_trajectory"]["row"] == row
    smoke = module.load_config("smoke")
    config["networks"] = smoke["networks"]
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "training", "device", "benchmarks")})
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.comparisons(args, config)
    body = json.loads(next(tmp_path.glob("04_hrs_chronic_cnn_comparisons_*.json")).read_text())
    summary = body["conditions"][condition]["summary"]
    for how in ("none", "single", "level", "shuffled"):
        for m in ("cnn", "rnn", "lightgbm_summary", "lightgbm_cells"):
            assert f"{row}_{how}/{m}" in summary["models"], (how, m)
    assert f"{row}_single/rnn - original/rnn" in summary["gaps"]["bmi_trajectory"]


def test_rows_variant_shuffles_the_socioeconomic_rows_together(extended_diabetes) -> None:
    """D42: the group moves with one permutation per person; other rows and the group's values are kept."""
    from utils.data_analysis_04_hrs_chronic_cnn_comparisons import rows_variant
    from utils.shared_hrs_ingest import _delta

    data = extended_diabetes
    rows = ["income", "wealth", "working", "medicaid"]
    c = [data.channel_names.index(r) for r in rows]
    others = np.setdiff1d(np.arange(len(data.channel_names)), c)
    arms = {how: rows_variant(data, rows, how, np.random.default_rng(0)) for how in ("none", "level", "shuffled")}
    for how, varied in arms.items():
        assert np.array_equal(varied.M[:, others], data.M[:, others]), how
        assert np.allclose(varied.X[:, others], data.X[:, others], equal_nan=True), how
        assert np.array_equal(varied.Delta, _delta(varied.M)), how
    assert not arms["none"].M[:, c].any()
    shuffled = arms["shuffled"]
    seen = data.M[:, c, :].any(axis=1)
    many = np.flatnonzero(seen.sum(axis=1) > 2)
    assert many.size > 20
    moved = 0
    for i in many[:200]:
        bins = np.flatnonzero(seen[i])
        assert np.array_equal(shuffled.M[i][:, ~seen[i]][c], data.M[i][:, ~seen[i]][c])  # unseen bins stay empty
        before = {tuple(np.nan_to_num(data.X[i, c, b], nan=-9)) for b in bins}
        after = {tuple(np.nan_to_num(shuffled.X[i, c, b], nan=-9)) for b in bins}
        assert before == after  # whole columns of the group move together
        moved += not np.allclose(shuffled.X[i][np.ix_(c, bins)], data.X[i][np.ix_(c, bins)], equal_nan=True)
    assert moved > 0.5 * min(len(many), 200)
    with pytest.raises(ValueError):
        rows_variant(data, rows, "single", np.random.default_rng(0))
    with pytest.raises(ValueError):
        rows_variant(data, ["income", "not_a_row"], "none", np.random.default_rng(0))


def test_strata_split_people_by_change_and_events() -> None:
    """D42: under-two-wave people apart, thirds of change among the rest, events from a later fall or rise."""
    from utils.data_analysis_04_hrs_chronic_cnn_comparisons import _swing, strata

    x = np.array([[5.0, 4.5, 3.9, np.nan], [1.0, np.nan, 2.0, 2.5], [3.0, 3.0, np.nan, np.nan], [2.0, np.nan, np.nan, np.nan]])
    m = ~np.isnan(x)
    assert _swing(x, m, "fall", 1.0).tolist() == [True, False, False, False]
    assert _swing(x, m, "rise", 1.0).tolist() == [False, True, False, False]
    assert _swing(x, m, "fall", 1.2).tolist() == [False, False, False, False]

    rng = np.random.default_rng(0)
    n, K = 300, 6
    X = rng.normal(size=(n, 2, K))
    X[:100] = X[:100, :, :1]  # flat
    X[200:] *= 4  # volatile
    M = np.ones_like(X, dtype=bool)
    M[-10:, :, 1:] = False  # one wave only
    X[~M] = np.nan
    data = type("D", (), {"X": X, "M": M, "channel_names": ("wealth", "working")})()
    spec = {"rows": ["wealth", "working"], "quantiles": 3, "events": {"wealth_fall": {"row": "wealth", "fall": 1.0}}}
    groups = strata(data, spec)
    assert groups["under_2_waves"].sum() == 10
    thirds = [groups[f"change_q{k}"] for k in (1, 2, 3)]
    assert sum(g.sum() for g in thirds) == n - 10 and not (thirds[0] & thirds[2]).any()
    assert thirds[0][:100].all() and thirds[2][200:-10].mean() > 0.9
    assert not groups["wealth_fall"][:100].any()
    assert np.array_equal(groups["wealth_fall"] | groups["no_wealth_fall"], ~groups["under_2_waves"])


def test_ses_order_profile_runs_on_the_fixture(fixture_path, tmp_path) -> None:
    """D42: the `ses_order` profile, shrunk to seconds: its arms, gaps, and strata with suppression."""
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("ses_order")
    smoke = module.load_config("smoke")
    config["networks"] = smoke["networks"]
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "training", "device", "benchmarks")})
    config["conditions"] = ["diabe"]
    assert config["comparisons"]["parts"] == ["ses_order"] and "strata" in config["comparisons"]
    assert "left_work" not in config["comparisons"]["population"]
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.comparisons(args, config)
    report = next(tmp_path.glob("04_hrs_chronic_cnn_comparisons_*.json"))
    body = json.loads(report.read_text())
    summary = body["conditions"]["diabe"]["summary"]
    kept = body["conditions"]["diabe"]["population"]
    assert kept["strata"] == config["comparisons"]["population"]
    assert 0 < kept["n"] < body["conditions"]["diabe"]["dataset"]["n_kept"]  # D43: changers only
    assert summary["strata"]["counts"]["under_2_waves"]["n"] == 0
    for how in ("none", "level", "shuffled"):
        for m in ("cnn", "rnn", "lightgbm_summary", "lightgbm_cells"):
            assert f"ses_{how}/{m}" in summary["models"], (how, m)
    assert "ses_shuffled/rnn - ses_none/rnn" in summary["gaps"]["ses_order"]
    found = summary["strata"]
    assert {"under_2_waves", "change_q1", "change_q3", "left_work", "no_left_work"} <= set(found["counts"])
    for name, count in found["counts"].items():
        assert isinstance(count["n"], int) or count["n"] == "<11", name
        if count["suppressed"]:
            assert all(name not in by for by in found["gaps"].values()), name
    assert set(found["gaps"]) == {k for k in summary["gaps"]["ses_order"] if " - original/" in k}
    for by in found["gaps"].values():
        for gap in by.values():
            assert set(gap) == {"auc", "log_loss"}
    text = report.read_text()
    assert "hhidpn" not in text and '"p": [' not in text
    style_dir = tmp_path / "figs"
    module.savedir = lambda style: style_dir
    module.figures(type("Args", (), {"report": str(report), "reference": None})())
    assert len(list(style_dir.glob("comparisons_diabe_*"))) == len(module.load_style(module.NOTEBOOK)["formats"])


def test_population_keeps_only_the_named_strata(extended_diabetes) -> None:
    """D43: the sample is cut to the union of the named strata, every per-person array with it."""
    from utils.data_analysis_04_hrs_chronic_cnn_comparisons import population, restrict, strata

    data = extended_diabetes
    spec = {"population": ["wealth_fall", "poverty_entry"], "strata": {
        "rows": ["income", "wealth", "poverty"], "quantiles": 3,
        "events": {"wealth_fall": {"row": "wealth", "fall": 1.0}, "poverty_entry": {"row": "poverty", "rise": 1}}}}
    keep = population(data, spec)
    groups = strata(data, spec["strata"])
    assert np.array_equal(keep, groups["wealth_fall"] | groups["poverty_entry"]) and 0 < keep.sum() < data.n
    cut = restrict(data, keep)
    assert cut.n == keep.sum() and cut.X.shape[0] == cut.static.shape[0] == len(cut.household) == keep.sum()
    assert np.array_equal(cut.y, data.y[keep])
    assert population(data, {**spec, "population": None}).all()
    with pytest.raises(ValueError):
        population(data, {**spec, "population": ["wealth_rise"]})


def test_bmi_changers_profile_runs_on_the_fixture(fixture_path, tmp_path) -> None:
    """D44: the D41 arms on BMI changers only, with strata by BMI change."""
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("bmi_changers")
    smoke = module.load_config("smoke")
    config["networks"] = smoke["networks"]
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "training", "device", "benchmarks")})
    config["conditions"] = ["diabe"]
    comparisons = config["comparisons"]
    assert comparisons["parts"] == ["bmi_trajectory"] and comparisons["strata"]["rows"] == ["bmi"]
    assert "ses_order" in comparisons and "inputs" in comparisons  # the rest of the section survives the merge
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.comparisons(args, config)
    body = json.loads(next(tmp_path.glob("04_hrs_chronic_cnn_comparisons_*.json")).read_text())
    section = body["conditions"]["diabe"]
    assert section["population"]["strata"] == ["bmi_gain", "bmi_loss"]
    assert 0 < section["population"]["n"] < section["dataset"]["n_kept"]
    assert {"bmi_gain", "no_bmi_gain", "bmi_loss", "change_q1"} <= set(section["summary"]["strata"]["counts"])
    assert set(section["summary"]["strata"]["gaps"]) == {k for k in section["summary"]["gaps"]["bmi_trajectory"]
                                                        if " - original/" in k}


def test_pooling_profile_runs_every_arm_on_the_fixture(fixture_path, tmp_path) -> None:
    """D57: the `pooling` profile, shrunk to seconds: every pooling arm and the records GRU, with figures."""
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("pooling")
    smoke = module.load_config("smoke")
    for name, arm in config["networks"].items():
        if name == "records":
            arm["grid"] = smoke["networks"]["rnn"]["grid"]
            continue
        own = {k: arm["architecture"][k] for k in ("pooling", "age") if k in arm["architecture"]}
        arm["architecture"] = {**smoke["networks"]["cnn"]["architecture"], "type": "cnn", **own}
        arm["grid"] = smoke["networks"]["cnn"]["grid"]
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "training", "attribution", "device")})
    config["conditions"] = ["death"]
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.run(args, config)
    report = next(tmp_path.glob("04_hrs_chronic_cnn_run_*.json"))
    section = json.loads(report.read_text())["conditions"]["death"]
    assert set(section["metrics_mean"]) == set(config["networks"]) == set(section["members_mean"])
    assert "cnn_masked_age" in section["metrics_mean"]
    assert all("gradcam" not in kinds for kinds in section["maps"].values())
    style_dir = tmp_path / "figs"
    module.savedir = lambda style: style_dir
    module.figures(type("Args", (), {"report": str(report), "reference": None})())
    assert len(list(style_dir.glob("pooling_death_*"))) == 2 * len(module.load_style(module.NOTEBOOK)["formats"])  # AUC, |EG|


def test_eg_check_profile_reports_both_controls_in_every_fold(fixture_path, tmp_path) -> None:
    """D58: the `eg_check` profile, shrunk: records, the attention CNN and the RNN, label control every fold."""
    spec = importlib.util.spec_from_file_location("a04", P.SRC_DIR / "data_analysis" / "04_hrs_chronic_cnn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config("eg_check")
    smoke = module.load_config("smoke")
    assert set(config["networks"]) == {"rnn", "cnn_attention_age", "records"}
    assert config["attribution"]["reference"] == "observed" and config["attribution"]["n_baselines"] == 200
    for name, arm in config["networks"].items():
        kind = "cnn" if name.startswith("cnn") else "rnn"
        own = {k: arm["architecture"][k] for k in ("pooling", "age", "type") if k in arm["architecture"]}
        arm["architecture"] = {**smoke["networks"][kind]["architecture"], **own}
        arm["grid"] = smoke["networks"][kind]["grid"]
    config.update({k: smoke[k] for k in ("outer_folds", "inner_folds", "training", "attribution", "device")})
    config["sanity"]["label_random_folds"] = list(range(config["outer_folds"]))
    args = type("Args", (), {"rand_file": fixture_path, "report_dir": tmp_path, "debug": True,
                             "conditions": None, "status_bin": None})()
    module.run(args, config)
    section = json.loads(next(tmp_path.glob("04_hrs_chronic_cnn_run_*.json")).read_text())["conditions"]["death"]
    for fold in section["folds"]:
        for network in config["networks"]:
            for control in ("param_random", "label_random"):
                for measure in ("similarity", "mass_ratio"):
                    assert f"{network}_{control}_eg_{measure}" in fold["sanity"]
        assert not any("gradcam" in key for key in fold["sanity"])
