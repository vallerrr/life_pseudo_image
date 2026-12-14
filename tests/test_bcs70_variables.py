"""The BCS70 dictionary on the synthetic fixture (D49).

BCS70 is blind, so nothing here touches ``data/bcs70/``. The fixture records the value every
raw code should recode to, worked out separately from the dictionary's recodes; these tests
compare the two cell by cell.
"""

import numpy as np
import pandas as pd
import pytest

from fixtures import bcs70_fixture as fx
from utils.shared_bcs70_variables import (
    FILES,
    IMAGE_ROWS,
    OUTCOMES,
    ROWS,
    STATICS,
    SWEEP_AGES,
    BCS70Error,
    build_table,
    norm,
    required_columns,
)


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    root = tmp_path_factory.mktemp("bcs70")
    fixture = fx.write_fixture(root)
    return root, fixture, build_table(root)


def _same(a: np.ndarray, b: np.ndarray, tol: float = 1e-6) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    close = np.isclose(a, b, atol=tol, equal_nan=False)
    return bool(np.all(both_nan | close))


def test_every_dictionary_column_is_in_the_fixture(written):
    _, fixture, _ = written
    for key, cols in required_columns().items():
        have = {norm(c) for c in fixture.files[key].columns}
        assert set(cols) <= have, (key, sorted(set(cols) - have))


def test_ids_align_on_the_response_file(written):
    _, fixture, table = written
    assert list(table.ids) == list(fixture.ids)
    assert table.present.shape == (len(fixture.ids), len(SWEEP_AGES))
    assert np.array_equal(table.present, fixture.present)


@pytest.mark.parametrize("row", IMAGE_ROWS)
def test_rows_match_the_fixture_record(written, row):
    _, fixture, table = written
    r = IMAGE_ROWS.index(row)
    for j, age in enumerate(SWEEP_AGES):
        got, want = table.rows[:, r, j], fixture.expected_rows[:, r, j]
        bad = ~(np.isnan(got) & np.isnan(want)) & ~np.isclose(got, want, atol=1e-6)
        assert not bad.any(), f"{row} at {age}: {int(bad.sum())} cells differ"


def test_each_row_is_observed_where_the_dictionary_says(written):
    _, _, table = written
    for r, row in enumerate(ROWS):
        observed = np.isfinite(table.rows[:, r, :]).any(axis=0)
        for j, age in enumerate(SWEEP_AGES):
            if age in row.cells:
                assert observed[j], (row.name, age)
            elif row.name != "social_class":  # social class also comes from the activity histories
                assert not observed[j], (row.name, age)


def test_statics_and_outcomes_match(written):
    _, fixture, table = written
    for name in STATICS:
        assert _same(table.statics[name].to_numpy(), fixture.expected_statics[name].to_numpy()), name
    for name in OUTCOMES:
        assert _same(table.outcomes[name].to_numpy(), fixture.expected_outcomes[name].to_numpy()), name


def test_quirks(written):
    _, _, table = written
    p = IMAGE_ROWS.index("partner")
    # -1 in BD9PARTP / BD10PARTP is "no partner": a real 0, not missing.
    assert (table.rows[:, p, SWEEP_AGES.index(42)] == 0).sum() > 0
    # Age-30 positive missing codes never leak through as values.
    smoker30 = table.rows[:, IMAGE_ROWS.index("smoker"), SWEEP_AGES.index(30)]
    assert set(np.unique(smoker30[np.isfinite(smoker30)])) <= {0.0, 1.0}
    # BMI from imperial and metric units lands in a plausible range.
    bmi = table.rows[:, IMAGE_ROWS.index("bmi"), :]
    assert np.nanmin(bmi) >= 10 and np.nanmax(bmi) <= 70


def test_a_missing_column_names_the_column_not_values(tmp_path):
    fixture = fx.build_fixture(n=60)
    fixture.files["s46"] = fixture.files["s46"].drop(columns=["BD10MAL"])
    fx.write_fixture(tmp_path, fixture)
    with pytest.raises(BCS70Error, match="bd10mal"):
        build_table(tmp_path)


def test_a_missing_file_is_named(tmp_path):
    fixture = fx.write_fixture(tmp_path, fx.build_fixture(n=60))
    FILES["s51"].path(tmp_path).unlink()
    with pytest.raises(BCS70Error, match="SN 9347"):
        build_table(tmp_path)


def test_hypertension_counts_antihypertensive_medication() -> None:
    """D60: treated people are cases whatever their reading; an unused medicine or another BNF chapter is not."""
    from utils.shared_bcs70_variables import BP_MEDICATION, _bp_medication

    meds = pd.DataFrame({"bcsid": ["A", "B", "C", "D"], "b10drc4": [205.0, 204.0, 403.0, 202.0],
                         "b10medbia": [1.0, 1.0, 1.0, 2.0]})
    index = pd.Index(["A", "B", "C", "D", "E", "F"])
    flag = _bp_medication(meds, index, np.array([True, True, True, True, True, False]))
    assert flag[:5].tolist() == [1, 1, 0, 0, 0] and np.isnan(flag[5])
    reading = {"B10BPSYSR2": [-1, 120, 150, 120, 120, 150], "B10BPSYSR3": [-1, 120, 150, 120, 120, 150],
               "B10BPDIAR2": [-1, 70, 95, 70, 70, 95], "B10BPDIAR3": [-1, 70, 95, 70, 70, 95]}
    cells = {k: np.array(v, dtype=float) for k, v in reading.items()} | {BP_MEDICATION: flag}
    y = OUTCOMES["hypertension_46"].recode(cells)
    # A: treated, no reading; B: treated, normal; C: high; D: unused diuretic, normal; E: normal; F: not in the file
    assert y[:5].tolist() == [1, 1, 1, 0, 0] and y[5] == 1  # F's own high reading still counts
