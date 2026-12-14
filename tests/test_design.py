"""D60 rerun design: the household lockbox, the repeated development folds, and the frozen-recipe guard."""

import numpy as np
import pytest

from utils.shared_design import (
    DEVELOPMENT,
    LOCKBOX,
    Design,
    config_hash,
    development_cells,
    lockbox_cells,
    lockbox_hash,
    lockbox_split,
    require_frozen,
)


def _task(n: int = 3000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    household = np.repeat(np.arange(n // 2), 2)[:n]  # couples
    y = (rng.random(n) < 0.2).astype(int)
    return y, household


def test_the_lockbox_is_15_percent_of_whole_households_at_the_task_rate() -> None:
    y, household = _task()
    dev, box = lockbox_split(y, household, "death|bin13", Design())
    assert len(np.intersect1d(dev, box)) == 0 and len(dev) + len(box) == len(y)
    assert abs(len(box) / len(y) - 0.15) < 0.01
    assert abs(y[box].mean() - y.mean()) < 0.02
    assert not np.intersect1d(household[dev], household[box]).size  # no household on both sides


def test_the_lockbox_depends_on_the_task_only() -> None:
    y, household = _task()
    a = lockbox_split(y, household, "death|bin13", Design())[1]
    b = lockbox_split(y, household, "death|bin13", Design(repeats=3))[1]
    c = lockbox_split(y, household, "diabe|bin13", Design())[1]
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert lockbox_hash(household, a) == lockbox_hash(household, b) != lockbox_hash(household, c)


def test_development_cells_never_touch_the_lockbox_and_each_repeat_is_a_new_split() -> None:
    y, household = _task()
    design = Design(repeats=3)
    _, box = lockbox_split(y, household, "death|bin13", design)
    cells = list(development_cells(y, household, "death|bin13", design))
    assert len(cells) == 3 * 5 and {c.stage for c in cells} == {DEVELOPMENT}
    for c in cells:
        assert not np.intersect1d(c.test, box).size and not np.intersect1d(c.train, box).size
        assert not np.intersect1d(household[c.train], household[c.test]).size
    for r in range(3):  # each repeat's tests cover the development rows exactly once
        tests = np.concatenate([c.test for c in cells if c.repeat == r])
        assert len(tests) == len(np.unique(tests)) == len(y) - len(box)
    first = {c.fold: c.test for c in cells if c.repeat == 0}
    second = {c.fold: c.test for c in cells if c.repeat == 1}
    assert any(not np.array_equal(first[f], second[f]) for f in first)
    assert len({c.seed for c in cells}) == len(cells)  # a fresh seed for every fold of every repeat
    again = list(development_cells(y, household, "death|bin13", design, repeats=[1]))
    assert [c.seed for c in again] == [c.seed for c in cells if c.repeat == 1]


def test_the_lockbox_cells_train_on_all_development_rows() -> None:
    y, household = _task()
    design = Design(lockbox_seeds=4)
    dev, box = lockbox_split(y, household, "death|bin13", design)
    cells = list(lockbox_cells(y, household, "death|bin13", design))
    assert len(cells) == 4 and {c.stage for c in cells} == {LOCKBOX} and len({c.seed for c in cells}) == 4
    assert all(np.array_equal(c.train, dev) and np.array_equal(c.test, box) for c in cells)


def test_the_lockbox_opens_only_on_the_frozen_recipe() -> None:
    config = {"profile": "rerun", "threads": 1, "networks": {"rnn": {"grid": {"lr": [0.001]}}}}
    frozen = config_hash(config)
    assert require_frozen({**config, "profile": "renamed"}, frozen) == frozen  # a name is not a setting
    with pytest.raises(PermissionError):
        require_frozen(config, None)
    with pytest.raises(PermissionError):
        require_frozen({**config, "threads": 2}, frozen)


def test_the_design_reads_its_config_block() -> None:
    design = Design.from_config({"outer_folds": 5, "rerun_design": {"lockbox_share": 0.15, "repeats": 10, "tag": "d60"}})
    assert (design.repeats, design.outer_folds, design.lockbox_seeds, design.tag) == (10, 5, 10, "d60")
