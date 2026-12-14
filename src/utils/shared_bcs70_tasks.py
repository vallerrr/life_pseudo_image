"""BCS70 prediction tasks: one label and one life image per person, as analysis 04's ``ChronicDataset`` (D49).

Each task names a label sweep and the sweeps the image covers; everyone kept took part in
the label sweep and has an answer there. The image is the dictionary's rows
(``shared_bcs70_variables.IMAGE_ROWS``) at the image sweeps, on the sweep-age clock: one
column per sweep, irregular in years (``bin_ages`` carries the ages). A row with no source
in the image's sweeps is left out of that task's image (by design, not by what the data hold).

The label always comes *after* the image: an outcome at 46 is predicted from 0-42; a new
Malaise case at 51 from 0-46, among people not a case at 46 (the HRS new-depression design,
D48); a degree by 34 from childhood only (0-16).

The result plugs into analysis 04 unchanged: ``run_fold``, the benchmarks and the maps read
``X``, ``M``, ``Delta``, ``static``, ``y``, ``household``, ``condition`` and ``status_bin``.
There are no households here; ``household`` is the person (twins are not grouped).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from utils.shared_bcs70_variables import (
    ACTIVITY_ROWS,
    IMAGE_ROWS,
    ROWS,
    STATICS,
    SWEEP_AGES,
    SWEEP_OF_AGE,
    BCS70Table,
)
from utils.shared_hrs_chronic import ChronicDataset
from utils.shared_hrs_ingest import _delta  # sweeps since last observed, as the HRS image and its comparison arms

ROW_DOMAINS = {**{r.name: r.domain for r in ROWS}, **{name: d for name, (d, _) in ACTIVITY_ROWS.items()}}
ROW_AGES = {r.name: set(r.ages) for r in ROWS}
for _name, (_d, _ages) in ACTIVITY_ROWS.items():
    ROW_AGES[_name] = ROW_AGES.get(_name, set()) | set(_ages)


@dataclass(frozen=True)
class Task:
    name: str
    title: str
    kind: str  # "health" or "social"
    label_age: int  # the sweep whose answer is the label
    image_until: int  # the last sweep age in the image (inclusive)
    outcome: str | None = None  # a column of BCS70Table.outcomes, or
    row: str | None = None  # an image row read at label_age
    invert: bool = False  # label = 1 - row value (e.g. not in paid work)
    free_of: str | None = None  # outcome that must be 0 at ``free_from`` (incident cases only)
    free_from: int | None = None


TASKS: dict[str, Task] = {t.name: t for t in (
    Task("obese_46", "obesity at 46 (measured BMI 30+)", "health", 46, 42, outcome="obese_46"),
    Task("diabetes_46", "diabetes at 46 (HbA1c 48+ or diagnosed)", "health", 46, 42, outcome="diabetes_46"),
    Task("hypertension_46", "hypertension at 46 (measured or treated)", "health", 46, 42, outcome="hypertension_46"),
    Task("malaise_new_51", "new Malaise case at 51 (4+ of 9), not a case at 46", "health", 51, 46,
         outcome="malaise_case_51", free_of="malaise_case_46", free_from=46),
    Task("disabled_51", "disabled at 51 (Equality Act)", "health", 51, 46, outcome="disabled_51"),
    Task("degree_34", "degree-level qualification by 34, from childhood (0-16)", "social", 34, 16, outcome="degree_34"),
    Task("not_working_51", "not in paid work at 51", "social", 51, 46, row="paid_work", invert=True),
    Task("benefits_51", "out-of-work or means-tested benefit at 51", "social", 51, 46, row="benefits"),
)}


def image_sweeps(task: Task) -> list[int]:
    return [a for a in SWEEP_AGES if a <= task.image_until]


def image_rows(task: Task) -> list[str]:
    ages = set(image_sweeps(task))
    return [r for r in IMAGE_ROWS if ROW_AGES[r] & ages]


def labels(table: BCS70Table, task: Task) -> np.ndarray:
    """The label per person, NaN where it is not known."""
    if task.outcome is not None:
        y = table.outcomes[task.outcome].to_numpy(float)
    else:
        y = table.rows[:, IMAGE_ROWS.index(task.row), SWEEP_OF_AGE[task.label_age]].copy()
        if task.invert:
            y = np.where(np.isfinite(y), 1.0 - y, np.nan)
    return y


def build_task_dataset(table: BCS70Table, task: Task, static_names: tuple[str, ...] = tuple(STATICS)) -> ChronicDataset:
    """Keep: in the label sweep, a known label, free of the condition before (incident tasks), and at
    least one observed cell in the image. Everyone else is counted under ``excluded``."""
    n_file = len(table.ids)
    y_all = labels(table, task)
    in_label_sweep = table.present[:, SWEEP_OF_AGE[task.label_age]]
    sweeps = image_sweeps(task)
    rows = image_rows(task)
    cols = [SWEEP_OF_AGE[a] for a in sweeps]
    X_all = table.rows[:, [IMAGE_ROWS.index(r) for r in rows], :][:, :, cols]
    M_all = np.isfinite(X_all)

    excluded: dict[str, int] = {}
    keep = np.ones(n_file, dtype=bool)

    def drop(reason: str, mask: np.ndarray) -> None:
        nonlocal keep
        excluded[reason] = int((keep & mask).sum())
        keep &= ~mask

    drop("dead by the label sweep", table.dead_by[:, SWEEP_OF_AGE[task.label_age]])
    drop("not productive in the label sweep", ~in_label_sweep)
    drop("label not known", ~np.isfinite(y_all))
    if task.free_of is not None:
        prior = table.outcomes[task.free_of].to_numpy(float)
        drop(f"{task.free_of} not known", ~np.isfinite(prior))
        drop(f"already {task.free_of}", prior == 1)
    drop("no observed cell in the image", ~M_all.any(axis=(1, 2)))

    X, M = X_all[keep], M_all[keep]
    y = y_all[keep].astype(np.int64)
    ages = np.array(sweeps, dtype=float)
    static = table.statics[list(static_names)].to_numpy(float)[keep]
    seen = M.any(axis=1)  # (n, K): any row observed at that sweep
    first = np.where(seen.any(axis=1), seen.argmax(axis=1), -1)
    report: dict[str, Any] = {
        "condition": task.name,
        "label": task.outcome or f"{'not ' if task.invert else ''}{task.row} at {task.label_age}",
        "title": task.title,
        "kind": task.kind,
        "label_age": task.label_age,
        "image_sweeps": sweeps,
        "image_rows": rows,
        "n_file": n_file,
        "n_kept": int(keep.sum()),
        "excluded": excluded,
        "cases": int(y.sum()),
        "controls": int((y == 0).sum()),
        "first_observed_sweep": {str(a): int((first == j).sum()) for j, a in enumerate(sweeps)},
        "observed_sweeps": {str(k): int((M.any(axis=1).sum(axis=1) == k).sum()) for k in range(len(sweeps) + 1)},
        "observed_fraction": {r: [float(v) for v in M[:, i, :].mean(axis=0)] for i, r in enumerate(rows)} if len(y) else {},
        "static_missing_fraction": {s: float(np.isnan(static[:, i]).mean()) for i, s in enumerate(static_names)} if len(y) else {},
    }
    return ChronicDataset(
        X=np.where(M, X, np.nan).astype(np.float32),
        M=M,
        Delta=_delta(M).astype(np.float32),
        static=static,
        static_names=tuple(static_names),
        channel_names=tuple(rows),
        channel_domains=tuple(ROW_DOMAINS[r] for r in rows),
        y=y,
        household=np.flatnonzero(keep),
        condition=task.name,
        status_bin=SWEEP_OF_AGE[task.label_age],
        report=report,
        bin_ages=ages,
    )
