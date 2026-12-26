"""The rerun's design (D60): per task, a 15% household lockbox, and 5 folds x 10 repeats on the rest.

Every outer fold before D60 was scored and read many times, so the rerun splits each task afresh:

* **Lockbox.** ``lockbox_share`` of the task's households, stratified on its label and never split, drawn once
  from the task's name alone (``tag``). It is opened once, with the frozen recipe (``require_frozen``):
  ``lockbox_cells`` fit on every development person with ``lockbox_seeds`` seeds and score the lockbox.
* **Development.** The other households: ``repeats`` repeats of ``outer_folds`` household folds. One seed per
  repeat draws its partition, and every fit in a fold takes its seed from the repeat and the fold
  (``Cell.seed``), so a repeat is a fresh split *and* fresh networks (D60). Tuning and variant choices use
  development cells only.
* **Secondary (D61).** Once both lockboxes were scored, the secondary analyses run on every person of a task:
  ``repeats`` repeats of ``outer_folds`` household folds over the whole task, no lockbox, with seeds of their own
  (``secondary_cells``). Exploratory; the lockbox verdict stays the only confirmatory result.

A cell is one (stage, repeat, fold): the unit a cluster worker computes. Its ``train`` and ``test`` index the
task's dataset. Nothing here reads a label beyond the stratification, and nothing depends on the models.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from utils.shared_dgp import MASTER_SEED
from utils.shared_reproducibility import stable_seed

DEVELOPMENT, LOCKBOX, SECONDARY = "development", "lockbox", "secondary"
LOCKBOX_PARTS = 20  # the lockbox is ``round(share * 20)`` of 20 stratified household parts: 3 of 20 = 15%


@dataclass(frozen=True)
class Design:
    lockbox_share: float = 0.15
    repeats: int = 10
    outer_folds: int = 5
    lockbox_seeds: int = 10
    tag: str = "d60"

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Design":
        spec = config.get("rerun_design", {})
        return cls(lockbox_share=float(spec.get("lockbox_share", cls.lockbox_share)),
                   repeats=int(spec.get("repeats", cls.repeats)),
                   outer_folds=int(config.get("outer_folds", cls.outer_folds)),
                   lockbox_seeds=int(spec.get("lockbox_seeds", spec.get("repeats", cls.lockbox_seeds))),
                   tag=str(spec.get("tag", cls.tag)))


@dataclass(frozen=True)
class Cell:
    stage: str  # DEVELOPMENT, LOCKBOX or SECONDARY
    repeat: int  # development: the repeat; lockbox: the seed's index
    fold: int  # development: the outer fold; lockbox: 0
    train: np.ndarray
    test: np.ndarray
    seed: int  # every fit in the cell derives its seeds from this (run_fold's ``seed``)

    @property
    def key(self) -> str:
        return f"{self.stage}/r{self.repeat}/f{self.fold}"


def task_key(condition: str, status_bin: int) -> str:
    return f"{condition}|bin{status_bin}"


def _seed(design: Design, what: str, task: str, a: int = 0, b: int = 0) -> int:
    return stable_seed(MASTER_SEED, f"{design.tag}|{what}|{task}", a, b)


def lockbox_split(y: np.ndarray, household: np.ndarray, task: str, design: Design) -> tuple[np.ndarray, np.ndarray]:
    """(development, lockbox) row indices: whole households, stratified on ``y``, ``lockbox_share`` of the rows."""
    parts = round(design.lockbox_share * LOCKBOX_PARTS)
    if not 0 < parts < LOCKBOX_PARTS:
        raise ValueError(f"lockbox_share must give 1-{LOCKBOX_PARTS - 1} of {LOCKBOX_PARTS} parts, "
                         f"got {design.lockbox_share}")
    splitter = StratifiedGroupKFold(n_splits=LOCKBOX_PARTS, shuffle=True,
                                    random_state=_seed(design, "lockbox", task) % 2**31)
    lockbox = np.sort(np.concatenate([test for _, test in list(splitter.split(np.zeros_like(y), y, household))[:parts]]))
    development = np.setdiff1d(np.arange(len(y)), lockbox)
    return development, lockbox


def lockbox_hash(household: np.ndarray, lockbox: np.ndarray) -> str:
    """SHA-256 of the lockbox's sorted household IDs: names the lockbox in a report without listing anyone."""
    ids = np.unique(np.asarray(household)[lockbox]).astype(str)
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def development_cells(y: np.ndarray, household: np.ndarray, task: str, design: Design,
                      repeats: list[int] | None = None) -> Iterator[Cell]:
    """Every (repeat, fold) of the development households; ``train``/``test`` index the whole task. The folds are
    analysis 04's ``household_folds`` (stratified on ``y``, households whole), drawn from the repeat's seed."""
    development, _ = lockbox_split(y, household, task, design)
    for r in range(design.repeats) if repeats is None else repeats:
        splitter = StratifiedGroupKFold(n_splits=design.outer_folds, shuffle=True,
                                        random_state=_seed(design, "repeat", task, r) % 2**31)
        y_dev = y[development]
        for f, (train, test) in enumerate(splitter.split(np.zeros_like(y_dev), y_dev, household[development])):
            yield Cell(DEVELOPMENT, r, f, development[train], development[test], _seed(design, "fit", task, r, f))


def secondary_cells(y: np.ndarray, household: np.ndarray, task: str, design: Design,
                    repeats: list[int] | None = None) -> Iterator[Cell]:
    """D61: every (repeat, fold) over the whole task, development and lockbox together (stratified on ``y``,
    households whole), each repeat's partition and fits from seeds of their own."""
    everyone = np.arange(len(y))
    for r in range(design.repeats) if repeats is None else repeats:
        splitter = StratifiedGroupKFold(n_splits=design.outer_folds, shuffle=True,
                                        random_state=_seed(design, "secondary_repeat", task, r) % 2**31)
        for f, (train, test) in enumerate(splitter.split(np.zeros_like(y), y, household)):
            yield Cell(SECONDARY, r, f, everyone[train], everyone[test], _seed(design, "secondary_fit", task, r, f))


def lockbox_cells(y: np.ndarray, household: np.ndarray, task: str, design: Design) -> Iterator[Cell]:
    """The lockbox opening: every development person trains, the lockbox is scored, once per seed."""
    development, lockbox = lockbox_split(y, household, task, design)
    for k in range(design.lockbox_seeds):
        yield Cell(LOCKBOX, k, 0, development, lockbox, _seed(design, "lockbox_fit", task, k))


def design_section(y: np.ndarray, household: np.ndarray, task: str, design: Design, report) -> dict[str, Any]:
    """What a report records of the split: the design, the lockbox's hash and its head counts (suppressed)."""
    development, lockbox = lockbox_split(y, household, task, design)
    return {"design": design.__dict__, "lockbox_hash": lockbox_hash(household, lockbox),
            "development": {"n": report.count(len(development)), "cases": report.count(int(y[development].sum()))},
            "lockbox": {"n": report.count(len(lockbox)), "cases": report.count(int(y[lockbox].sum()))}}


# --- the frozen recipe ---------------------------------------------------------------------------
VOLATILE = ("profile",)  # names only: the same settings under another profile name are the same recipe


def config_hash(config: dict[str, Any]) -> str:
    """SHA-256 of the settings a fit reads (sorted JSON), without ``VOLATILE`` keys; the thread count is kept, since
    LightGBM's results depend on it (shared_runtime)."""
    body = {k: v for k, v in config.items() if k not in VOLATILE}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def require_frozen(config: dict[str, Any], frozen: str | None) -> str:
    """The lockbox opens only on the recipe whose hash was written down: refuse anything else."""
    actual = config_hash(config)
    if not frozen:
        raise PermissionError("the lockbox stage needs --frozen-hash (the frozen recipe's config hash, D60)")
    if frozen != actual:
        raise PermissionError(f"config hash {actual[:12]} is not the frozen recipe {frozen[:12]}; the lockbox stays shut")
    return actual
