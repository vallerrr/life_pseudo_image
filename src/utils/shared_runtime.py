"""Runtime settings every analysis-04/05 fit shares (D60): CPU, a fixed thread count, deterministic kernels.

A run on a cluster puts one worker on each core, so every library a fit calls must use the thread count the
run fixed, never "all cores": LightGBM and the elastic net through ``n_jobs``, torch through
``torch.set_num_threads``. The count also enters the results: LightGBM's histogram sums depend on how the rows
are split between threads, so a rerun reproduces a fit only with the same count (and ``deterministic``).

The count is ``threads`` in the config, or ``PSEUDO_IMAGE_THREADS`` in the environment, which wins (the cluster
launcher sets it per worker). ``resolved`` writes the count in force back into the config, so every report that
records its config also records it.
"""

from __future__ import annotations

import os
from typing import Any

THREADS_ENV = "PSEUDO_IMAGE_THREADS"


def n_threads(config: dict[str, Any]) -> int:
    """The thread count every fit uses: the environment's ``PSEUDO_IMAGE_THREADS``, else ``config["threads"]``."""
    value = os.environ.get(THREADS_ENV) or config.get("threads", 1)
    n = int(value)
    if n < 1:
        raise ValueError(f"threads must be at least 1, got {value!r}")
    return n


def resolved(config: dict[str, Any]) -> dict[str, Any]:
    """``config`` with ``threads`` set to the count in force (the environment's, when set)."""
    return {**config, "threads": n_threads(config)}


def configure_torch(config: dict[str, Any]) -> None:
    """Torch on ``n_threads`` threads with deterministic kernels; cheap to repeat before every fit."""
    import torch

    n = n_threads(config)
    if torch.get_num_threads() != n:
        torch.set_num_threads(n)
    if not torch.are_deterministic_algorithms_enabled():
        torch.use_deterministic_algorithms(True)
