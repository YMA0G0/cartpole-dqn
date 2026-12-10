"""Shared test fixtures."""

from __future__ import annotations

import pytest

from cartpole_dqn.utils import set_global_seed


@pytest.fixture(autouse=True)
def _seed() -> None:
    # Keep tests deterministic by default.
    set_global_seed(123)
