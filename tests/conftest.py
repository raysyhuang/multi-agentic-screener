"""Shared test fixtures."""

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _deterministic_rng():
    """Seed numpy's global RNG so no test depends on collection order."""
    np.random.seed(1729)
