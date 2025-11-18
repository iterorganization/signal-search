"""Pytest configuration and shared fixtures."""

import pytest


@pytest.fixture
def sample_timeseries():
    """Provide sample time-series data for testing."""
    import numpy as np

    time = np.linspace(0, 10, 1000)
    data = np.concatenate(
        [
            np.linspace(0, 5, 250),  # Ramp up
            5 + 0.1 * np.random.randn(580),  # Flat top with noise
            np.linspace(5, 0, 170),  # Ramp down
        ]
    )
    return time, data
