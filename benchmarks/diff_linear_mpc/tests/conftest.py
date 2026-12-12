import importlib.util
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                                  # diff_linear_mpc
HAS_MOREAU = importlib.util.find_spec("moreau") is not None


def pytest_configure(config):
    config.addinivalue_line("markers", "moreau: needs Moreau; skipped when it is not installed")
    config.addinivalue_line("markers", "sparse: uses cuPIQP's sparse backend")


def pytest_collection_modifyitems(config, items):
    if HAS_MOREAU:
        return
    for item in items:
        if "moreau" in item.keywords:
            item.add_marker(pytest.mark.skip(reason="moreau is not installed"))
