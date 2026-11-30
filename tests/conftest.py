import os

# MKL (the CPU BLAS of the PyPI torch wheels) is not bitwise reproducible between calls by default; the bit-identity
# tests need it to be. Must be set before torch is imported.
os.environ.setdefault("MKL_CBWR", "COMPATIBLE")

import pytest  # noqa: E402

pytest_plugins = ["pytester"]


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", default=False, help="run tests marked slow (they download or run Qwen3-0.6B)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow"):
        return
    skip_slow = pytest.mark.skip(reason="slow: pass --run-slow to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)
