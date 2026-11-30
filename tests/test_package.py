import subprocess
import sys
from pathlib import Path

import pytest

import dspy_implant


def test_version_comes_from_installed_metadata():
    assert dspy_implant.__version__ == "0.1.0"


def test_unknown_attribute_raises_attribute_error():
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        _ = dspy_implant.nope


def test_import_is_lazy():
    # Importing the package must not pull in DSPy, torch or transformers.
    code = "import sys, dspy_implant; print(sorted(m for m in ('dspy', 'torch', 'transformers') if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_pinned_dependencies_import():
    import dspy
    import dspy_wsp
    import micromachines
    import torch
    import transformers

    assert dspy_wsp.__version__ == "0.2.0"
    assert torch.__version__.startswith("2.8.")
    assert transformers.__version__.startswith("4.56.")
    assert dspy.__version__.startswith("3.5.")
    assert micromachines.__name__ == "micromachines"


def test_slow_marker_is_skipped_by_default(pytester):
    pytester.makeconftest((Path(__file__).parent / "conftest.py").read_text())
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.slow
        def test_heavy():
            pass

        def test_light():
            pass
        """
    )
    pytester.runpytest("-p", "no:cacheprovider").assert_outcomes(passed=1, skipped=1)
    pytester.runpytest("-p", "no:cacheprovider", "--run-slow").assert_outcomes(passed=2)
