"""D6: a FRESH-process import of the browser-input module (and the new D6 probe module) loads no
training-only module, no torch, no ASR and no sounddevice.

The existing demo isolation test imports vaani.demo, adapter and server in a fresh process but not
browser_input.py, which only an AST scan covered; this closes that gap.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

# The same list as tests/test_adversaries.py and tests/test_demo_adapter.py (training-only code).
TRAINING_ONLY_MODULES = ("vaani.models.adversaries", "vaani.eval.probes", "vaani.models.losses",
                         "vaani.training.datasets", "vaani.training.objective", "vaani.training.labels",
                         "vaani.training.pipeline", "vaani.training.feature_provider", "vaani.training.train",
                         "vaani.data", "vaani.data.loaders", "vaani.data.tables", "vaani.data.splits")


def test_training_only_module_names_are_real() -> None:
    """Every forbidden name exists, so the fresh-process check cannot pass on a typo."""
    import importlib.util

    assert [m for m in TRAINING_ONLY_MODULES if importlib.util.find_spec(m) is None] == []


@pytest.mark.parametrize("module", ["vaani.demo.browser_input", "vaani.demo.rule_breaker"])
def test_fresh_process_import_loads_nothing_training_only(module: str) -> None:
    code = r"""
import importlib, sys
sys.path.insert(0, sys.argv[1])
importlib.import_module(sys.argv[3])
assert sys.argv[3] in sys.modules
bad = [m for m in sys.argv[2].split(",") if m in sys.modules]
bad += [m for m in sys.modules if m.startswith(("vaani.training", "vaani.data", "torch", "transformers"))
        or "whisper" in m.lower() or m == "sounddevice"]
print("BAD", sorted(set(bad)))
sys.exit(1 if bad else 0)
"""
    r = subprocess.run([sys.executable, "-c", code, str(SRC), ",".join(TRAINING_ONLY_MODULES), module],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "BAD []" in r.stdout, r.stdout + r.stderr
