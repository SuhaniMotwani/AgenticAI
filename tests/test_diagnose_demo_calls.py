"""scripts/diagnose_demo_calls.py held-out summary (D4e). SYNTHETIC rows; no dataset, no model."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("diagnose_demo_calls", ROOT / "scripts" / "diagnose_demo_calls.py")
D = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("diagnose_demo_calls", D)
_spec.loader.exec_module(D)


def _r(spk: str, kind: str, caution: float | None, latch: float | None, split: str = "test") -> dict:
    target = None if kind == "neutral" else 10.0
    return {"split": split, "setting": "population", "speaker_label": spk, "kind": kind, "first_caution_s": caution,
            "first_latch_s": latch, "latch_from_target_s": None if latch is None or target is None else latch - target}


def test_heldout_counts_shares_and_times_and_ignores_validation_rows(capsys: pytest.CaptureFixture) -> None:
    rows = []
    for s in ("T01", "T02"):
        rows += [_r(s, "neutral", None, None), _r(s, "neutral", 5.0, None), _r(s, "neutral", None, None)]
    rows += [_r("T01", "fear", 12.0, 14.0), _r("T02", "fear", 8.0, 9.0),      # one latch before the target
             _r("T01", "sad", 11.0, 16.0), _r("T02", "sad", None, None)]
    rows += [_r("V01", "neutral", 3.0, 3.0, split="val")] * 5                    # never counted
    out = D.heldout(rows, n_boot=200)
    text = capsys.readouterr().out
    assert "TEST, run once, nothing was tuned on this" in text and "2 TEST speakers, 10 calls" in text
    assert out[("neutral", "first_caution_s")][0] == pytest.approx(2 / 6)
    assert out[("neutral", "first_latch_s")][0] == 0.0
    assert out[("fear", "first_latch_s")][0] == 1.0 and out[("sad", "first_latch_s")][0] == 0.5
    assert out[("fear", "median_latch_s")] == pytest.approx(1.5)    # (+4, -1) -> median +1.5
    assert "latched before the target 1" in text
    lo, hi = out[("neutral", "first_caution_s")][1:]
    assert 0.0 <= lo <= 2 / 6 <= hi <= 1.0


def test_heldout_flag_refuses_anything_but_one_test_run() -> None:
    for argv in (["--heldout"], ["--heldout", "--splits", "val"], ["--heldout", "--splits", "test"],
                 ["--heldout", "--splits", "test", "--settings", "population", "--from-json", "x.json"]):
        with pytest.raises(SystemExit):
            D.main(argv)
