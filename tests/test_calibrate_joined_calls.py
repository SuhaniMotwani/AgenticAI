"""scripts/calibrate_joined_calls.py (D4d). SYNTHETIC results generated here; no dataset, no model."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from vaani.streaming.aggregation import SmoothingConfig, SmoothingState, smooth_step

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("calibrate_joined_calls", ROOT / "scripts" / "calibrate_joined_calls.py")
C = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("calibrate_joined_calls", C)
_spec.loader.exec_module(C)


def _timeline(raws: list[float | None], alpha: float = 0.3) -> list[list]:
    cfg, st, out = SmoothingConfig(method="ema", ema_alpha=alpha), SmoothingState(), []
    for i, p in enumerate(raws):
        t = float(i + 3)
        if p is None:
            out.append([t, "NORMAL", None, None])
        else:
            st, s = smooth_step(st, t, p, cfg)
            out.append([t, "NORMAL", p, s])
    return out


def _row(split: str, spk: str, kind: str, call: str, raws: list[float | None]) -> dict:
    return {"setting": "population", "split": split, "speaker_label": spk, "speaker": "synthetic", "kind": kind,
            "call": call, "target_s": 6.0 if kind != "neutral" else None, "seconds": 20.0, "timeline": _timeline(raws)}


def _doc(test_raw: float) -> dict:
    rng = np.random.default_rng(0)
    rows = []
    for s in range(6):
        for k in range(3):
            rows.append(_row("val", f"V{s:02d}", "neutral", f"neutral{k + 1}", list(rng.uniform(0.0, 0.5, 15))))
        rows.append(_row("val", f"V{s:02d}", "fear", "fear", [0.1, 0.1, 0.1, None, 0.6, 0.8, 0.9, 0.9]))
        rows.append(_row("val", f"V{s:02d}", "sad", "sad", [0.1, 0.1, 0.1, 0.7, 0.9, 0.95, 0.95, 0.9]))
        rows.append(_row("test", f"T{s:02d}", "neutral", "neutral1", [test_raw] * 10))
    return {"checkpoint_id": "synthetic", "seed": 1234, "rows": rows}


def _run(tmp_path: Path, doc: dict) -> str:
    p = tmp_path / "r.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert C.main([str(p)]) == 0
    return buf.getvalue()


def test_test_rows_never_change_any_printed_number(tmp_path: Path) -> None:
    a, b = _run(tmp_path, _doc(0.01)), _run(tmp_path, _doc(0.99))
    assert a == b
    assert "test rows ignored: 6" in a and "PROVISIONAL" in a and "Nothing chosen, nothing written" in a


def test_replay_reproduces_the_engine_smoothing_and_refuses_a_mismatch() -> None:
    rows = [_row("val", "V00", "neutral", "neutral1", [0.2, None, 0.7, 0.4])]
    assert C.check_replay(rows, 0.3) == 1
    with pytest.raises(SystemExit):
        C.check_replay(rows, 0.1)  # stored at 0.3: a different alpha does not reproduce it


def test_threshold_keeps_at_most_the_rate_of_neutral_calls_above_it() -> None:
    m = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    for rate in (0.05, 0.1, 0.2, 0.5):
        v = C.threshold(m, rate)
        assert np.mean(m > v) <= rate + 1e-12
    assert C.threshold(m, 0.1) == 0.9 and C.threshold(m, 0.05) == 0.95
    assert C.crossing([(3.0, 0.2), (4.0, 0.95), (5.0, 0.99)], 0.9) == 4.0
    assert C.crossing([(3.0, 0.2)], 0.9) is None


def test_demo_speaker_rule_is_the_lower_median_speaker() -> None:
    rows = []
    for s, level in (("V01", 0.9), ("V02", 0.1), ("V03", 0.5), ("V04", 0.3)):  # medians .9 .1 .5 .3
        for k in range(3):
            rows.append(_row("val", s, "neutral", f"neutral{k + 1}", [level, level]))
    lo, hi, vals = C.demo_speaker(rows)
    assert [lab for _, lab in vals] == ["V02", "V04", "V03", "V01"]
    assert (lo, hi) == ("V04", "V03")  # 4 speakers: the 2nd and 3rd by value; the lower one is chosen


def test_auc_counts_ties_as_half() -> None:
    assert C.auc(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 1.0
    assert C.auc(np.array([0.5]), np.array([0.5])) == 0.5
    assert C.auc(np.array([0.1]), np.array([0.9])) == 0.0
