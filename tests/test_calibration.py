"""Tests for src/vaani/eval/calibration.py and scripts/calibrate.py (P4.8 proposal tooling).

Synthetic data only, built in code. Expected values are worked out by hand in comments.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from vaani.eval import calibration as C
from vaani.streaming.aggregation import SmoothingConfig, SmoothingState, smooth_step

REPO = Path(__file__).resolve().parents[1]
STATES = ("calm", "stressed", "distressed")


def load_script():
    spec = importlib.util.spec_from_file_location("calibrate_script", REPO / "scripts" / "calibrate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def frame(rows: list[dict]) -> pd.DataFrame:
    """Prediction rows in the training file's column layout (only the columns the tool needs + states)."""
    full = []
    for r in rows:
        d = {"clip_id": r["clip"], "speaker_id": r["spk"], "window": r["w"]}
        d.update({f"logit_{s}": r.get(f"logit_{s}", 0.0) for s in STATES})
        d.update(distress_logit=r["z"], true_distress=r.get("y"), distress_available=r.get("avail", True))
        full.append(d)
    return pd.DataFrame(full)


def clip_rows(clip: str, spk: str, y: int, probs: list[float], **kw) -> list[dict]:
    return [{"clip": clip, "spk": spk, "w": i, "z": logit(p), "y": y, **kw} for i, p in enumerate(probs)]


def engine_loop(ts, ps, cfg):
    """Exactly what StreamingEngine does: one state per call, smooth_step on each scored update."""
    st, out = SmoothingState(), []
    for t, p in zip(ts, ps):
        st, s = smooth_step(st, t, p, cfg)
        out.append(s)
    return out


# ============================================================================ smoothing = engine
@pytest.mark.parametrize("cfg", [SmoothingConfig("none"), SmoothingConfig("ema", ema_alpha=0.3),
                                 SmoothingConfig("moving_average", window_s=2.5)])
def test_smoothing_is_identical_to_the_engines(cfg: SmoothingConfig) -> None:
    rng = np.random.default_rng(0)
    ts = [0, 1, 2, 4, 5, 9, 10]  # gaps = skipped (unvoiced) windows
    ps = rng.uniform(0, 1, len(ts)).tolist()
    assert C.smooth_clip(ts, ps, cfg) == engine_loop(ts, ps, cfg)


def test_smoothing_hand_values_and_engine_uses_the_same_function() -> None:
    # EMA alpha 0.5 on [0.2, 0.6, 1.0]: 0.2; 0.5*0.6+0.5*0.2 = 0.4; 0.5*1.0+0.5*0.4 = 0.7
    assert C.smooth_clip([0, 1, 2], [0.2, 0.6, 1.0], SmoothingConfig("ema", ema_alpha=0.5)) == pytest.approx([0.2, 0.4, 0.7])
    # MA 2 s, t 0..3, p 0,1,0,1: [0]; [0,1]; [1,0]; [0,1] -> 0, .5, .5, .5 ; a 3 s gap drops the old value
    ma = SmoothingConfig("moving_average", window_s=2)
    assert C.smooth_clip([0, 1, 2, 3], [0, 1, 0, 1], ma) == [0.0, 0.5, 0.5, 0.5]
    assert C.smooth_clip([0, 3], [1.0, 0.0], ma) == [1.0, 0.0]
    eng = (REPO / "src" / "vaani" / "streaming" / "engine.py").read_text(encoding="utf-8")
    assert "smooth_step(self._smooth, t, scores.distress_prob, self._smoothing)" in eng
    assert "self._smooth = SmoothingState()" in eng


def test_sigmoid_matches_the_formula_and_is_stable() -> None:
    x = np.array([-800.0, -3.0, 0.0, 2.0, 800.0])
    got = C.sigmoid(x)
    assert got[2] == 0.5 and got[0] == 0.0 and got[4] == 1.0 and np.isfinite(got).all()
    assert got[1] == pytest.approx(1 / (1 + math.exp(3))) and got[3] == pytest.approx(1 / (1 + math.exp(-2)))


# ============================================================================ no leakage between clips
def test_smoothing_state_resets_at_every_clip_start() -> None:
    # clip A all 0.95, clip B all 0.05. With EMA alpha 0.1 carry-over would lift B far above 0.05.
    rows = clip_rows("A", "s1", 1, [0.95] * 5) + clip_rows("B", "s1", 0, [0.05] * 5)
    cfg = SmoothingConfig("ema", ema_alpha=0.1)
    clips = C.clip_scores(C.validate(frame(rows + _filler())).rows, cfg, 1.0)
    i = list(clips.clip_id).index("B")
    assert clips.score[i] == pytest.approx(0.05)
    # same for the moving average, with B's windows starting at t = 0 again
    clips = C.clip_scores(C.validate(frame(rows + _filler())).rows, SmoothingConfig("moving_average", window_s=10), 1.0)
    assert clips.score[list(clips.clip_id).index("B")] == pytest.approx(0.05)


def _filler(n_spk: int = 5) -> list[dict]:
    """Extra speakers so validation (>= 5 speakers) passes; one clip of each class per speaker."""
    out: list[dict] = []
    for k in range(n_spk):
        out += clip_rows(f"f{k}p", f"fs{k}", 1, [0.6, 0.7]) + clip_rows(f"f{k}n", f"fs{k}", 0, [0.2, 0.3])
    return out


# ============================================================================ recall / false alarm by hand
NEG = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.50]
POS = [0.30, 0.35, 0.40, 0.45, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]


def test_toy_recall_at_fixed_false_alarm_by_hand() -> None:
    s, y = np.array(NEG + POS), np.array([0] * 10 + [1] * 10)
    # 10%: 1 false alarm allowed -> just above the 2nd highest negative (0.09) -> 0.0901;
    #      negatives >= 0.0901: only 0.50 -> FA 1/10; positives >= 0.0901: all 10 -> recall 1.0
    op = C.operating_point(s, y, 0.10)
    assert (op.threshold, op.n_fp, op.fa, op.n_tp, op.recall) == (0.0901, 1, 0.1, 10, 1.0)
    # 5% and 1%: 0 allowed -> just above 0.50 -> 0.5001; positives >= 0.5001: 0.55..0.80 = 6 -> 0.6
    for a in (0.05, 0.01):
        op = C.operating_point(s, y, a)
        assert (op.threshold, op.n_fp, op.n_tp, op.recall) == (0.5001, 0, 6, 0.6)


def test_ties_never_exceed_the_target_and_no_threshold_above_one() -> None:
    # three negatives tie at 0.5; 10% of 10 allows 1, but any threshold <= 0.5 admits all 3
    s = np.array([0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.5, 0.9])
    y = np.array([0] * 10 + [1, 1])
    op = C.operating_point(s, y, 0.10)
    assert op.threshold == 0.5001 and op.n_fp == 0 and op.n_tp == 1  # the positive tied at 0.5 is missed
    # a negative at 1.0 with 0 allowed: no threshold in [0, 1] -> reported as None, recall 0
    op = C.operating_point(np.array([1.0, 0.2, 0.9]), np.array([0, 0, 1]), 0.0)
    assert op.threshold is None and op.recall == 0.0


# ============================================================================ bootstrap
def _clips(n_spk: int = 8) -> C.Clips:
    rng = np.random.default_rng(3)
    rows: list[dict] = []
    for k in range(n_spk):
        for j in range(6):  # overlapping classes, so recall varies between resamples
            y = j % 2
            rows += clip_rows(f"c{k}_{j}", f"s{k}", y, rng.uniform(0.3, 0.9, 3).tolist() if y else
                              rng.uniform(0.1, 0.8, 3).tolist())
    return C.clip_scores(C.validate(frame(rows)).rows, SmoothingConfig("none"), 1.0)


def test_a_speakers_clips_and_windows_always_move_together(monkeypatch: pytest.MonkeyPatch) -> None:
    clips = _clips()
    groups = C.speaker_groups(clips.speaker)
    idx = C.resample_indices(groups, ["s2", "s0", "s2"])
    for s, g in groups.items():
        for i in g:  # every clip of a drawn speaker appears exactly as often as the speaker was drawn
            assert (idx == i).sum() == {"s2": 2, "s0": 1}.get(s, 0)
    seen: list[np.ndarray] = []
    real = C.resample_indices
    monkeypatch.setattr(C, "resample_indices", lambda gr, dr: seen.append(real(gr, dr)) or seen[-1])
    C.bootstrap(clips, (0.1,), 50, 1234)
    assert len(seen) == 50
    for idx in seen:  # a resample is always a union of whole speakers
        for s, g in groups.items():
            counts = {int((idx == i).sum()) for i in g}
            assert len(counts) == 1, (s, counts)
    # windows: clip scores are built from all of a clip's windows before resampling
    assert clips.n_windows.tolist() == [3] * len(clips.n_windows)


def test_bootstrap_is_reproducible_with_a_fixed_seed() -> None:
    clips = _clips()
    a = C.bootstrap(clips, (0.05, 0.1), 200, 1234)
    b = C.bootstrap(clips, (0.05, 0.1), 200, 1234)
    assert a == b
    c = C.bootstrap(clips, (0.05, 0.1), 200, 99)
    assert (c.recall_ci, c.threshold_ci) != (a.recall_ci, a.threshold_ci)


# ============================================================================ validation / edge cases
def _good() -> list[dict]:
    return _filler(5)


def test_missing_column_is_named() -> None:
    df = frame(_good()).drop(columns=["true_distress"])
    with pytest.raises(C.CalibrationError, match="missing column.*true_distress"):
        C.validate(df)


@pytest.mark.parametrize("mutate,match", [
    (lambda r: [dict(x, avail=False) for x in r], "zero rows with the distress label"),
    (lambda r: [x for x in r if x["spk"] in ("fs0", "fs1", "fs2", "fs3")], "only 4 speaker"),
    (lambda r: r[:1] + [dict(r[1], y=2)] + r[2:], "true_distress must be 0 or 1"),
    (lambda r: r + [dict(r[0])], "duplicate"),
    (lambda r: r + [dict(r[0], w=9, spk="other")], "more than one speaker_id"),
    (lambda r: r + [dict(r[0], w=9, y=0)], "more than one distress label"),
    (lambda r: [dict(x, z=math.nan) for x in r], "zero rows left after dropping non-finite"),
])
def test_unexpected_input_stops_with_a_clear_message(mutate, match) -> None:
    with pytest.raises(C.CalibrationError, match=match):
        C.validate(frame(mutate(_good())))


def test_masked_and_nan_rows_are_counted_and_dropped_visibly() -> None:
    rows = _good() + clip_rows("m", "fs0", 0, [0.9, 0.9], avail=False) + [
        {"clip": "f0p", "spk": "fs0", "w": 7, "z": math.nan, "y": 1}]
    df = frame(rows)
    df.loc[df["distress_available"] == False, "true_distress"] = None  # noqa: E712 (masked rows have no label)
    lo = C.validate(df)
    assert (lo.n_rows, lo.n_masked, lo.n_defined, lo.n_nonfinite, len(lo.rows)) == (23, 2, 21, 1, 20)


def test_short_clip_and_single_class_speaker_do_not_crash() -> None:
    rows = _good() + clip_rows("short", "solo", 1, [0.8])  # 1 window, far shorter than a 10 s MA span
    lo = C.validate(frame(rows))
    clips = C.clip_scores(lo.rows, SmoothingConfig("moving_average", window_s=10), 1.0)
    assert clips.score[list(clips.clip_id).index("short")] == pytest.approx(0.8)
    rep = _report(lo, clips)
    assert "with only one distress class: 1" in rep


def _report(lo: C.Loaded, clips: C.Clips, rates=(0.01, 0.05, 0.1), target=0.05) -> str:
    ops = {a: C.operating_point(clips.score, clips.label, a) for a in rates}
    boot = C.bootstrap(clips, rates, 100, 1234)
    return C.build_report(source="x.csv", loaded=lo, clips=clips, smoothing_note="method none", hop_s=1.0,
                          target_fa=target, rates=rates, ops=ops, boot=boot)


# ============================================================================ output guard
@pytest.mark.parametrize("bad", ["configs/safety.yaml", "configs/x.txt", "src/vaani/safety/x.txt",
                                 "src/x.txt", "outputs", "outputs/../configs/x.txt", "x.txt"])
def test_output_path_guard_refuses_configs_safety_and_anything_outside_outputs(bad: str, tmp_path: Path) -> None:
    with pytest.raises(C.CalibrationError):
        C.check_output_path(bad, tmp_path)
    with pytest.raises(C.CalibrationError):
        C.check_output_path(tmp_path / bad, tmp_path)


def test_output_path_guard_accepts_outputs(tmp_path: Path) -> None:
    assert C.check_output_path("outputs/p.txt", tmp_path) == (tmp_path / "outputs" / "p.txt").resolve()


# ============================================================================ end to end (script)
def _tmp_root(tmp_path: Path, rows: list[dict], smoothing: dict | None = None) -> Path:
    """A temp repo root. Its safety.yaml is the real one (read only) with the smoothing block set
    by the TEST, so the test never depends on what the human has put in the live file."""
    (tmp_path / "configs").mkdir()
    safety = yaml.safe_load((REPO / "configs" / "safety.yaml").read_text(encoding="utf-8"))  # read only
    safety["smoothing"] = smoothing or {"method": None, "window_s": None, "ema_alpha": None}
    (tmp_path / "configs" / "safety.yaml").write_text(yaml.safe_dump(safety), encoding="utf-8")
    (tmp_path / "configs" / "model.yaml").write_text(yaml.safe_dump({"window": {"length_s": 3, "hop_s": 1}}), encoding="utf-8")
    frame(rows).to_csv(tmp_path / "pred.csv", index=False)
    return tmp_path


def test_script_end_to_end_numbers_come_from_the_file(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    script = load_script()
    rng = np.random.default_rng(7)
    rows: list[dict] = []
    for k in range(6):
        for j in range(4):
            rows += clip_rows(f"c{k}_{j}", f"s{k}", j % 2, rng.uniform(0.05, 0.95, 4).tolist())
    root = _tmp_root(tmp_path, rows)
    assert script.main(["--predictions", str(root / "pred.csv"), "--out", "outputs/p.txt"], root=root) == 0
    out = capsys.readouterr().out
    rep = (root / "outputs" / "p.txt").read_text(encoding="utf-8")
    assert out.startswith(C.HEADER_LINE + "\n") and rep.splitlines()[0] == C.HEADER_LINE
    assert f"({len(rows)} rows)" in rep and "columns: clip_id, speaker_id, window" in rep
    assert "smoothing.method is NULL" in rep  # this temp root's safety.yaml has it null
    lo = C.validate(frame(rows))
    clips = C.clip_scores(lo.rows, SmoothingConfig("none"), 1.0)
    for a in (0.01, 0.05, 0.1):  # every threshold printed is the one recomputed here
        t = C.operating_point(clips.score, clips.label, a).threshold
        assert re.search(rf"^\s*{a * 100:g}% \|\s*{t:.4f} \|", rep, re.M), (a, t)
    assert f"windows per clip: min 4, median 4.0, max 4" in rep
    assert "thresholds.distress_latch" in rep and "thresholds.min_confidence" in rep
    assert "NOT PROPOSED: no validation label" in rep  # min_confidence is never invented
    # a different file gives different numbers (nothing hard-coded)
    rows2 = [dict(r, z=r["z"] * 0.5) for r in rows]
    frame(rows2).to_csv(root / "pred2.csv", index=False)
    script.main(["--predictions", str(root / "pred2.csv"), "--out", "outputs/q.txt"], root=root)
    assert (root / "outputs" / "q.txt").read_text(encoding="utf-8") != rep
    # the same file and seed twice: identical output
    script.main(["--predictions", str(root / "pred.csv"), "--out", "outputs/r.txt"], root=root)
    assert (root / "outputs" / "r.txt").read_text(encoding="utf-8") == rep


def test_script_applies_the_smoothing_configured_in_safety_yaml(tmp_path: Path) -> None:
    script = load_script()
    rng = np.random.default_rng(11)
    rows: list[dict] = []
    for k in range(6):
        for j in range(4):
            rows += clip_rows(f"c{k}_{j}", f"s{k}", j % 2, rng.uniform(0.05, 0.95, 5).tolist())
    root = _tmp_root(tmp_path, rows, {"method": "ema", "window_s": None, "ema_alpha": 0.3})
    assert script.main(["--predictions", str(root / "pred.csv"), "--out", "outputs/p.txt"], root=root) == 0
    rep = (root / "outputs" / "p.txt").read_text(encoding="utf-8")
    assert "smoothing: method ema (configs/safety.yaml)" in rep
    clips = C.clip_scores(C.validate(frame(rows)).rows, SmoothingConfig("ema", ema_alpha=0.3), 1.0)
    raw = C.clip_scores(C.validate(frame(rows)).rows, SmoothingConfig("none"), 1.0)
    assert not np.allclose(clips.score, raw.score)  # smoothing really changes the clip scores here
    for a in (0.01, 0.05, 0.1):
        t = C.operating_point(clips.score, clips.label, a).threshold
        assert re.search(rf"^\s*{a * 100:g}% \|\s*{t:.4f} \|", rep, re.M), (a, t)


def test_script_refuses_configs_and_safety_and_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    script = load_script()
    root = _tmp_root(tmp_path, _good())
    before = {p: p.read_bytes() for p in (root / "configs").iterdir()}
    for bad in ("configs/safety.yaml", "src/vaani/safety/t.txt"):
        assert script.main(["--predictions", str(root / "pred.csv"), "--out", bad], root=root) == 2
    assert {p: p.read_bytes() for p in (root / "configs").iterdir()} == before
    assert not (root / "src").exists() and not (root / "outputs").exists()
    assert "refusing to write" in capsys.readouterr().err


def test_script_stops_on_a_missing_column(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    script = load_script()
    root = _tmp_root(tmp_path, _good())
    frame(_good()).drop(columns=["distress_available"]).to_csv(root / "pred.csv", index=False)
    assert script.main(["--predictions", str(root / "pred.csv"), "--out", "outputs/p.txt"], root=root) == 2
    assert "missing column(s): distress_available" in capsys.readouterr().err


# ============================================================================ isolation
FORBIDDEN = ("adversaries", "probes", "contrastive", "losses", "sampler", "objective", "labels",
             "vaani.data", "loaders", "pipeline", "feature_provider", "training", "whisper")


@pytest.mark.parametrize("path", [REPO / "src" / "vaani" / "eval" / "calibration.py", REPO / "scripts" / "calibrate.py"])
def test_no_training_only_imports(path: Path) -> None:
    names: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            names += [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            names += [a.name for a in node.names]
    assert not [n for n in names if any(f in n for f in FORBIDDEN)], names


def test_importing_the_tool_loads_no_training_module_in_a_fresh_process() -> None:
    code = r"""
import runpy, sys
sys.path.insert(0, sys.argv[1])
runpy.run_path(sys.argv[2], run_name="not_main")  # the script's imports (incl. vaani.eval.calibration), not main()
assert "vaani.eval.calibration" in sys.modules and "vaani.streaming.aggregation" in sys.modules
bad = [m for m in sys.modules if m.startswith(("vaani.training", "vaani.data", "vaani.models.adversaries",
       "vaani.models.losses", "vaani.eval.probes")) or "whisper" in m.lower()]
print("BAD", bad)
sys.exit(1 if bad else 0)
"""
    r = subprocess.run([sys.executable, "-c", code, str(REPO / "src"), str(REPO / "scripts" / "calibrate.py")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "BAD []" in r.stdout, r.stdout + r.stderr
