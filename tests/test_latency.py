"""Latency harness tooling (P5.4). No real measurement is run here: synthetic audio, fake models.

Percentiles are nearest-rank: value number ceil(p * n / 100) of the sorted list (1-based).
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

from vaani.eval.latency import (
    REQUIRED_FIELDS,
    STAT_FIELDS,
    InsufficientVoicedError,
    LatencyConfig,
    LatencyConfigError,
    LatencyResultError,
    ModelInfo,
    PlaceholderResultError,
    build_result,
    check_output_path,
    collect_updates,
    describe_model,
    percentile_nearest_rank,
    runtime_info,
    summarize_ms,
    write_result,
)
from vaani.features.baseline import BaselineConfig, PopulationStats
from vaani.streaming.aggregation import TurnConfig
from vaani.streaming.engine import StreamingConfig, StreamingEngine
from vaani.streaming.scoring import Scores

ROOT = Path(__file__).resolve().parents[1]
REAL_INFO = ModelInfo(kind="TorchFusionAdapter", precision="float32", file_names=("fusion.pt",), placeholder=False)


# ============================================================================ percentiles
def test_nearest_rank_hand_values_five() -> None:
    v = [5, 1, 4, 2, 3]  # sorted 1 2 3 4 5
    # p50: ceil(2.5) = 3 -> 3 ; p95: ceil(4.75) = 5 -> 5 ; p20: ceil(1.0) = 1 -> 1 ; p100 -> 5
    assert [percentile_nearest_rank(v, p) for p in (50, 95, 20, 100)] == [3, 5, 1, 5]


def test_nearest_rank_hand_values_ten() -> None:
    v = [100, 90, 80, 70, 60, 50, 40, 30, 20, 10]
    # p10: ceil(1) = 1 -> 10 ; p50: ceil(5) = 5 -> 50 ; p90: 9 -> 90 ; p95: ceil(9.5) = 10 -> 100 ; p99 -> 100
    assert [percentile_nearest_rank(v, p) for p in (10, 50, 90, 95, 99)] == [10, 50, 90, 100, 100]


def test_nearest_rank_rank_is_exact() -> None:
    # 20 values: p95 rank = ceil(95 * 20 / 100) = ceil(19) = 19 exactly (0.95 * 20 in floats must not become 20)
    assert percentile_nearest_rank(list(range(1, 21)), 95) == 19
    assert percentile_nearest_rank([7.5], 50) == 7.5


@pytest.mark.parametrize("p", [0, -1, 101, math.nan, True])
def test_nearest_rank_rejects_bad_p(p: Any) -> None:
    with pytest.raises(ValueError):
        percentile_nearest_rank([1, 2], p)


def test_nearest_rank_rejects_empty() -> None:
    with pytest.raises(ValueError):
        percentile_nearest_rank([], 50)


def test_summary_and_strict_target() -> None:
    # seconds 0.1 .. 0.6 -> ms 100 .. 600 ; n = 6
    # p50: ceil(3) = 3 -> 300 ; p95: ceil(5.7) = 6 -> 600 ; p99 -> 600 ; mean 350
    s = summarize_ms([0.6, 0.1, 0.5, 0.2, 0.4, 0.3], target_ms=500)
    assert s["n"] == 6
    assert [s["p50_ms"], s["p95_ms"], s["p99_ms"], s["max_ms"], s["mean_ms"]] == pytest.approx([300, 600, 600, 600, 350])
    assert (s["met_p50"], s["met_p95"]) == (True, False)
    # equal to the target is NOT met (strictly below required)
    eq = summarize_ms([0.5], target_ms=500)
    assert eq["p50_ms"] == pytest.approx(500) and eq["met_p50"] is False


def test_summary_of_nothing() -> None:
    s = summarize_ms([], target_ms=500)
    assert s["n"] == 0 and s["p95_ms"] is None


# ============================================================================ config
def test_config_from_real_eval_yaml_refuses_null_but_keeps_spec_target() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))
    assert cfg["latency"]["target_ms"] == 500  # spec: < 500 ms per update
    with pytest.raises(LatencyConfigError, match="warmup_updates"):
        LatencyConfig.from_eval_yaml(cfg)


@pytest.mark.parametrize("kw", [dict(target_ms=0), dict(warmup_updates=-1), dict(measured_updates=0),
                                dict(measured_updates=2.5), dict(min_voiced_fraction=0), dict(torch_num_threads=0)])
def test_config_validation(kw: dict[str, Any]) -> None:
    d: dict[str, Any] = dict(target_ms=500, warmup_updates=2, measured_updates=5, min_voiced_fraction=0.5)
    d.update(kw)
    with pytest.raises(LatencyConfigError):
        LatencyConfig(**d)


# ============================================================================ scripted fake engine
class ScriptedEngine:
    """Duck-typed engine: one update per push with scripted latency / scored flags."""

    def __init__(self, latencies_s: list[float], scored: list[bool]) -> None:
        self.config = SimpleNamespace(window_samples=3, hop_samples=1)
        self.latencies, self.scored, self.pushed = latencies_s, scored, []

    def push(self, b: np.ndarray, a: np.ndarray | None = None) -> list[Any]:
        i = len(self.pushed)
        self.pushed.append(b.size)
        ok = self.scored[i]
        return [SimpleNamespace(index=i, latency_s=self.latencies[i], scored=ok, failure=None if ok else "silence",
                                decision=SimpleNamespace(safe_branch=not ok))]


def test_warmup_excluded_and_exactly_measured_count() -> None:
    # 4 warm-up updates of 9 s each, then 500 measured updates of 1 .. 500 ms, then extra 9 s updates
    lat = [9.0] * 4 + [k / 1000 for k in range(1, 501)] + [9.0] * 10
    eng = ScriptedEngine(lat, [True] * len(lat))
    cfg = LatencyConfig(target_ms=500, warmup_updates=4, measured_updates=500, min_voiced_fraction=0.5)
    run = collect_updates(eng, np.ones(5, np.float32), None, cfg.warmup_updates, cfg.measured_updates)  # type: ignore[arg-type]
    assert len(eng.pushed) == 504                          # exactly warm-up + measured updates were run
    assert eng.pushed[:2] == [3, 1]                        # first push = one window, then one hop each
    assert [u.index for u in run.updates] == list(range(4, 504))
    res = build_result(run, cfg, model=REAL_INFO, audio_duration_s=12.0, sample_rate_hz=16000, window_s=3,
                       hop_s=1, runtime={})
    a = res["all_updates"]
    # 1..500 ms: p50 = value 250 ; p95 = value 475 ; p99 = value 495 ; max 500 ; mean 250.5
    assert [a["p50_ms"], a["p95_ms"], a["p99_ms"], a["max_ms"], a["mean_ms"]] == pytest.approx(
        [250, 475, 495, 500, 250.5])
    assert a["n"] == 500 and res["counts"]["warmup_updates"] == 4 and res["counts"]["measured_updates"] == 500
    assert res["target_met"] is True                       # 475 < 500


def test_voiced_only_statistics_and_counts() -> None:
    # 10 measured: voiced ones take 100..600 ms (6), silent ones take 1 ms (4)
    lat = [0.1, 0.001, 0.2, 0.001, 0.3, 0.4, 0.001, 0.5, 0.6, 0.001]
    scored = [x > 0.01 for x in lat]
    cfg = LatencyConfig(target_ms=500, warmup_updates=0, measured_updates=10, min_voiced_fraction=0.5)
    run = collect_updates(ScriptedEngine(lat, scored), np.ones(5, np.float32), None, 0, 10)  # type: ignore[arg-type]
    res = build_result(run, cfg, model=REAL_INFO, audio_duration_s=12.0, sample_rate_hz=16000, window_s=3,
                       hop_s=1, runtime={})
    assert res["counts"] == {"warmup_updates": 0, "measured_updates": 10, "voiced": 6, "silent": 4,
                             "other_unscored": 0, "safe_branch": 4}
    assert res["voiced_fraction"] == pytest.approx(0.6)
    # all 10 sorted: 1,1,1,1,100,200,300,400,500,600 -> p50 = value 5 = 100 ; p95 = value ceil(9.5)=10 = 600
    assert (res["all_updates"]["p50_ms"], res["all_updates"]["p95_ms"]) == pytest.approx((100, 600))
    # voiced 6: 100..600 -> p50 = value 3 = 300 ; p95 = value ceil(5.7)=6 = 600
    assert (res["voiced_updates"]["p50_ms"], res["voiced_updates"]["p95_ms"]) == pytest.approx((300, 600))
    assert res["target_met"] is False


def test_target_met_uses_p95_not_p50() -> None:
    # 20 updates: 18 at 100 ms, 2 at 700 ms -> p50 = 100 (met) ; p95 = value 19 = 700 (not met)
    lat = [0.1] * 18 + [0.7] * 2
    cfg = LatencyConfig(target_ms=500, warmup_updates=0, measured_updates=20, min_voiced_fraction=1.0)
    run = collect_updates(ScriptedEngine(lat, [True] * 20), np.ones(5, np.float32), None, 0, 20)  # type: ignore[arg-type]
    res = build_result(run, cfg, model=REAL_INFO, audio_duration_s=12.0, sample_rate_hz=16000, window_s=3,
                       hop_s=1, runtime={})
    assert (res["all_updates"]["met_p50"], res["all_updates"]["met_p95"], res["target_met"]) == (True, False, False)


def test_target_met_needs_voiced_p95_too() -> None:
    # 19 silent updates at 1 ms + 1 voiced at 600 ms.
    # all 20 sorted: p95 = value ceil(19) = 19 = 1 ms (met) ; voiced (1 value): p95 = 600 ms (not met)
    # -> target_met False: the cheap silent updates must not hide a slow voiced pipeline.
    lat = [0.001] * 19 + [0.6]
    scored = [False] * 19 + [True]
    cfg = LatencyConfig(target_ms=500, warmup_updates=0, measured_updates=20, min_voiced_fraction=0.05)
    run = collect_updates(ScriptedEngine(lat, scored), np.ones(5, np.float32), None, 0, 20)  # type: ignore[arg-type]
    res = build_result(run, cfg, model=REAL_INFO, audio_duration_s=12.0, sample_rate_hz=16000, window_s=3,
                       hop_s=1, runtime={})
    assert res["all_updates"]["met_p95"] is True and res["voiced_updates"]["met_p95"] is False
    assert res["target_met"] is False


def test_refuses_too_few_voiced_updates() -> None:
    lat = [0.01] * 10
    scored = [True] * 4 + [False] * 6  # 0.4 < 0.5
    cfg = LatencyConfig(target_ms=500, warmup_updates=0, measured_updates=10, min_voiced_fraction=0.5)
    run = collect_updates(ScriptedEngine(lat, scored), np.ones(5, np.float32), None, 0, 10)  # type: ignore[arg-type]
    with pytest.raises(InsufficientVoicedError):
        build_result(run, cfg, model=REAL_INFO, audio_duration_s=12.0, sample_rate_hz=16000, window_s=3,
                     hop_s=1, runtime={})


# ============================================================================ the real engine path
SR = 100  # TEST sample rate (spec: 16 kHz)


class FakeModel:
    state_names = ("calm", "sad")

    def score(self, audio: np.ndarray, sr: int, z: np.ndarray, missing: np.ndarray, voiced: bool) -> Scores:
        return Scores(arousal=0.0, valence=0.0, state_probs={"calm": 0.9, "sad": 0.1}, distress_prob=0.1)


def _engine() -> StreamingEngine:
    safety = {  # TEST values only (the real safety.yaml is human-owned and null)
        "thresholds": {"caution_enter": 0.5, "distress_latch": 0.8, "min_confidence": 0.3},
        "handoff": {"delay_s": 2}, "smoothing": {"method": "none"},
        "audio_quality": {"clipping_ratio_max": 0.01, "dropout_max_s": 0.5, "min_rms": 0.01},
        "reason_codes": {"top_k": 2, "min_abs_z": 1.0, "features": {"feat_loud": "loudness"}},
        "audit_log": {"enabled": False},
    }
    cfg = StreamingConfig(sample_rate_hz=SR, window_s=3, hop_s=1, min_voiced_fraction=0.5, clip_level=0.99,
                          confidence="max_state_prob", turns=TurnConfig(gap_s=2, aggregation="mean"))
    base = BaselineConfig(frame_period_s=1, warmup_voiced_s=2, min_voiced_s=2, ema_alpha=0.5, min_std_ratio=0.5,
                          clip_z=5)
    pop = PopulationStats(("feat_loud",), mean=np.array([10.0]), std=np.array([1.0]), n_frames=10)
    return StreamingEngine(cfg, safety, base, pop,
                           lambda x, sr: {"feat_loud": float(np.sqrt(np.mean(np.square(x, dtype=np.float64))) * 100)},
                           FakeModel(), lambda x, sr: np.abs(x) >= 0.05)


def _speech(seconds: float) -> np.ndarray:
    x = np.full(int(seconds * SR), 0.1, dtype=np.float32)
    x[1::2] = -0.1
    return x


def test_real_engine_runs_exactly_warmup_plus_measured_updates() -> None:
    eng = _engine()
    clip = np.concatenate([_speech(6), np.full(4 * SR, 0.001, np.float32)])  # 10 s: speech then quiet, looped
    run = collect_updates(eng, clip, None, warmup_updates=3, measured_updates=12)
    assert len(eng.audit_entries) == 15                      # 3 warm-up + 12 measured, nothing more
    assert [u.index for u in run.updates] == list(range(3, 15))
    assert [u.t_s for u in run.updates] == [float(t) for t in range(6, 18)]  # updates at 3, 4, ... s; drop 3
    # windows [t-3, t) of the 10 s loop (speech 0-6, quiet 6-10): voiced if >= 1.5 s speech in it
    # t = 6..18 -> t6 3/3, t7 2/3, t8 1/3, t9 0, t10 0, t11 (10-11 is speech again) 1/3, t12 2/3,
    # t13 3/3, t14 3/3, t15 3/3, t16 3/3, t17 2/3  -> voiced: 6,7,12,13,14,15,16,17 = 8 of 12
    assert [u.scored for u in run.updates] == [True, True, False, False, False, False,
                                                True, True, True, True, True, True]
    assert all(u.latency_s >= 0 for u in run.updates)


# ============================================================================ placeholder / JSON / paths
def _tiny_adapter() -> Any:
    torch = pytest.importorskip("torch")
    from transformers import WavLMConfig, WavLMModel

    from vaani.models.fusion import FusionConfig, FusionModel
    from vaani.models.wavlm_branch import WavLMBranch, WavLMBranchConfig
    from vaani.streaming.torch_adapter import TorchFusionAdapter

    torch.manual_seed(0)
    enc = WavLMModel(WavLMConfig(hidden_size=16, num_hidden_layers=8, num_attention_heads=2, intermediate_size=32,
                                 conv_dim=(8,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2))
    branch = WavLMBranch(WavLMBranchConfig(checkpoint=None, run_up_to_layer=8, use_layers=(3, 4, 5, 6, 7, 8),
                                           layer_weighting="softmax", pooling="mean_std", freeze_encoder=True), enc)
    fusion = FusionModel(FusionConfig(input_dim_a=32, input_dim_b=1, proj_dim_a=4, proj_dim_b=4, hidden_dim=8,
                                      dropout=0.0, num_states=2, seed=0))
    return TorchFusionAdapter(branch, fusion, ("calm", "sad"))


def test_describe_model_placeholder_rules(tmp_path: Path) -> None:
    assert describe_model(FakeModel()).placeholder is True
    adapter = _tiny_adapter()
    assert describe_model(adapter).placeholder is True          # no weights file = random init = placeholder
    info = describe_model(adapter, [tmp_path / "deep" / "wavlm_branch.pt", tmp_path / "fusion.pt"])
    assert info == ModelInfo("TorchFusionAdapter", "float32", ("wavlm_branch.pt", "fusion.pt"), False)


def _result(model: ModelInfo) -> dict[str, Any]:
    run = collect_updates(ScriptedEngine([0.01] * 5, [True] * 5), np.ones(5, np.float32), None, 0, 5)  # type: ignore[arg-type]
    cfg = LatencyConfig(target_ms=500, warmup_updates=0, measured_updates=5, min_voiced_fraction=0.5)
    return build_result(run, cfg, model=model, audio_duration_s=12.5, sample_rate_hz=16000, window_s=3, hop_s=1,
                        runtime=runtime_info(None))


def test_placeholder_result_is_refused(tmp_path: Path) -> None:
    res = _result(describe_model(FakeModel()))
    assert res["placeholder"] is True
    results = tmp_path / "results"
    with pytest.raises(PlaceholderResultError):
        write_result(res, results / "latency.json", results)
    assert not results.exists()


def test_json_has_every_field_and_no_path(tmp_path: Path) -> None:
    secret_dir = tmp_path / "private_models_dir"
    info = describe_model(_tiny_adapter(), [secret_dir / "wavlm_branch.pt", secret_dir / "fusion.pt"])
    results = tmp_path / "results"
    out = write_result(_result(info), results / "tables" / "latency.json", results)
    text = out.read_text(encoding="utf-8")
    data = json.loads(text)
    assert set(REQUIRED_FIELDS) <= set(data)
    for block in ("all_updates", "voiced_updates"):
        assert set(STAT_FIELDS) <= set(data[block])
    assert set(data["runtime"]) >= {"cpu_model", "logical_cores", "os", "python_version", "torch_version",
                                    "onnxruntime_version", "torch_num_threads", "onnxruntime_intra_op_threads"}
    assert data["audio"] == {"duration_s": 12.5, "sample_rate_hz": 16000, "looped": True}
    assert data["window"] == {"window_s": 3, "hop_s": 1}
    assert data["commit"] == "" and data["power_plan_note"] == "" and data["per_stage_ms"] is None
    assert data["model"]["file_names"] == ["wavlm_branch.pt", "fusion.pt"]
    for leak in (str(tmp_path), "private_models_dir", "\\\\", ":/"):
        assert leak not in text
    assert data["percentile_method"] == "nearest-rank"


def test_output_path_rules(tmp_path: Path) -> None:
    results = tmp_path / "results"
    res = _result(REAL_INFO)
    for bad in (tmp_path / "latency.json", results, results / "latency.txt", results / ".." / "escape.json"):
        with pytest.raises(LatencyResultError):
            write_result(res, bad, results)
    p = write_result(res, results / "latency.json", results)
    first = p.read_text(encoding="utf-8")
    with pytest.raises(LatencyResultError, match="overwrite"):
        write_result({**res, "target_ms": 1}, p, results)
    assert p.read_text(encoding="utf-8") == first
    write_result({**res, "target_ms": 1}, p, results, overwrite=True)
    assert json.loads(p.read_text(encoding="utf-8"))["target_ms"] == 1
    assert sorted(x.name for x in results.iterdir()) == ["latency.json"]  # nothing else written


def test_incomplete_result_is_refused(tmp_path: Path) -> None:
    res = _result(REAL_INFO)
    del res["runtime"]
    with pytest.raises(LatencyResultError, match="runtime"):
        write_result(res, tmp_path / "results" / "x.json", tmp_path / "results")


# ============================================================================ script
def _script() -> Any:
    spec = importlib.util.spec_from_file_location("measure_latency", ROOT / "scripts" / "measure_latency.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_script_refuses_path_outside_results(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = _script().main(["--audio", str(tmp_path / "a.wav"), "--out", str(tmp_path / "x.json"), "--model", "torch"])
    assert code == 2 and "inside results/" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_script_refuses_while_configs_are_null(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = ROOT / "results" / "tables" / "_pytest_latency_never_written.json"
    code = _script().main(["--audio", str(tmp_path / "a.wav"), "--out", str(out), "--model", "torch",
                           "--wavlm-branch", "w.pt", "--fusion-weights", "f.pt"])
    assert code == 2 and "warmup_updates" in capsys.readouterr().err
    assert not out.exists()
