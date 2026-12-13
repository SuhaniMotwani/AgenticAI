"""Demo (D1b): engine diagnostics reach the page fields; the engine source can never run on the
fixture's SAMPLE safety config. SYNTHETIC inputs only.

Audio is generated in code at a TEST sample rate, the engine runs with a fake feature function,
a fake VAD and a fake 7-state model, and the safety config used with the real engine is a TEST
config (configs/safety.yaml is human-owned and still null). The configs the demo reads are
replaced in memory; population statistics and an EMPTY stand-in best.pt go to pytest temporary
folders (the checkpoint loader itself is replaced: no weights anywhere).
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from vaani.demo import adapter as A
from vaani.demo import server as S
from vaani.features.baseline import PopulationStats
from vaani.streaming import engine as engine_mod
from vaani.streaming.checkpoint import LoadedCheckpoint
from vaani.streaming.scoring import Scores
from vaani.streaming.sources import ArraySource

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SAFETY_DIR = SRC / "vaani" / "safety"
DEMO_DIR = SRC / "vaani" / "demo"
SM = yaml.safe_load((ROOT / "configs" / "states_mapping.yaml").read_text(encoding="utf-8"))
NAMES, COVERED, UNCOVERED = A.state_coverage(SM)
SR = 100  # TEST sample rate (spec: 16 kHz)
DIAG_KEYS = ("stage_timings_ms", "baseline_warmup_done", "top_deviations")


def _safety_hashes() -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SAFETY_DIR.glob("*.py"))}


SAFETY_BEFORE = _safety_hashes()


# ============================================================================ synthetic rig
def tone(seconds: float, amp: float) -> np.ndarray:
    x = np.full(int(round(seconds * SR)), amp, dtype=np.float32)
    x[1::2] = -amp
    return x


def features(x: np.ndarray, sr: int) -> dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    rms = float(np.sqrt(np.mean(a * a)))
    return {"feat_loud": rms * 100, "feat_peak": float(np.max(np.abs(a))) * 10, "feat_voiced": float(
        np.mean(np.abs(a) >= 0.05)), "feat_a": rms * 37, "feat_b": rms * rms * 900, "feat_c": math.cos(rms * 30)}


FEATS = ("feat_loud", "feat_peak", "feat_voiced", "feat_a", "feat_b", "feat_c")


def vad(x: np.ndarray, sr: int) -> np.ndarray:
    return np.abs(x) >= 0.05


class SevenStateModel:
    """Fake model over the 7 configured states; distress rises with the window's loudness."""

    state_names = NAMES

    def score(self, audio: np.ndarray, sr: int, z: np.ndarray, missing: np.ndarray, voiced: bool) -> Scores:
        level = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        d = min(0.95, level * 3)
        p = np.full(7, (1 - d) / 6)
        p[NAMES.index("distressed")] = d
        return Scores(arousal=0.1, valence=-0.1, state_probs=dict(zip(NAMES, p.tolist())), distress_prob=d)


def safety_cfg() -> dict[str, Any]:
    """TEST values only (configs/safety.yaml is human-owned and null)."""
    return {
        "thresholds": {"caution_enter": 0.4, "distress_latch": 0.8, "min_confidence": 0.1},
        "handoff": {"delay_s": 2}, "smoothing": {"method": "none"},
        "audio_quality": {"clipping_ratio_max": 0.01, "dropout_max_s": 0.5, "min_rms": 0.01},
        "reason_codes": {"top_k": 2, "min_abs_z": 0.5,
                         "features": {f: "level " + "abcdef"[i] for i, f in enumerate(FEATS)}},
        "audit_log": {"enabled": False},
    }


def make_cfgs(tmp_path: Path, safety: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Every config the demo reads, TEST values (in memory; population stats in tmp_path)."""
    pop = PopulationStats(FEATS, mean=np.array([10.0, 1.0, 0.5, 3.7, 9.0, 0.0]),
                          std=np.array([1.0, 0.2, 0.1, 0.5, 4.0, 0.5]), n_frames=10)
    pop_path = pop.save(tmp_path / "population_stats.json")
    return {
        "model": {"window": {"length_s": 3, "hop_s": 1},
                  "baselining": {"enabled": True, "warmup_voiced_s": 2, "ema_alpha": 0.5, "min_voiced_s": 2,
                                 "min_std_ratio": 0.5, "clip_z": 5, "population_stats_path": str(pop_path),
                                 "apply_to": "egemaps_only"}},
        "data": {"audio": {"sample_rate_hz": SR}},
        "safety": safety_cfg() if safety is None else safety,
        "streaming": {"vad": {"min_voiced_fraction": 0.5}, "audio_quality": {"clip_level": 0.99},
                      "model": {"confidence": "max_state_prob"}, "turns": {"gap_s": 2, "aggregation": "mean"},
                      "channels": {"borrower_channel": None}},
        "states_mapping": SM,
    }


AUDIO = np.concatenate([tone(6, 0.1), tone(6, 0.3), np.full(3 * SR, 0.001, np.float32), tone(3, 0.1)])


def run_clip(tmp_path: Path, diagnostics: bool) -> list[dict[str, Any]]:
    eng = A.new_engine(make_cfgs(tmp_path), SevenStateModel(), tmp_path, features=features, vad=vad,
                       diagnostics=diagnostics)
    assert eng.diagnostics is diagnostics
    ctx = A.ClipContext("a", A.SOURCE_ENGINE, "test-ckpt", NAMES, COVERED, UNCOVERED, 3.0)
    out: list[dict[str, Any]] = []
    A.run_engine_clip(eng, ArraySource(AUDIO, None, 7), ctx, out.append, realtime=False)
    return out


# ============================================================================ diagnostics -> page fields
def test_diagnostics_fill_the_previously_null_fields(tmp_path: Path) -> None:
    on = run_clip(tmp_path, True)
    assert len(on) == 16 and any(u["scored"] for u in on) and any(not u["scored"] for u in on)
    seen_warm = []
    for u in on:
        assert tuple(u) == A.UPDATE_KEYS
        json.loads(A.dumps(u))  # strict JSON
        tm = u["stage_timings_ms"]
        assert isinstance(tm, dict) and tm and "safety" in tm
        assert set(tm) <= set(engine_mod.DIAG_STAGES)
        assert all(isinstance(v, float) and math.isfinite(v) and v >= 0 for v in tm.values())
        assert isinstance(u["baseline_warmup_done"], bool)
        seen_warm.append(u["baseline_warmup_done"])
        if u["scored"]:
            assert isinstance(u["top_deviations"], list) and len(u["top_deviations"]) <= 5
            for d in u["top_deviations"]:
                assert set(d) == {"feature", "z"} and d["feature"] in FEATS and isinstance(d["z"], float)
            zs = [abs(d["z"]) for d in u["top_deviations"]]
            assert zs == sorted(zs, reverse=True)
        else:
            assert u["top_deviations"] is None
    assert seen_warm[0] is False and seen_warm[-1] is True  # warm-up is reported, then reached
    assert any(len(u["top_deviations"] or []) == 5 for u in on)  # 6 features -> truncated to 5


def test_without_diagnostics_the_fields_stay_null_and_everything_else_is_identical(tmp_path: Path) -> None:
    on, off = run_clip(tmp_path, True), run_clip(tmp_path, False)
    assert len(on) == len(off)
    for a, b in zip(on, off):
        assert b["stage_timings_ms"] is None and b["baseline_warmup_done"] is None and b["top_deviations"] is None
        skip = {*DIAG_KEYS, "latency_ms", "audit_entries"}
        assert {k: v for k, v in a.items() if k not in skip} == {k: v for k, v in b.items() if k not in skip}
        strip = [{k: v for k, v in e.items() if k not in ("timestamp_utc", "session_id")} for e in a["audit_entries"]]
        assert strip == [{k: v for k, v in e.items() if k not in ("timestamp_utc", "session_id")}
                         for e in b["audit_entries"]]
    assert {u["fsm_state"] for u in off} & {"CAUTION", "DISTRESS_LATCH", "HANDOFF"}


def test_run_script_diagnostics_flag_defaults_on() -> None:
    base = ["--source", "fixture"]
    assert S.parse_args(base).diagnostics is True
    assert S.parse_args([*base, "--no-diagnostics"]).diagnostics is False
    assert S.parse_args([*base, "--diagnostics"]).diagnostics is True


# ============================================================================ never the SAMPLE safety config
def test_new_engine_refuses_the_sample_safety_config(tmp_path: Path) -> None:
    for sample in (A.SAMPLE_SAFETY_CONFIG, copy.deepcopy(A.SAMPLE_SAFETY_CONFIG),
                   json.loads(json.dumps(A.SAMPLE_SAFETY_CONFIG))):
        sub = tmp_path / f"s{len(list(tmp_path.iterdir()))}"
        sub.mkdir()
        cfgs = make_cfgs(sub, safety=sample)
        with pytest.raises(A.DemoError, match="never the fixture's SAMPLE safety config"):
            A.new_engine(cfgs, SevenStateModel(), sub, features=features, vad=vad)
        with pytest.raises(A.DemoError, match="never the fixture's SAMPLE safety config"):
            A.preflight_engine(cfgs, sub)
    assert A.is_sample_safety_config(A.SAMPLE_SAFETY_CONFIG) and not A.is_sample_safety_config(safety_cfg())


class EngineRun:
    """Patches the demo's inputs so the run script's engine path runs on synthetic data."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, safety: dict[str, Any] | None = None) -> None:
        self.cfgs = make_cfgs(tmp_path, safety)
        self.safety_seen: list[Any] = []
        self.loaded: list[Path] = []
        real = A.engine_from_configs

        def recording(model_cfg: Any, data_cfg: Any, safety_cfg: Any, streaming_cfg: Any, model: Any,
                      **kw: Any) -> Any:
            self.safety_seen.append(safety_cfg)
            kw["vad"] = vad
            kw["features"] = kw.get("features") or features
            return real(model_cfg, data_cfg, safety_cfg, streaming_cfg, model, **kw)

        def load(checkpoint_dir: Path, cfgs: Any) -> LoadedCheckpoint:
            self.loaded.append(Path(checkpoint_dir))
            return LoadedCheckpoint(SevenStateModel(), "test_run/seed_0 best epoch 1 sha256:000000000000", 1,
                                    "000000000000")

        monkeypatch.setattr(A, "read_configs", lambda d: copy.deepcopy(self.cfgs))
        monkeypatch.setattr(A, "engine_from_configs", recording)
        monkeypatch.setattr(A, "load_checkpoint_model", load)
        monkeypatch.setattr(A, "read_borrower_audio", lambda p, sr, ch: (AUDIO.copy(), None))
        self.ckpt = tmp_path / "checkpoints" / "test_run" / "seed_0"
        self.ckpt.mkdir(parents=True)
        (self.ckpt / "best.pt").write_bytes(b"")  # EMPTY stand-in (the loader is replaced above)
        self.tmp = tmp_path

    def args(self, *extra: str) -> Any:
        return S.parse_args(["--source", "engine", "--audio", str(self.tmp / "clip_a.wav"), "--checkpoint",
                             str(self.ckpt), "--no-realtime", "--metadata", str(self.tmp / "absent.csv"), *extra])


def test_run_script_engine_path_uses_configs_safety_yaml_never_the_sample(monkeypatch: pytest.MonkeyPatch,
                                                                         tmp_path: Path) -> None:
    run = EngineRun(monkeypatch, tmp_path)
    sess, header = S.build_session(run.args(), tmp_path)
    sess.start()
    sess.join(60)
    st = sess.status()
    assert st["finished"] and st["error"] is None and not st["sample"]
    ups = sess.updates()
    assert len(ups) == 16 and all(u["source"] == "engine" for u in ups)
    # every engine (preflight + the clip) got the safety config the demo read from configs/, never the sample
    assert len(run.safety_seen) == 2
    for s in run.safety_seen:
        assert s == run.cfgs["safety"] and s is not A.SAMPLE_SAFETY_CONFIG and not A.is_sample_safety_config(s)
    # diagnostics are on by default in the demo: the fields are filled
    assert all(isinstance(u["stage_timings_ms"], dict) and isinstance(u["baseline_warmup_done"], bool) for u in ups)

    # --no-diagnostics: the same safety fields, the diagnostics fields null
    run2 = EngineRun(monkeypatch, tmp_path / "second")
    sess2, _ = S.build_session(run2.args("--no-diagnostics"), tmp_path)
    sess2.start()
    sess2.join(60)
    ups2 = sess2.updates()
    assert all(u[k] is None for u in ups2 for k in DIAG_KEYS)
    keep = ("t_s", "scored", "failure", "fsm_state", "fsm_previous_state", "action", "distress_alert",
            "safe_branch", "safe_branch_reasons", "fsm_reason_codes", "smoothed", "state_probs")
    assert [[u[k] for k in keep] for u in ups] == [[u[k] for k in keep] for u in ups2]


def test_engine_scene_reuses_the_loaded_checkpoint_on_its_own_files_and_configs_safety_yaml(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """D3: an "engine" scene of demo/scenes.json runs NEW engines (configs/safety.yaml, never the
    sample config) on its audio files with the checkpoint the server already loaded."""
    import http.client
    import threading

    run = EngineRun(monkeypatch, tmp_path)
    sess, _ = S.build_session(run.args(), tmp_path)
    assert sess.engine_factory is not None and len(run.loaded) == 1
    aud = tmp_path / "local_audio"
    aud.mkdir()
    for f in ("a.wav", "b.wav"):
        (aud / f).write_bytes(b"")  # EMPTY stand-ins: read_borrower_audio is replaced (synthetic audio)
    scenes = tmp_path / "scenes.json"
    scenes.write_text(json.dumps({"format": "vaani-demo-scenes-v1", "audio_root": str(aud), "scenes": [
        {"id": "eng-pair", "title": "pair", "source": "engine", "pair": True, "audio": ["a.wav", "b.wav"]}]}),
        encoding="utf-8")
    srv = S.make_server(0, sess, tmp_path / "web", scenes)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        def get(path: str) -> tuple[int, bytes]:
            c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=60)
            c.request("GET", path)
            r = c.getresponse()
            body = r.read()
            c.close()
            return r.status, body

        listed = json.loads(get("/scenes")[1])["scenes"]
        sent = " ".join(str(v) for s in listed for v in s.values())  # parsed values (JSON escapes backslashes)
        assert listed[0]["playable"] and str(aud) not in sent and aud.name not in sent
        st = json.loads(get("/status?scene=eng-pair")[1])
        assert st["mode"] == "engine" and not st["sample"] and [c["clip"] for c in st["clips"]] == ["a", "b"]
        code, body = get("/events?scene=eng-pair")
        lines = body.decode("utf-8").splitlines()
        ups = [json.loads(lines[i + 1][6:]) for i, line in enumerate(lines) if line == "event: update"]
        assert code == 200 and len(ups) == 32 and {u["clip"] for u in ups} == {"a", "b"}
        assert all(u["source"] == "engine" and u["checkpoint_id"] == "test_run/seed_0 best epoch 1 sha256:000000000000"
                   for u in ups)
    finally:
        for s in srv.all_sessions():
            s.stop()
        srv.shutdown()
        srv.server_close()
    assert len(run.loaded) == 1, "the checkpoint is loaded once, by the server's own session"
    assert len(run.safety_seen) == 3  # preflight + two scene engines (the server's own session never started)
    for s in run.safety_seen:
        assert s == run.cfgs["safety"] and not A.is_sample_safety_config(s)


def test_run_script_engine_path_refuses_a_sample_safety_config_before_loading_a_model(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    run = EngineRun(monkeypatch, tmp_path, safety=copy.deepcopy(A.SAMPLE_SAFETY_CONFIG))
    with pytest.raises(A.DemoError, match="never the fixture's SAMPLE safety config"):
        S.build_session(run.args(), tmp_path)
    assert run.loaded == [] and run.safety_seen == []  # stopped before any engine or model


def _references(path: Path, name: str) -> list[tuple[str, int]]:
    """(enclosing top-level function or '<module>', line) of every use of ``name``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[tuple[str, int]] = []
    for top in tree.body:
        owner = top.name if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else "<module>"
        for n in ast.walk(top):
            if (isinstance(n, ast.Name) and n.id == name) or (isinstance(n, ast.Attribute) and n.attr == name):
                out.append((owner, n.lineno))
    return out


def test_sample_safety_config_is_used_only_by_the_fixture_source() -> None:
    """Source check: only the fixture (and the refusal check) can touch the SAMPLE config."""
    assert _references(DEMO_DIR / "server.py", "SAMPLE_SAFETY_CONFIG") == []
    assert _references(ROOT / "scripts" / "run_demo.py", "SAMPLE_SAFETY_CONFIG") == []
    owners = {o for o, _ in _references(DEMO_DIR / "adapter.py", "SAMPLE_SAFETY_CONFIG")}
    assert owners <= {"<module>", "fixture_updates", "is_sample_safety_config"}, owners
    assert "fixture_updates" in owners
    # the engine-path functions never reference it (directly)
    for fn in ("new_engine", "preflight_engine", "run_engine_clip", "load_checkpoint_model", "update_to_dict",
               "file_source", "read_borrower_audio"):
        assert fn not in owners
    # the module-level uses are only its definition and the SAMPLE feature list
    tree = ast.parse((DEMO_DIR / "adapter.py").read_text(encoding="utf-8"))
    module_targets = set()
    for top in tree.body:
        if isinstance(top, (ast.Assign, ast.AnnAssign)) and any(
                isinstance(n, ast.Name) and n.id == "SAMPLE_SAFETY_CONFIG" for n in ast.walk(top)):
            targets = top.targets if isinstance(top, ast.Assign) else [top.target]
            module_targets |= {t.id for t in targets if isinstance(t, ast.Name)}
    assert module_targets <= {"SAMPLE_SAFETY_CONFIG", "_SAMPLE_FEATURES"}, module_targets


# ============================================================================ safety layer untouched (keep last)
def test_zz_safety_layer_files_are_unchanged_by_this_test_run() -> None:
    assert _safety_hashes() == SAFETY_BEFORE
