"""Tests for src/vaani/audio/telephony.py and scripts/simulate_telephony.py.

Synthetic sine / noise signals only. Config values here are TEST FIXTURES, not proposals
for configs/telephony.yaml. Codec tests are skipped if ffmpeg (or an encoder) is missing.
"""

from __future__ import annotations

import copy
import importlib.util
import logging
import math
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import yaml

import vaani.audio.telephony as tel
from vaani.audio.telephony import (
    TelephonyConfig,
    TelephonyConfigError,
    TelephonyError,
    TelephonySimulator,
    add_noise_at_snr,
    band_limit,
    bandpass_sos,
    clip_rng,
    codec_roundtrip,
    make_noise,
    resample,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
FFMPEG: str | None = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not on PATH")


def has_encoder(name: str) -> bool:
    return FFMPEG is not None and name in tel.available_encoders(FFMPEG)


def make_cfg(**overrides: Any) -> TelephonyConfig:
    base: dict[str, Any] = dict(
        seed=123, input_hz=16000, telephony_hz=8000, output_hz=16000, low_hz=300, high_hz=3400,
        filter_type="butterworth", filter_order=4, tool="ffmpeg", codec_choices=("g711_mulaw",),
        fallback="g711_mulaw", amr_nb_bitrate=12200, noise_enabled=False, snr_db_min=None,
        snr_db_max=None, noise_source=None,
    )
    base.update(overrides)
    return TelephonyConfig(**base)


def tone(freq: float, fs: int, seconds: float = 1.0, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(fs * seconds)) / fs
    return amp * np.sin(2 * np.pi * freq * t)


def gain_db(y: np.ndarray, x: np.ndarray) -> float:
    """Power gain over the middle half (avoids filter edge effects)."""
    a, b = len(x) // 4, 3 * len(x) // 4
    return 10 * math.log10(np.mean(y[a:b] ** 2) / np.mean(x[a:b] ** 2))


def fraction_outside(y: np.ndarray, fs: int, lo: float, hi: float) -> float:
    power = np.abs(np.fft.rfft(y)) ** 2
    freqs = np.fft.rfftfreq(y.size, 1 / fs)
    return float(power[(freqs < lo) | (freqs > hi)].sum() / power.sum())


# --- band-limit (no ffmpeg needed) -------------------------------------------------------


@pytest.mark.parametrize(("freq", "expect_pass"), [(100, False), (1000, True), (2000, True), (3800, False)])
def test_band_limit_on_sines(freq: float, expect_pass: bool) -> None:
    sos = bandpass_sos(300, 3400, 8000, order=4)
    x = tone(freq, 8000)
    g = gain_db(band_limit(x, sos), x)
    if expect_pass:
        assert g > -0.5, f"{freq} Hz should pass, gain {g:.1f} dB"
    else:
        assert g < -40.0, f"{freq} Hz should be removed, gain {g:.1f} dB"


def test_band_limit_on_white_noise() -> None:
    x = np.random.default_rng(0).standard_normal(16000)
    y = band_limit(x, bandpass_sos(300, 3400, 8000, order=4))
    assert fraction_outside(y, 8000, 200, 3600) < 1e-3


def test_resample_lengths_and_antialias() -> None:
    x = tone(6000, 16000)  # above the 4 kHz Nyquist of 8 kHz: must be removed, not aliased
    y = resample(x, 16000, 8000)
    assert y.size == 8000
    assert np.mean(y**2) < 1e-3 * np.mean(x**2)
    assert resample(y, 8000, 16000).size == 16000


# --- noise ---------------------------------------------------------------------------


@pytest.mark.parametrize("snr", [-5.0, 0.0, 10.0, 25.0])
def test_noise_is_added_at_exact_snr(snr: float) -> None:
    x = tone(1000, 8000)
    noise = make_noise(x.size, "white", np.random.default_rng(1))
    y, added = add_noise_at_snr(x, noise, snr)
    measured = 10 * math.log10(np.mean(x**2) / np.mean((y - x) ** 2))
    assert added and measured == pytest.approx(snr, abs=1e-9)


def test_silent_clip_gets_no_noise() -> None:
    y, added = add_noise_at_snr(np.zeros(100), np.ones(100), 10.0)
    assert not added and not y.any()


def test_pink_noise_has_more_low_frequency_power() -> None:
    n = make_noise(1 << 14, "pink", np.random.default_rng(2))
    p = np.abs(np.fft.rfft(n)) ** 2
    assert p[1:100].mean() > 10 * p[-100:].mean()
    assert n.std() == pytest.approx(1.0)


def test_clip_rng_is_stable_and_clip_specific() -> None:
    a = clip_rng(5, "spk1/clip.wav").standard_normal(3)
    np.testing.assert_array_equal(a, clip_rng(5, "spk1/clip.wav").standard_normal(3))
    assert not np.array_equal(a, clip_rng(5, "spk1/other.wav").standard_normal(3))
    assert not np.array_equal(a, clip_rng(6, "spk1/clip.wav").standard_normal(3))


# --- codec round trip (ffmpeg) ----------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize("codec", ["g711_mulaw", "g711_alaw"])
def test_g711_roundtrip_is_close_and_same_length(codec: str) -> None:
    x = tone(1000, 8000)
    y = codec_roundtrip(x, codec, 8000, FFMPEG)  # type: ignore[arg-type]
    assert y.size == x.size
    snr = 10 * math.log10(np.mean(x**2) / np.mean((x - y) ** 2))
    assert snr > 25.0  # G.711 is ~8-bit companded: close but not identical
    assert not np.array_equal(x, y)


@needs_ffmpeg
def test_amr_nb_roundtrip_same_length() -> None:
    if not has_encoder("libopencore_amrnb"):
        pytest.skip("this ffmpeg has no AMR-NB encoder")
    x = tone(1000, 8000, seconds=0.73)  # not a whole number of 20 ms frames
    assert codec_roundtrip(x, "amr_nb", 8000, FFMPEG, 12200).size == x.size  # type: ignore[arg-type]


# --- full chain ------------------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize(
    ("codec", "max_outside"), [("g711_mulaw", 1e-3), ("g711_alaw", 1e-3), ("amr_nb", 1e-2)]
)
def test_full_chain_output_is_band_limited(codec: str, max_outside: float) -> None:
    """Synthetic white noise + sines in, phone-band audio out (16 kHz, same duration)."""
    if not has_encoder(tel.FFMPEG_ENCODER[codec]):
        pytest.skip(f"no {codec} encoder")
    rng = np.random.default_rng(0)
    x = 0.1 * rng.standard_normal(32000) + tone(100, 16000, 2.0, 0.2) + tone(6000, 16000, 2.0, 0.2)
    res = TelephonySimulator(make_cfg(codec_choices=(codec,))).simulate(x, 16000, "clip")
    assert res.sample_rate == 16000 and res.audio.size == x.size
    assert fraction_outside(res.audio, 16000, 200, 3600) < max_outside  # AMR adds small codec artefacts
    assert res.codec_used == codec


@needs_ffmpeg
def test_full_chain_with_noise_stays_band_limited_and_is_deterministic() -> None:
    cfg = make_cfg(noise_enabled=True, snr_db_min=5.0, snr_db_max=20.0, noise_source="white",
                   codec_choices=("g711_mulaw", "g711_alaw"))
    x = tone(1000, 16000)
    sim = TelephonySimulator(cfg)
    a, b = sim.simulate(x, 16000, "spk/a.wav"), sim.simulate(x, 16000, "spk/a.wav")
    np.testing.assert_array_equal(a.audio, b.audio)
    assert (a.codec_requested, a.snr_db) == (b.codec_requested, b.snr_db)
    assert a.snr_db is not None and 5.0 <= a.snr_db <= 20.0
    assert fraction_outside(a.audio, 16000, 200, 3600) < 1e-3
    c = sim.simulate(x, 16000, "spk/c.wav")
    assert not np.array_equal(a.audio, c.audio)


@needs_ffmpeg
def test_other_input_rates_are_accepted() -> None:
    res = TelephonySimulator(make_cfg()).simulate(tone(1000, 44100), 44100, "x")
    assert res.sample_rate == 16000 and res.audio.size == 16000


@needs_ffmpeg
def test_amr_fallback_to_g711_is_logged(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    sim = TelephonySimulator(make_cfg(codec_choices=("amr_nb",), fallback="g711_alaw"))
    monkeypatch.setattr(sim, "_encoders", lambda: frozenset({"pcm_mulaw", "pcm_alaw"}))
    with caplog.at_level(logging.WARNING, logger="vaani.audio.telephony"):
        res = sim.simulate(tone(1000, 16000), 16000, "x")
        sim.simulate(tone(1000, 16000), 16000, "y")
    assert (res.codec_requested, res.codec_used) == ("amr_nb", "g711_alaw")
    assert sum("libopencore_amrnb" in r.getMessage() for r in caplog.records) == 1  # warned once


@needs_ffmpeg
@pytest.mark.parametrize("bad", [np.zeros((2, 100)), np.array([]), np.array([0.1, np.nan])])
def test_invalid_audio_raises(bad: np.ndarray) -> None:
    with pytest.raises(TelephonyError):
        TelephonySimulator(make_cfg()).simulate(bad, 16000, "x")


# --- config -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"low_hz": 3400, "high_hz": 300},
        {"high_hz": 4000},  # at Nyquist of 8 kHz
        {"tool": "sox"},
        {"codec_choices": ()},
        {"codec_choices": ("gsm",)},
        {"codec_choices": ("amr_nb",), "amr_nb_bitrate": 12000},
        {"fallback": "amr_nb"},
        {"filter_type": "cheby1"},
        {"filter_order": 0},
        {"seed": 1.5},
        {"noise_enabled": True, "snr_db_min": 20.0, "snr_db_max": 5.0, "noise_source": "white"},
        {"noise_enabled": True, "snr_db_min": 5.0, "snr_db_max": 20.0, "noise_source": "babble"},
    ],
)
def test_invalid_config_refuses(overrides: dict[str, Any]) -> None:
    with pytest.raises(TelephonyConfigError):
        make_cfg(**overrides)


def _live_cfg() -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / "configs" / "telephony.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", [
    ("seed",), ("sample_rates", "input_hz"), ("sample_rates", "telephony_hz"), ("sample_rates", "output_hz"),
    ("bandpass", "low_hz"), ("bandpass", "high_hz"), ("bandpass", "filter_type"), ("bandpass", "filter_order"),
    ("codec", "tool"), ("codec", "choices"), ("codec", "fallback"), ("noise", "enabled"),
])
def test_live_config_copy_refuses_null(path: tuple[str, ...]) -> None:
    """Null-refusal tested on an IN-MEMORY copy of the real telephony.yaml (the file is not touched)."""
    raw = copy.deepcopy(_live_cfg())
    node = raw
    for k in path[:-1]:
        node = node[k]
    assert path[-1] in node
    node[path[-1]] = None
    with pytest.raises(TelephonyConfigError, match=rf"{'.'.join(path)} is null"):
        TelephonyConfig.from_dict(raw)


def test_live_config_loads_and_equals_the_file() -> None:
    raw = _live_cfg()
    r, b, c, n = raw["sample_rates"], raw["bandpass"], raw["codec"], raw["noise"]
    assert TelephonyConfig.from_dict(raw) == TelephonyConfig(
        seed=raw["seed"], input_hz=r["input_hz"], telephony_hz=r["telephony_hz"], output_hz=r["output_hz"],
        low_hz=b["low_hz"], high_hz=b["high_hz"], filter_type=b["filter_type"], filter_order=b["filter_order"],
        tool=c["tool"], codec_choices=tuple(c["choices"]), fallback=c["fallback"],
        amr_nb_bitrate=c["amr_nb_bitrate"], noise_enabled=n["enabled"], snr_db_min=n["snr_db_min"],
        snr_db_max=n["snr_db_max"], noise_source=n["source"],
    )


# --- script ---------------------------------------------------------------------------


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("simulate_telephony", REPO_ROOT / "scripts" / "simulate_telephony.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["simulate_telephony"] = module
    spec.loader.exec_module(module)
    return module


script = _load_script()


def test_script_refuses_output_outside_data(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        script.resolve_output_dir(tmp_path / "out", REPO_ROOT, allow_outside_data=False)
    with pytest.raises(SystemExit):
        script.resolve_output_dir(Path("results/audio"), REPO_ROOT, allow_outside_data=False)
    assert script.resolve_output_dir(Path("data/simulated/x"), REPO_ROOT, False) == (REPO_ROOT / "data/simulated/x").resolve()


@needs_ffmpeg
def test_script_run_with_fake_io(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    for rel in ("spk1/a.wav", "spk2/b.wav", "spk2/stereo.wav"):
        (in_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (in_dir / rel).write_bytes(b"")
    out_dir = tmp_path / "out"
    written: dict[str, int] = {}

    def fake_read(path: Path) -> tuple[np.ndarray, int]:
        if path.name == "stereo.wav":
            return np.zeros((16000, 2)), 16000
        return tone(1000, 16000), 16000

    def fake_write(path: Path, audio: np.ndarray, sr: int) -> None:
        written[path.relative_to(out_dir).as_posix()] = audio.size
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")

    sim = TelephonySimulator(make_cfg())
    inputs = script.list_inputs(in_dir, "*.wav", None)
    rows = script.run(sim, inputs, in_dir, out_dir, overwrite=False, channel=None, read_fn=fake_read, write_fn=fake_write)
    assert {r.clip_id: r.status for r in rows} == {
        "spk1/a.wav": "done", "spk2/b.wav": "done", "spk2/stereo.wav": "skipped_multichannel",
    }
    assert written == {"spk1/a.wav": 16000, "spk2/b.wav": 16000}
    again = script.run(sim, inputs, in_dir, out_dir, overwrite=False, channel=None, read_fn=fake_read, write_fn=fake_write)
    assert [r.status for r in again if r.clip_id != "spk2/stereo.wav"] == ["skipped_existing"] * 2
    manifest = script.write_manifest(rows, out_dir).read_text(encoding="utf-8").splitlines()
    assert manifest[0].split(",") == list(script.MANIFEST_FIELDS) and len(manifest) == 4
