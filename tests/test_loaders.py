"""CREMA-D / RAVDESS loaders (P1.1). Fake names and a temporary tree of tiny synthetic WAVs only.

Never reads data/raw/. Codes checked here are the ones in the official documentation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import soundfile
import yaml

from vaani.data.loaders import (
    COLUMNS,
    LoaderError,
    NameFormatError,
    _read_demographics,
    combine,
    load_cremad,
    load_from_config,
    load_mono_resampled,
    load_ravdess,
    parse_cremad_name,
    parse_ravdess_name,
    target_sample_rate,
)

ROOT = Path(__file__).resolve().parents[1]
FAULTY = ("1076_MTI_SAD_XX", "1076_MTI_NEU_XX", "1064_TIE_SAD_XX", "1064_IEO_DIS_MD")


# ============================================================================ name parsing
@pytest.mark.parametrize("stem, expected", [
    ("1001_DFA_ANG_XX", dict(speaker_id="cremad:1001", sentence_id="cremad:DFA", source_label="cremad:ANG",
                             source_label_code="ANG", source_label_text="Anger", intensity="Unspecified")),
    ("1091_IEO_HAP_HI", dict(speaker_id="cremad:1091", sentence_id="cremad:IEO", source_label="cremad:HAP",
                             source_label_code="HAP", source_label_text="Happy/Joy", intensity="High")),
    ("1050_WSI_FEA_LO", dict(speaker_id="cremad:1050", sentence_id="cremad:WSI", source_label="cremad:FEA",
                             source_label_code="FEA", source_label_text="Fear", intensity="Low")),
])
def test_parse_cremad_names(stem: str, expected: dict[str, Any]) -> None:
    meta = parse_cremad_name(stem)
    assert meta["clip_id"] == f"cremad:{stem}"
    assert {k: meta[k] for k in expected} == expected
    assert meta["repetition"] is None and meta["modality"] is None and meta["vocal_channel"] is None


def test_parse_cremad_every_documented_code() -> None:
    # 6 emotions (README order: ANG DIS FEA HAP NEU SAD), 4 levels, 12 sentences
    texts = [parse_cremad_name(f"1001_DFA_{e}_XX")["source_label_text"] for e in ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")]
    assert texts == ["Anger", "Disgust", "Fear", "Happy/Joy", "Neutral", "Sad"]
    levels = [parse_cremad_name(f"1001_DFA_ANG_{lv}")["intensity"] for lv in ("LO", "MD", "HI", "XX")]
    assert levels == ["Low", "Medium", "High", "Unspecified"]
    for s in ("IEO", "TIE", "IOM", "IWW", "TAI", "MTI", "IWL", "ITH", "DFA", "ITS", "TSI", "WSI"):
        assert parse_cremad_name(f"1001_{s}_NEU_XX")["sentence_id"] == f"cremad:{s}"


@pytest.mark.parametrize("stem, expected", [
    # doc example fields with modality 03: fearful (06), normal (01), "dogs" (02), rep 1, actor 12 -> female
    ("03-01-06-01-02-01-12", dict(source_label_text="fearful", intensity="normal", sentence_id="ravdess:dogs",
                                  repetition=1, speaker_id="ravdess:12", gender="female")),
    ("03-01-05-02-01-02-07", dict(source_label_text="angry", intensity="strong", sentence_id="ravdess:kids",
                                  repetition=2, speaker_id="ravdess:07", gender="male")),
    ("03-01-01-01-01-01-01", dict(source_label_text="neutral", intensity="normal", sentence_id="ravdess:kids",
                                  repetition=1, speaker_id="ravdess:01", gender="male")),
])
def test_parse_ravdess_names(stem: str, expected: dict[str, Any]) -> None:
    meta = parse_ravdess_name(stem)
    assert meta["clip_id"] == f"ravdess:{stem}"
    assert {k: meta[k] for k in expected} == expected
    assert (meta["modality"], meta["vocal_channel"]) == ("audio-only", "speech")
    assert meta["source_label"] == f"ravdess:{stem.split('-')[2]}"


def test_parse_ravdess_every_documented_emotion() -> None:
    texts = [parse_ravdess_name(f"03-01-0{e}-01-01-01-01")["source_label_text"] for e in range(1, 9)]
    assert texts == ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
    assert parse_ravdess_name("02-01-06-01-02-01-12")["modality"] == "video-only"
    assert parse_ravdess_name("01-02-03-01-01-01-24")["vocal_channel"] == "song"


@pytest.mark.parametrize("stem", ["1001_DFA_ANG", "101_DFA_ANG_XX", "1001_XYZ_ANG_XX", "1001_DFA_ANX_XX",
                                  "1001_DFA_ANG_ZZ", "1001-DFA-ANG-XX", "1001_dfa_ang_xx"])
def test_cremad_undocumented_names_raise(stem: str) -> None:
    with pytest.raises(NameFormatError):
        parse_cremad_name(stem)


@pytest.mark.parametrize("stem", ["03-01-09-01-01-01-01", "04-01-01-01-01-01-01", "03-03-01-01-01-01-01",
                                  "03-01-01-03-01-01-01", "03-01-01-01-03-01-01", "03-01-01-01-01-03-01",
                                  "03-01-01-01-01-01-25", "03-01-01-01-01-01-00", "3-1-1-1-1-1-1",
                                  "03-01-01-01-01-01"])
def test_ravdess_undocumented_names_raise(stem: str) -> None:
    with pytest.raises(NameFormatError):
        parse_ravdess_name(stem)


# ============================================================================ fake trees
def _wav(path: Path, seconds: float, sr: int, channels: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, int(round(seconds * sr)))
    data = np.zeros((n, channels), dtype=np.float32)
    soundfile.write(str(path), data, sr, subtype="PCM_16")


DEMOGRAPHICS = (
    '"ActorID","Age","Sex","Race","Ethnicity"\n'
    '1001,51,"Male","Caucasian","Not Hispanic"\n'
    '1002,21,"Female","Asian","Hispanic"\n'
    '1064,30,"Female","African American","Not Hispanic"\n'
    '1076,40,"Male","Unknown","Not Hispanic"\n'
)


def cremad_tree(tmp: Path) -> Path:
    root = tmp / "cremad"
    wav = root / "AudioWAV"
    _wav(wav / "1001_DFA_ANG_XX.wav", 1.0, 16000)
    _wav(wav / "1001_IEO_HAP_HI.wav", 1.5, 16000)
    _wav(wav / "1002_TSI_NEU_XX.wav", 0.8, 16000)
    _wav(wav / "1099_ITS_SAD_LO.wav", 1.2, 16000)   # actor 1099 is missing from the demographics file
    _wav(wav / "1076_MTI_SAD_XX.wav", 0.01, 16000)  # README faulty / unusual files
    _wav(wav / "1076_MTI_NEU_XX.wav", 1.0, 16000)
    _wav(wav / "1064_TIE_SAD_XX.wav", 1.0, 16000)
    _wav(wav / "1064_IEO_DIS_MD.wav", 3.0, 16000)
    (wav / "1002_IWW_FEA_MD.wav").write_bytes(b"not a wav header")  # unreadable header
    (wav / "1002_IWW_FEA_MD.mp3").write_bytes(b"\x00")               # not WAV -> rejected
    (wav / "notes.txt").write_text("ignored", encoding="utf-8")       # not media -> ignored
    (root / "VideoDemographics.csv").write_text(DEMOGRAPHICS, encoding="utf-8")
    return root


def ravdess_tree(tmp: Path) -> Path:
    root = tmp / "ravdess"
    _wav(root / "Actor_12" / "03-01-06-01-02-01-12.wav", 1.0, 48000)
    _wav(root / "Actor_07" / "03-01-05-02-01-02-07.wav", 1.2, 48000, channels=2)
    _wav(root / "Actor_01" / "03-01-01-01-01-01-01.wav", 0.9, 48000)
    _wav(root / "Actor_03" / "03-01-01-02-01-01-03.wav", 1.0, 48000)  # neutral + strong: documented as non-existent
    _wav(root / "Actor_05" / "03-02-03-01-01-01-05.wav", 1.0, 48000)  # song -> rejected
    (root / "Actor_12" / "02-01-06-01-02-01-12.mp4").write_bytes(b"\x00")  # video-only -> rejected
    return root


def _everything_text(res: Any) -> str:
    return res.rows.to_csv() + repr(res.summary) + repr(res.errors) + repr(res.rejected)


# ============================================================================ CREMA-D tree
def test_cremad_tree(tmp_path: Path) -> None:
    root = cremad_tree(tmp_path)
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    res = load_cremad(root, "AudioWAV", "VideoDemographics.csv", documented={"clips": 7442, "actors": 91})
    rows = res.rows.set_index("clip_id")
    assert tuple(res.rows.columns) == COLUMNS
    assert len(rows) == 8
    r = rows.loc["cremad:1001_DFA_ANG_XX"]
    assert (r["path"], r["dataset"], r["speaker_id"], r["gender"], r["age"], r["sentence_id"]) == (
        "AudioWAV/1001_DFA_ANG_XX.wav", "crema_d", "cremad:1001", "male", 51, "cremad:DFA")
    assert (r["duration_s"], r["sample_rate_hz"], r["num_channels"]) == (1.0, 16000, 1)
    assert r["language"] is None and pd.isna(r["repetition"]) and r["flags"] == ()
    assert rows.loc["cremad:1002_TSI_NEU_XX", "gender"] == "female"
    # missing demographics row -> null, counted
    assert pd.isna(rows.loc["cremad:1099_ITS_SAD_LO", "gender"]) and pd.isna(rows.loc["cremad:1099_ITS_SAD_LO", "age"])
    assert res.summary["actors_missing_demographics"] == ["cremad:1099"]
    # unreadable header -> errors (never dropped silently); mp3 -> rejected; txt ignored
    assert [(e.file, e.reason) for e in res.errors] == [
        ("AudioWAV/1002_IWW_FEA_MD.wav", "unreadable header (LibsndfileError)")]
    assert [e.file for e in res.rejected] == ["AudioWAV/1002_IWW_FEA_MD.mp3"]
    # documented vs observed reported, not raised
    assert res.summary["count_mismatches"]["clips"] == {"observed": 8, "documented": 7442}
    assert res.summary["sample_rates_hz"] == {16000: 8}
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before  # nothing written


def test_cremad_faulty_files_flagged_with_duration(tmp_path: Path) -> None:
    res = load_cremad(cremad_tree(tmp_path), "AudioWAV", "VideoDemographics.csv")
    flagged = {f["clip_id"]: f for f in res.summary["flagged"]}
    assert set(flagged) == {f"cremad:{s}" for s in FAULTY}
    assert all(any(x.startswith("readme_note:") for x in f["flags"]) for f in flagged.values())
    assert flagged["cremad:1076_MTI_SAD_XX"]["duration_s"] == pytest.approx(0.01)
    assert flagged["cremad:1064_IEO_DIS_MD"]["duration_s"] == pytest.approx(3.0)
    assert len(res.rows) == 8  # flagged, not dropped


def test_duration_bounds_flag_only(tmp_path: Path) -> None:
    res = load_cremad(cremad_tree(tmp_path), "AudioWAV", "VideoDemographics.csv", duration_bounds=(0.5, 2.0))
    flags = dict(zip(res.rows["clip_id"], res.rows["flags"]))
    assert "duration_below_min" in flags["cremad:1076_MTI_SAD_XX"]   # 0.01 s < 0.5 s
    assert "duration_above_max" in flags["cremad:1064_IEO_DIS_MD"]   # 3.0 s > 2.0 s
    assert flags["cremad:1001_IEO_HAP_HI"] == ()                     # 1.5 s inside
    assert res.summary["duration_bounds_set"] is True
    with pytest.raises(LoaderError):
        load_cremad(cremad_tree(tmp_path / "b"), "AudioWAV", "VideoDemographics.csv", duration_bounds=(2.0, 1.0))


def test_race_and_ethnicity_never_appear(tmp_path: Path) -> None:
    root = cremad_tree(tmp_path)
    assert list(_read_demographics(root / "VideoDemographics.csv").columns) == ["Age", "Sex"]
    res = load_cremad(root, "AudioWAV", "VideoDemographics.csv")
    text = _everything_text(res).lower()
    for word in ("race", "ethnicity", "caucasian", "asian", "african american", "hispanic"):
        assert word not in text
    assert not {"race", "ethnicity", "Race", "Ethnicity"} & set(res.rows.columns)


def test_unexpected_name_strict_raises_and_lenient_reports(tmp_path: Path) -> None:
    root = cremad_tree(tmp_path)
    _wav(root / "AudioWAV" / "1001_DFA_XYZ_XX.wav", 1.0, 16000)
    with pytest.raises(NameFormatError):
        load_cremad(root, "AudioWAV", "VideoDemographics.csv")
    res = load_cremad(root, "AudioWAV", "VideoDemographics.csv", strict=False)
    assert "AudioWAV/1001_DFA_XYZ_XX.wav" in [e.file for e in res.errors]
    assert len(res.rows) == 8


def test_no_absolute_paths_anywhere(tmp_path: Path) -> None:
    for res in (load_cremad(cremad_tree(tmp_path), "AudioWAV", "VideoDemographics.csv"),
                load_ravdess(ravdess_tree(tmp_path))):
        text = _everything_text(res)
        assert str(tmp_path) not in text and tmp_path.as_posix() not in text
        assert all(not Path(p).is_absolute() and ":" not in p for p in res.rows["path"])


# ============================================================================ RAVDESS tree
def test_ravdess_tree(tmp_path: Path) -> None:
    res = load_ravdess(ravdess_tree(tmp_path), documented={"clips": 1440, "actors": 24})
    rows = res.rows.set_index("clip_id")
    assert sorted(rows.index) == ["ravdess:03-01-01-01-01-01-01", "ravdess:03-01-05-02-01-02-07",
                                  "ravdess:03-01-06-01-02-01-12"]
    r = rows.loc["ravdess:03-01-05-02-01-02-07"]
    assert (r["path"], r["gender"], r["age"], r["repetition"], r["intensity"], r["num_channels"]) == (
        "Actor_07/03-01-05-02-01-02-07.wav", "male", pd.NA, 2, "strong", 2)
    assert r["sample_rate_hz"] == 48000 and r["duration_s"] == pytest.approx(1.2)
    assert set(rows["modality"]) == {"audio-only"} and set(rows["vocal_channel"]) == {"speech"}
    assert res.summary["count_mismatches"]["actors"] == {"observed": 3, "documented": 24}


def test_ravdess_video_and_song_rejected_neutral_strong_is_error(tmp_path: Path) -> None:
    res = load_ravdess(ravdess_tree(tmp_path))
    rejected = {e.file: e.reason for e in res.rejected}
    assert rejected == {"Actor_05/03-02-03-01-01-01-05.wav": "vocal channel song (only speech is loaded)",
                        "Actor_12/02-01-06-01-02-01-12.mp4": "modality video-only (only audio-only is loaded)"}
    assert [(e.file, e.reason) for e in res.errors] == [
        ("Actor_03/03-01-01-02-01-01-03.wav", "neutral with strong intensity: documented as non-existent")]
    assert not res.rows["clip_id"].isin(["ravdess:03-02-03-01-01-01-05", "ravdess:03-01-01-02-01-01-03"]).any()


def test_duplicate_clip_id_raises(tmp_path: Path) -> None:
    root = ravdess_tree(tmp_path)
    _wav(root / "copy" / "03-01-06-01-02-01-12.wav", 1.0, 48000)  # same stem in another folder
    with pytest.raises(LoaderError, match="duplicate clip ids"):
        load_ravdess(root)


def test_cross_dataset_ids_never_collide(tmp_path: Path) -> None:
    c = load_cremad(cremad_tree(tmp_path), "AudioWAV", "VideoDemographics.csv")
    r = load_ravdess(ravdess_tree(tmp_path))
    df = combine([c, r])
    assert df["clip_id"].is_unique
    for col in ("clip_id", "speaker_id", "sentence_id", "source_label"):
        prefixes = df.groupby("dataset")[col].apply(lambda s: {v.split(":")[0] for v in s})
        assert prefixes.to_dict() == {"crema_d": {"cremad"}, "ravdess": {"ravdess"}}
    assert not set(c.rows["speaker_id"]) & set(r.rows["speaker_id"])
    with pytest.raises(LoaderError):
        combine([r, r])


# ============================================================================ config
def test_load_from_config(tmp_path: Path) -> None:
    cremad_tree(tmp_path)
    ravdess_tree(tmp_path)
    cfg = {"paths": {"raw_dir": str(tmp_path)},
           "clip_checks": {"min_duration_s": None, "max_duration_s": None},
           "datasets": {"crema_d": {"root": "cremad", "audio_dir": "AudioWAV", "demographics_csv": "VideoDemographics.csv",
                                    "language": "test-lang", "documented": {"clips": 7442}},
                        "ravdess": {"root": "ravdess", "language": None, "documented": {"clips": 1440}}}}
    c = load_from_config(cfg, "crema_d")
    assert set(c.rows["language"]) == {"test-lang"} and c.summary["documented"] == {"clips": 7442}
    assert len(load_from_config(cfg, "ravdess").rows) == 3
    with pytest.raises(LoaderError):
        load_from_config(cfg, "meld")


REAL_DATA_YAML = ROOT / "configs" / "data.yaml"
# Keys the loaders need; the human has set them in the real configs/data.yaml (2026-12-12).
LOADER_KEYS = ("paths.raw_dir", "audio.sample_rate_hz", "clip_checks.min_duration_s", "clip_checks.max_duration_s",
               "datasets.crema_d.enabled", "datasets.crema_d.root", "datasets.crema_d.audio_dir",
               "datasets.crema_d.demographics_csv", "datasets.crema_d.language",
               "datasets.ravdess.enabled", "datasets.ravdess.root", "datasets.ravdess.language")


def _get(cfg: dict[str, Any], dotted: str) -> Any:
    for part in dotted.split("."):
        cfg = cfg[part]
    return cfg


def null_copy_of_real_config(base: Path, *keys: str) -> dict[str, Any]:
    """A TEMPORARY file copy of the real data.yaml with ``keys`` set to null, read back from disk."""
    cfg = yaml.safe_load(REAL_DATA_YAML.read_text(encoding="utf-8"))
    for dotted in keys:
        *parents, last = dotted.split(".")
        node = cfg
        for part in parents:
            node = node[part]
        assert last in node, dotted  # only keys that really exist in the real file
        node[last] = None
    copy = base / "configs" / "data.yaml"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return yaml.safe_load(copy.read_text(encoding="utf-8"))


def test_real_data_yaml_holds_documented_counts_and_set_keys() -> None:
    """The real file only: documented counts and the loader keys being set. No data is read."""
    cfg = yaml.safe_load(REAL_DATA_YAML.read_text(encoding="utf-8"))
    assert cfg["datasets"]["crema_d"]["documented"] == {"clips": 7442, "actors": 91, "sentences": 12}
    assert cfg["datasets"]["ravdess"]["documented"] == {"clips": 1440, "actors": 24, "sentences": 2}
    still_null = [k for k in LOADER_KEYS if _get(cfg, k) is None]
    assert still_null == [], still_null
    assert target_sample_rate(cfg) == 16000  # spec: 16 kHz model input (PROJECT_GUIDE 3.1)


def test_null_copy_of_real_data_yaml_refuses(tmp_path: Path) -> None:
    """The null refusal, on a temporary copy (the real file is filled in and never loaded here)."""
    real_before = REAL_DATA_YAML.read_bytes()
    cfg = null_copy_of_real_config(tmp_path, "paths.raw_dir", "datasets.crema_d.audio_dir",
                                   "datasets.ravdess.root", "audio.sample_rate_hz")
    with pytest.raises(LoaderError, match="raw_dir") as exc:
        load_from_config(cfg, "crema_d")
    assert "datasets.crema_d.audio_dir" in str(exc.value) and "currently null" in str(exc.value)
    with pytest.raises(LoaderError, match="datasets.ravdess.root"):
        load_from_config(cfg, "ravdess")
    with pytest.raises(LoaderError, match="sample_rate_hz"):
        target_sample_rate(cfg)
    assert REAL_DATA_YAML.read_bytes() == real_before


# ============================================================================ resampling for feature code
def test_load_mono_resampled_tone(tmp_path: Path) -> None:
    sr = 48000
    t = np.arange(sr) / sr
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    soundfile.write(str(tmp_path / "tone.wav"), np.stack([tone, tone], axis=1).astype(np.float32), sr, subtype="FLOAT")
    y = load_mono_resampled(tmp_path, "tone.wav", 16000)
    assert y.dtype == np.float32 and y.shape == (16000,)  # 1 s at 48 kHz -> 1 s at 16 kHz
    assert np.all(np.isfinite(y))
    spectrum = np.abs(np.fft.rfft(y))
    assert int(np.argmax(spectrum)) == 440  # 1 Hz bins for a 1 s clip: the tone stays at 440 Hz
    same = load_mono_resampled(tmp_path, "tone.wav", 48000)
    assert same.shape == (48000,)
    with pytest.raises(LoaderError):
        load_mono_resampled(tmp_path, str(tmp_path / "tone.wav"), 16000)  # absolute path refused
    with pytest.raises(LoaderError):
        load_mono_resampled(tmp_path, "../tone.wav", 16000)
