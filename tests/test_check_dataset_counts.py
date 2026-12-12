"""scripts/check_dataset_counts.py on a temporary fake tree (tiny synthetic WAVs; never data/raw/)."""

from __future__ import annotations

import getpass
import importlib.util
import os
import re
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_dataset_counts.py"


def load_script(source: str | None = None) -> types.ModuleType:
    """The script as a module; ``source`` replaces its text (for in-memory planted bugs)."""
    spec = importlib.util.spec_from_file_location("check_dataset_counts", SCRIPT)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    if source is None:
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    else:
        mod.__file__ = str(SCRIPT)
        exec(compile(source, str(SCRIPT), "exec"), mod.__dict__)
    return mod


def _wav(path: Path, seconds: float, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(path), np.zeros(max(1, int(seconds * sr)), dtype=np.float32), sr, subtype="PCM_16")


def fake_tree(base: Path) -> Path:
    """raw/ with a CREMA-D and a RAVDESS folder; returns raw/."""
    raw = base / "raw"
    c = raw / "cremad"
    _wav(c / "AudioWAV" / "1001_DFA_ANG_XX.wav", 1.0, 16000)
    _wav(c / "AudioWAV" / "1001_IEO_HAP_HI.wav", 1.5, 16000)
    _wav(c / "AudioWAV" / "1002_DFA_NEU_XX.wav", 0.8, 16000)
    _wav(c / "AudioWAV" / "1076_MTI_SAD_XX.wav", 0.01, 16000)          # README-listed; actor 1076 not in CSV
    (c / "AudioWAV" / "1002_IWW_FEA_MD.wav").write_bytes(b"broken")     # unreadable header -> error
    _wav(c / "AudioWAV" / "1001_DFA_XYZ_XX.wav", 1.0, 16000)           # undocumented emotion code -> error
    (c / "AudioWAV" / "1001_TIE_SAD_XX.mp3").write_bytes(b"\x00")       # not WAV -> rejected
    (c / "VideoDemographics.csv").write_text(
        '"ActorID","Age","Sex","Race","Ethnicity"\n1001,51,"Male","Caucasian","Not Hispanic"\n'
        '1002,21,"Female","Caucasian","Not Hispanic"\n', encoding="utf-8")
    r = raw / "ravdess"
    _wav(r / "Actor_12" / "03-01-06-01-02-01-12.wav", 1.0, 48000)
    _wav(r / "Actor_07" / "03-01-05-02-01-02-07.wav", 1.2, 48000)
    _wav(r / "Actor_01" / "03-01-01-01-01-01-01.wav", 0.9, 48000)
    _wav(r / "Actor_03" / "03-01-01-02-01-01-03.wav", 1.0, 48000)      # neutral + strong -> error
    _wav(r / "Actor_05" / "03-02-03-01-01-01-05.wav", 1.0, 48000)      # song -> rejected
    (r / "Actor_12" / "02-01-06-01-02-01-12.mp4").write_bytes(b"\x00")  # video-only -> rejected
    return raw


def write_config(base: Path, raw: Path | None, **overrides: Any) -> Path:
    """A TEMPORARY configs/ folder (test values only; the real data.yaml is never used here)."""
    cfg: dict[str, Any] = {
        "paths": {"raw_dir": None if raw is None else str(raw)},
        "clip_checks": {"min_duration_s": 0.5, "max_duration_s": None},
        "datasets": {
            "crema_d": {"root": "cremad", "audio_dir": "AudioWAV", "demographics_csv": "VideoDemographics.csv",
                        "language": None, "documented": {"clips": 4, "actors": 3, "sentences": 12}},
            "ravdess": {"root": "ravdess", "language": None, "documented": {"clips": 1440, "actors": 3}},
        },
    }
    for k, v in overrides.items():
        sec, key = k.split(".", 1)
        cfg["datasets"][sec][key] = v
    d = base / "configs"
    d.mkdir(parents=True, exist_ok=True)
    (d / "data.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return d


def run(mod: types.ModuleType, *args: str) -> tuple[int, str]:
    lines: list[str] = []
    code = mod.main(list(args), out=lines.append)
    return code, "\n".join(lines)


def leaks(text: str, base: Path) -> list[str]:
    """Anything path-like, a file name, a dataset folder name or the user's name in ``text``."""
    found = [s for s in {str(base), base.as_posix(), str(Path.home()), Path.home().as_posix()} if s in text]
    for user in {getpass.getuser(), os.environ.get("USERNAME", ""), os.environ.get("USER", "")} - {""}:
        if re.search(rf"(?<![A-Za-z]){re.escape(user)}(?![A-Za-z])", text, re.I):
            found.append(f"user name {user!r}")
    for pat in (r"\.(?:wav|mp3|mp4|flv|csv)\b", r"[A-Za-z]:[\\/]", r"AudioWAV", r"Actor_\d", r"VideoDemographics",
                r"(?:^|\s)/[\w.-]+/", r"\\"):
        found += [f"{pat}: {m.group(0)!r}" for m in re.finditer(pat, text)]
    return found


def _snapshot(base: Path) -> list[tuple[str, int]]:
    return sorted((p.relative_to(base).as_posix(), p.stat().st_size) for p in base.rglob("*") if p.is_file())


# ============================================================================ summary
def test_summary_markers_counts_and_no_leaks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = fake_tree(tmp_path)
    configs = write_config(tmp_path, raw)
    monkeypatch.chdir(tmp_path)
    before = _snapshot(tmp_path)
    code, out = run(load_script(), "--configs-dir", str(configs))
    assert code == 0, out
    assert _snapshot(tmp_path) == before  # no file written (or changed)
    assert leaks(out, tmp_path) == [], out
    crema, ravdess = out.split("=== ravdess ===")
    # CREMA-D: 4 clips (documented 4) MATCH; actors 1001, 1002, 1076 = 3 MATCH; sentences DFA, IEO, MTI = 3 vs 12 MISMATCH
    assert re.search(r"clips\s+observed\s+4\s+documented\s+4\s+MATCH", crema)
    assert re.search(r"speakers \(actors\)\s+observed\s+3\s+documented\s+3\s+MATCH", crema)
    assert re.search(r"sentences\s+observed\s+3\s+documented\s+12\s+MISMATCH", crema)
    # RAVDESS: 3 clips vs 1440 MISMATCH; 3 actors MATCH; sentences not documented in this test config
    assert re.search(r"clips\s+observed\s+3\s+documented\s+1440\s+MISMATCH", ravdess)
    assert re.search(r"speakers \(actors\)\s+observed\s+3\s+documented\s+3\s+MATCH", ravdess)
    assert re.search(r"sentences\s+observed\s+2\s+documented\s+-\s+NO DOCUMENTED VALUE", ravdess)
    # labels, intensity, sample rates, clips per speaker (1001: 2, 1002: 1, 1076: 1 -> min 1, max 2, mean 1.33)
    assert re.search(r"cremad:ANG\s+Anger\s+1", crema) and re.search(r"cremad:HAP\s+Happy/Joy\s+1", crema)
    assert re.search(r"Unspecified\s+3", crema) and re.search(r"High\s+1", crema)
    assert "sample rates (Hz): 16000: 4" in crema and "sample rates (Hz): 48000: 3" in ravdess
    assert "clips per speaker: min 1, max 2, mean 1.33" in crema
    assert "clips per speaker: min 1, max 1, mean 1.00" in ravdess
    # flagged: the README-listed clip, by id with its duration (0.01 s, also below the 0.5 s minimum)
    assert re.search(r"cremad:1076_MTI_SAD_XX\s+0\.010 s\s+readme note, duration_below_min", crema)
    # errors / rejected as categories only
    assert "errors: 2" in crema and "unreadable header: 1" in crema and "undocumented code in file name: 1" in crema
    assert "rejected files: 1" in crema and "not a WAV file: 1" in crema
    assert "errors: 1" in ravdess and "neutral with strong intensity (documented as non-existent): 1" in ravdess
    assert "rejected files: 2" in ravdess and "song (not speech): 1" in ravdess and "video-only modality: 1" in ravdess
    assert "actors missing from the demographics file: 1" in crema
    assert "Caucasian" not in out and "Hispanic" not in out


def test_single_dataset_option(tmp_path: Path) -> None:
    configs = write_config(tmp_path, fake_tree(tmp_path))
    code, out = run(load_script(), "--configs-dir", str(configs), "--dataset", "ravdess")
    assert code == 0 and "=== ravdess ===" in out and "crema_d" not in out


def test_null_config_message(tmp_path: Path) -> None:
    code, out = run(load_script(), "--configs-dir", str(write_config(tmp_path, None, **{"crema_d.audio_dir": None})))
    assert code == 2
    assert "still null" in out and "paths.raw_dir" in out and "datasets.crema_d.audio_dir" in out
    assert leaks(out, tmp_path) == []


def null_copy_of_real_config(base: Path, *keys: str) -> Path:
    """A TEMPORARY configs/ folder holding the real data.yaml with ``keys`` set to null."""
    cfg = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))
    for dotted in keys:
        *parents, last = dotted.split(".")
        node = cfg
        for part in parents:
            node = node[part]
        assert last in node, dotted
        node[last] = None
    d = base / "configs"
    d.mkdir(parents=True, exist_ok=True)
    (d / "data.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return d


def test_null_copy_of_real_data_yaml_gives_null_message(tmp_path: Path) -> None:
    configs = null_copy_of_real_config(tmp_path, "paths.raw_dir", "datasets.crema_d.root")
    before = _snapshot(tmp_path)
    code, out = run(load_script(), "--configs-dir", str(configs))
    assert code == 2 and "still null" in out and "paths.raw_dir" in out and "datasets.crema_d.root" in out
    assert _snapshot(tmp_path) == before  # nothing written
    assert leaks(out, tmp_path) == []


def test_real_data_yaml_has_the_loader_keys_set() -> None:
    """The real file (no data read): every key the script needs is set, so it would not refuse."""
    cfg = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))
    mod = load_script()
    assert {d: mod.required_nulls(cfg, d) for d in ("crema_d", "ravdess")} == {"crema_d": [], "ravdess": []}


def test_missing_folder_message_has_no_path(tmp_path: Path) -> None:
    configs = write_config(tmp_path, tmp_path / "does_not_exist")
    code, out = run(load_script(), "--configs-dir", str(configs))
    assert code == 2 and "could not be read" in out
    assert leaks(out, tmp_path) == [] and "does_not_exist" not in out


def test_strict_refusal_does_not_echo_the_file_name(tmp_path: Path) -> None:
    configs = write_config(tmp_path, fake_tree(tmp_path))
    code, out = run(load_script(), "--configs-dir", str(configs), "--strict")
    assert code == 2 and "--strict" in out and "XYZ" not in out
    assert leaks(out, tmp_path) == []


def test_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        load_script().main(["--help"])
    assert exc.value.code == 0
    text = capsys.readouterr().out
    assert "--dataset" in text and "--strict" in text and "documented counts" in text


def test_unknown_reasons_are_never_echoed() -> None:
    mod = load_script()
    assert mod.reason_category("something new about C:/Users/x/file.wav") == "other"
    assert mod.reason_category("unreadable header (LibsndfileError)") == "unreadable header"


# ============================================================================ planted bug (in-memory copy)
def test_planted_path_leak_is_caught(tmp_path: Path) -> None:
    configs = write_config(tmp_path, fake_tree(tmp_path))
    src = SCRIPT.read_text(encoding="utf-8")
    old = "cats = Counter(reason_category(i.reason) for i in issues)"
    assert src.count(old) == 1
    buggy = load_script(src.replace(old, "cats = Counter(i.file for i in issues)"))  # prints file paths
    code, out = run(buggy, "--configs-dir", str(configs))
    assert code == 0
    assert leaks(out, tmp_path) != []  # the same check that guards the real script catches the leak
    assert SCRIPT.read_text(encoding="utf-8") == src  # the real file is unchanged
