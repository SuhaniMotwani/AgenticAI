"""P1.2 metadata table: src/vaani/data/tables.py and scripts/build_metadata.py.

Everything runs on a TEMPORARY fake tree (tiny synthetic WAVs, fake ids) with a temporary
configs/ folder and a temporary data/processed/ folder; data/raw/ is never read and nothing is
written into the repo.
"""

from __future__ import annotations

import csv
import dataclasses
import getpass
import hashlib
import importlib.util
import io
import os
import re
import types
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pytest
import soundfile
import yaml

from vaani.data import tables
from vaani.data.loaders import COLUMNS, LoadResult, load_from_config
from vaani.data.tables import (
    ADAPTER_COLUMNS,
    TABLE_COLUMNS,
    TableError,
    add_sampler_columns,
    build_table,
    to_csv_text,
    validate_table,
)
from vaani.training.datasets import REQUIRED_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_metadata.py"


# ============================================================================ helpers
def load_script() -> types.ModuleType:
    """A fresh copy of the script (it binds the tables functions at import time)."""
    spec = importlib.util.spec_from_file_location("build_metadata", SCRIPT)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _wav(path: Path, seconds: float, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(path), np.zeros(max(1, int(seconds * sr)), dtype=np.float32), sr, subtype="PCM_16")


def fake_tree(base: Path) -> Path:
    """raw/ with documented file names only (the loaders run strict). Returns raw/."""
    raw = base / "raw"
    c = raw / "cremad"
    _wav(c / "AudioWAV" / "1001_DFA_ANG_XX.wav", 1.0, 16000)
    _wav(c / "AudioWAV" / "1001_IEO_HAP_HI.wav", 1.5, 16000)
    _wav(c / "AudioWAV" / "1002_DFA_NEU_XX.wav", 0.8, 16000)
    _wav(c / "AudioWAV" / "1076_MTI_SAD_XX.wav", 0.01, 16000)          # README-listed; actor not in the CSV
    (c / "AudioWAV" / "1002_IWW_FEA_MD.wav").write_bytes(b"broken")     # unreadable header -> loader error
    (c / "AudioWAV" / "1001_TIE_SAD_XX.mp3").write_bytes(b"\x00")       # not WAV -> rejected
    (c / "VideoDemographics.csv").write_text(
        '"ActorID","Age","Sex","Race","Ethnicity"\n1001,51,"Male","Caucasian","Not Hispanic"\n'
        '1002,21,"Female","Caucasian","Not Hispanic"\n', encoding="utf-8")
    r = raw / "ravdess"
    _wav(r / "Actor_12" / "03-01-06-01-02-01-12.wav", 1.0, 48000)
    _wav(r / "Actor_07" / "03-01-05-02-01-02-07.wav", 1.2, 48000)
    _wav(r / "Actor_01" / "03-01-01-01-01-01-01.wav", 0.9, 48000)
    _wav(r / "Actor_05" / "03-02-03-01-01-01-05.wav", 1.0, 48000)      # song -> rejected
    return raw


def config_dict(raw: Path | None, **overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "paths": {"raw_dir": None if raw is None else str(raw)},
        "clip_checks": {"min_duration_s": 0.5, "max_duration_s": None},
        "datasets": {
            "crema_d": {"enabled": True, "root": "cremad", "audio_dir": "AudioWAV",
                        "demographics_csv": "VideoDemographics.csv", "language": None},
            "ravdess": {"enabled": True, "root": "ravdess", "language": None},
        },
    }
    for k, v in overrides.items():
        sec, key = k.split(".", 1)
        cfg["datasets"].setdefault(sec, {})[key] = v
    return cfg


def write_config(base: Path, raw: Path | None, **overrides: Any) -> Path:
    """A TEMPORARY configs/ folder (test values only; the real data.yaml is never used here)."""
    d = base / "configs"
    d.mkdir(parents=True, exist_ok=True)
    (d / "data.yaml").write_text(yaml.safe_dump(config_dict(raw, **overrides)), encoding="utf-8")
    return d


@dataclasses.dataclass
class Env:
    base: Path
    raw: Path
    configs: Path
    processed: Path

    @property
    def table(self) -> Path:
        return self.processed / "metadata.csv"


@pytest.fixture
def env(tmp_path: Path) -> Env:
    raw = fake_tree(tmp_path)
    return Env(tmp_path, raw, write_config(tmp_path, raw), tmp_path / "data" / "processed")


def run(env: Env, *args: str, mod: types.ModuleType | None = None) -> tuple[int, str]:
    lines: list[str] = []
    code = (mod or load_script()).main(["--configs-dir", str(env.configs), *args], out=lines.append,
                                       processed_dir=env.processed)
    return code, "\n".join(lines)


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def path_problems(text: str, base: Path) -> list[str]:
    """Absolute paths (POSIX, Windows, drive, UNC), '..' segments, the temp base or the user's name."""
    found = [s for s in {str(base), base.as_posix(), str(Path.home()), Path.home().as_posix()} if s in text]
    for user in {getpass.getuser(), os.environ.get("USERNAME", ""), os.environ.get("USER", "")} - {""}:
        if re.search(rf"(?<![A-Za-z]){re.escape(user)}(?![A-Za-z])", text, re.I):
            found.append(f"user name {user!r}")
    for pat in (r"[A-Za-z]:[\\/]", r"(?:^|[\s,\"])[\\/]", r"(?:^|[\\/])\.\.(?:[\\/]|$)", r"\\\\"):
        found += [f"{pat}: {m.group(0)!r}" for m in re.finditer(pat, text, re.M)]
    return found


def summary_leaks(text: str, base: Path) -> list[str]:
    """For the printout: no paths at all, not even relative file or folder names."""
    found = path_problems(text, base)
    for pat in (r"\.(?:wav|mp3|mp4|flv|csv)\b(?<!metadata\.csv)", r"AudioWAV", r"Actor_\d", r"VideoDemographics",
                r"\\"):
        found += [f"{pat}: {m.group(0)!r}" for m in re.finditer(pat, text)]
    return found


def snapshot(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def loaded(env: Env) -> list[LoadResult]:
    cfg = config_dict(env.raw)
    return [load_from_config(cfg, "crema_d"), load_from_config(cfg, "ravdess")]


def tampered(env: Env, fn: Callable[[pd.DataFrame], None]) -> types.ModuleType:
    """The script with its loader call returning rows changed by ``fn`` (CREMA-D only)."""
    mod = load_script()
    real = mod.load_from_config

    def fake(cfg: Any, dataset: str, **kw: Any) -> LoadResult:
        r = real(cfg, dataset, **kw)
        if dataset != "crema_d":
            return r
        rows = r.rows.copy()
        fn(rows)
        return dataclasses.replace(r, rows=rows)

    mod.load_from_config = fake
    return mod


# ============================================================================ adapter
def test_adapter_copies_speaker_and_leaves_state_and_split_empty(env: Env) -> None:
    rows = loaded(env)[0].rows
    before = rows.copy()
    out = add_sampler_columns(rows)
    pd.testing.assert_frame_equal(rows, before)  # input untouched
    assert list(out.columns) == list(rows.columns) + list(ADAPTER_COLUMNS)  # loader columns kept, not renamed
    assert list(out["speaker"]) == list(out["speaker_id"])
    assert out["state"].isna().all() and out["split"].isna().all()  # P1.3 / P1.4: never guessed here
    assert out["sentence_id"].equals(rows["sentence_id"])


def test_table_columns_cover_the_loader_and_the_sampler() -> None:
    assert TABLE_COLUMNS[: len(COLUMNS)] == COLUMNS
    assert set(REQUIRED_COLUMNS) <= set(TABLE_COLUMNS)
    assert len(set(TABLE_COLUMNS)) == len(TABLE_COLUMNS)


# ============================================================================ end to end
def test_main_writes_one_table_and_prints_the_summary(env: Env) -> None:
    raw_before = snapshot(env.raw)
    code, out = run(env)
    assert code == 0, out
    assert snapshot(env.raw) == raw_before  # no audio touched or written
    assert sorted(p.name for p in env.processed.iterdir()) == ["metadata.csv"]
    header, rows = read_rows(env.table)
    assert header == list(TABLE_COLUMNS)
    assert len(rows) == 7  # 4 CREMA-D + 3 RAVDESS (loader errors and rejected files are not rows)
    assert f"rows written: 7 to data/processed/metadata.csv" in out
    crema, ravdess = out.split("=== ravdess ===")
    assert "clips: 4   speakers: 3" in crema and "clips: 3   speakers: 3" in ravdess
    assert "gender (speakers): female 1, male 1, missing 1" in crema
    assert "gender (speakers): female 1, male 2" in ravdess
    assert ("age (speakers): min 21, max 51, mean 36.0, distinct ages 2, speakers missing an age 1") in crema
    assert "age: age not available" in ravdess
    assert re.search(r"cremad:ANG\s+1", crema) and re.search(r"cremad:SAD\s+1", crema)
    for code in ("01", "05", "06"):  # RAVDESS source_label is the documented code (neutral, angry, fearful)
        assert re.search(rf"ravdess:{code}\s+1", ravdess), ravdess
    assert "flagged clips (kept, with flags): 1" in crema and "flagged clips (kept, with flags): 0" in ravdess
    assert "crema_d: loader errors 1, rejected files 1" in out and "ravdess: loader errors 0, rejected files 1" in out


def test_flagged_clips_stay_in_the_table_with_their_flags(env: Env) -> None:
    assert run(env)[0] == 0
    rows = {r["clip_id"]: r for r in read_rows(env.table)[1]}
    flags = rows["cremad:1076_MTI_SAD_XX"]["flags"].split(" | ")
    assert flags[0].startswith("readme_note: ") and flags[1] == "duration_below_min"
    assert rows["cremad:1001_DFA_ANG_XX"]["flags"] == ""


def test_missing_values_are_explicit_empty_cells(env: Env) -> None:
    assert run(env)[0] == 0
    text = env.table.read_text(encoding="utf-8")
    rows = {r["clip_id"]: r for r in read_rows(env.table)[1]}
    unknown = rows["cremad:1076_MTI_SAD_XX"]  # actor missing from the demographics file
    assert unknown["gender"] == "" and unknown["age"] == ""
    assert rows["cremad:1001_DFA_ANG_XX"]["age"] == "51"  # integers stay integers (no "51.0")
    for r in rows.values():
        assert r["state"] == "" and r["split"] == "" and r["language"] == ""
    for r in (v for k, v in rows.items() if k.startswith("ravdess:")):
        assert r["age"] == ""
    assert not re.search(r"(?:^|,)(?:nan|NaN|None|<NA>|NaT)(?:,|$)", text, re.M)
    with env.table.open(encoding="utf-8", newline="") as fh:  # every row has every cell
        assert {len(r) for r in csv.reader(fh)} == {len(TABLE_COLUMNS)}


# ============================================================================ validation failures (item 5)
@pytest.mark.parametrize("bad", [None, "", "   ", float("nan")], ids=["none", "empty", "blank", "nan"])
def test_missing_or_empty_speaker_id_fails_and_writes_nothing(env: Env, bad: Any) -> None:
    def fn(rows: pd.DataFrame) -> None:
        rows["speaker_id"] = rows["speaker_id"].astype(object)
        rows.loc[1, "speaker_id"] = bad

    code, out = run(env, mod=tampered(env, fn))
    assert code == 1 and "table not written" in out and "missing or empty speaker_id" in out
    assert not env.table.exists()


def test_duplicate_clip_id_fails(env: Env) -> None:
    def fn(rows: pd.DataFrame) -> None:
        rows.loc[1, "clip_id"] = rows.loc[0, "clip_id"]

    code, out = run(env, mod=tampered(env, fn))
    assert code == 1 and "clip ids are not unique" in out and not env.table.exists()


def test_duplicate_clip_id_across_datasets_fails(env: Env) -> None:
    results = loaded(env)
    other = results[1].rows.copy()
    other.loc[0, "clip_id"] = results[0].rows.loc[0, "clip_id"]
    with pytest.raises(TableError, match="not unique"):
        build_table([results[0], dataclasses.replace(results[1], rows=other)])


@pytest.mark.parametrize("col, value", [("clip_id", "1001_DFA_ANG_XX"), ("speaker_id", "1001"),
                                        ("sentence_id", "DFA"), ("clip_id", "ravdess:1001_DFA_ANG_XX"),
                                        ("speaker_id", "cremad1001")])
def test_missing_dataset_prefix_fails(env: Env, col: str, value: str) -> None:
    def fn(rows: pd.DataFrame) -> None:
        rows.loc[0, col] = value

    code, out = run(env, mod=tampered(env, fn))
    assert code == 1 and f"{col} of clip" in out and "lacks the dataset prefix" in out
    assert not env.table.exists()


@pytest.mark.parametrize("path", ["/abs/AudioWAV/x.wav", "C:/data/x.wav", "C:\\data\\x.wav", "\\\\server\\x.wav",
                                  "../AudioWAV/x.wav", "AudioWAV\\..\\..\\x.wav", "\\x.wav", ""])
def test_non_relative_path_fails(env: Env, path: str) -> None:
    table = build_table(loaded(env))
    table.loc[0, "path"] = path
    with pytest.raises(TableError, match="not relative to the dataset root") as exc:
        validate_table(table)
    assert path_problems(str(exc.value), env.base) == []  # the message names the clip, not the path


@pytest.mark.parametrize("col", ["race", "Race", "ethnicity", "Ethnicity", "race_code"])
def test_race_or_ethnicity_column_fails(env: Env, col: str) -> None:
    table = build_table(loaded(env))
    table[col] = "x"
    with pytest.raises(TableError, match="forbidden"):
        validate_table(table)


def test_speaker_must_equal_speaker_id(env: Env) -> None:
    table = build_table(loaded(env))
    table.loc[0, "speaker"] = "cremad:9999"
    with pytest.raises(TableError, match="speaker"):
        validate_table(table)


def test_no_race_or_ethnicity_anywhere(env: Env) -> None:
    code, out = run(env)
    assert code == 0
    text = env.table.read_text(encoding="utf-8")
    for s in (text, out):
        assert not re.search(r"race|ethnic|caucasian|hispanic", s, re.I)


# ============================================================================ reproducibility (item 7)
def test_rows_sorted_by_clip_id_regardless_of_input_order(env: Env) -> None:
    results = loaded(env)
    forward = build_table(results)
    assert list(forward["clip_id"]) == sorted(forward["clip_id"])
    assert list(forward.index) == list(range(len(forward)))
    shuffled = [dataclasses.replace(r, rows=r.rows.sample(frac=1.0, random_state=0).reset_index(drop=True))
                for r in reversed(results)]
    assert to_csv_text(build_table(shuffled)) == to_csv_text(forward)


def test_two_runs_give_a_byte_identical_file(env: Env) -> None:
    assert run(env)[0] == 0
    first = env.table.read_bytes()
    assert run(env, "--overwrite")[0] == 0
    assert env.table.read_bytes() == first
    clip_ids = [r["clip_id"] for r in read_rows(env.table)[1]]
    assert clip_ids == sorted(clip_ids)
    assert b"\r\n" not in first


# ============================================================================ output folder (item 2)
@pytest.mark.parametrize("out_arg", ["../metadata.csv", "sub/metadata.csv", "metadata.txt", "metadata",
                                     "OTHER_ABSOLUTE"])
def test_other_output_folders_are_refused(env: Env, out_arg: str) -> None:
    if out_arg == "OTHER_ABSOLUTE":
        out_arg = str(env.base / "elsewhere" / "metadata.csv")
    before = snapshot(env.base)
    code, out = run(env, "--out", out_arg)
    assert code == 2 and "refused" in out and "data/processed/" in out
    assert snapshot(env.base) == before and not env.processed.exists()
    assert path_problems(out, env.base) == []


def test_other_file_name_inside_processed_is_allowed(env: Env) -> None:
    code, out = run(env, "--out", "metadata_v2.csv")
    assert code == 0 and (env.processed / "metadata_v2.csv").exists() and "data/processed/metadata_v2.csv" in out


def test_overwrite_is_refused_unless_asked(env: Env) -> None:
    env.processed.mkdir(parents=True)
    env.table.write_text("old", encoding="utf-8")
    code, out = run(env)
    assert code == 2 and "--overwrite" in out and env.table.read_text(encoding="utf-8") == "old"
    assert run(env, "--overwrite")[0] == 0 and env.table.read_text(encoding="utf-8").startswith("clip_id,")


def test_output_folder_is_created_only_under_processed(env: Env) -> None:
    assert not env.processed.exists()
    before = snapshot(env.base)
    assert run(env)[0] == 0
    after = snapshot(env.base)
    assert set(after) - set(before) == {"data/processed/metadata.csv"}


def test_write_table_refuses_outside_processed(env: Env) -> None:
    table = build_table(loaded(env))
    with pytest.raises(TableError, match="data/processed/"):
        tables.write_table(table, env.base / "metadata.csv", env.processed)
    assert not (env.base / "metadata.csv").exists()


# ============================================================================ config (item 1)
def test_null_config_exits_2_and_lists_the_keys(tmp_path: Path) -> None:
    e = Env(tmp_path, tmp_path, write_config(tmp_path, None, **{"crema_d.audio_dir": None}), tmp_path / "p")
    code, out = run(e)
    assert code == 2 and "still null" in out
    assert "paths.raw_dir" in out and "datasets.crema_d.audio_dir" in out and "datasets.crema_d.root" not in out
    assert not e.processed.exists()


def test_enabled_null_is_listed(tmp_path: Path) -> None:
    e = Env(tmp_path, tmp_path, write_config(tmp_path, None, **{"crema_d.enabled": None, "ravdess.enabled": None}),
            tmp_path / "p")
    code, out = run(e)
    assert code == 2 and "datasets.crema_d.enabled" in out and "datasets.ravdess.enabled" in out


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


def test_null_copy_of_real_data_yaml_gives_the_null_message(tmp_path: Path) -> None:
    configs = null_copy_of_real_config(tmp_path, "paths.raw_dir", "datasets.crema_d.demographics_csv")
    before = snapshot(tmp_path)
    lines: list[str] = []
    code = load_script().main(["--configs-dir", str(configs)], out=lines.append, processed_dir=tmp_path / "p")
    out = "\n".join(lines)
    assert code == 2 and "still null" in out
    assert "paths.raw_dir" in out and "datasets.crema_d.demographics_csv" in out
    assert snapshot(tmp_path) == before and not (tmp_path / "p").exists()  # nothing written
    assert summary_leaks(out, tmp_path) == []


def test_real_data_yaml_is_ready_for_the_table() -> None:
    """The real file (no data read): no null key, and both loader datasets enabled."""
    cfg = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))
    assert tables.null_keys(cfg) == []
    assert tables.enabled_datasets(cfg) == ["crema_d", "ravdess"]


def test_enabled_dataset_without_a_loader_exits_2(env: Env) -> None:
    write_config(env.base, env.raw, **{"iemocap.enabled": True})
    code, out = run(env)
    assert code == 2 and "without a loader" in out and not env.table.exists()


def test_only_enabled_datasets_are_loaded(env: Env) -> None:
    write_config(env.base, env.raw, **{"crema_d.enabled": False})
    code, out = run(env)
    assert code == 0 and "crema_d" not in out
    assert {r["dataset"] for r in read_rows(env.table)[1]} == {"ravdess"}


def test_missing_folder_exits_2_without_a_path(env: Env) -> None:
    write_config(env.base, env.base / "does_not_exist")
    code, out = run(env)
    assert code == 2 and "could not be read" in out and "does_not_exist" not in out
    assert summary_leaks(out, env.base) == [] and not env.table.exists()


def test_undocumented_file_name_exits_1_without_the_name(env: Env) -> None:
    _wav(env.raw / "cremad" / "AudioWAV" / "1001_DFA_XYZ_XX.wav", 1.0, 16000)
    code, out = run(env)
    assert code == 1 and "XYZ" not in out and summary_leaks(out, env.base) == [] and not env.table.exists()


# ============================================================================ no absolute paths (item 4)
def test_no_absolute_path_in_the_table_or_the_printout(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(env.base)
    code, out = run(env)
    assert code == 0
    assert summary_leaks(out, env.base) == [], out
    text = env.table.read_text(encoding="utf-8")
    assert path_problems(text, env.base) == []
    for r in read_rows(env.table)[1]:
        p = r["path"]
        assert p and not p.startswith(("/", "\\")) and not re.match(r"[A-Za-z]:", p) and ".." not in p.split("/")
        assert (env.raw / ("cremad" if r["dataset"] == "crema_d" else "ravdess") / p).is_file()


def test_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        load_script().main(["--help"])
    assert exc.value.code == 0
    text = capsys.readouterr().out
    assert "--overwrite" in text and "--out" in text and "data/processed" in text


def test_csv_text_is_parseable_by_pandas(env: Env) -> None:
    table = build_table(loaded(env))
    back = pd.read_csv(io.StringIO(to_csv_text(table)), dtype=str, keep_default_na=False)
    assert list(back.columns) == list(TABLE_COLUMNS) and list(back["clip_id"]) == list(table["clip_id"])
