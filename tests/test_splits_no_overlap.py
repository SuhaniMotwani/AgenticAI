"""P1.4 speaker-independent splits: src/vaani/data/splits.py and scripts/make_splits.py.

Everything runs on small FAKE labelled tables in temporary folders (a fake repo root with
configs/, data/processed/ and data/splits/); the real data/ folder is never read.
"""

from __future__ import annotations

import copy
import getpass
import hashlib
import importlib.util
import os
import re
import types
from fractions import Fraction
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from vaani.data import splits
from vaani.data.splits import SplitConfigError, SplitSettings, age_band, largest_remainder

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_splits.py"
F = (Fraction(7, 10), Fraction(3, 20), Fraction(3, 20))
PARTS = ("train", "val", "test")


# ============================================================================ fake data
def speakers_rows(dataset: str, prefix: str, genders: list[str], ages: list[int | None], clips: int,
                  start: int = 1) -> list[dict[str, str]]:
    rows = []
    for i, (g, a) in enumerate(zip(genders, ages)):
        spk = f"{prefix}:{start + i:04d}"
        for k in range(clips):
            state, distress = [("calm", "0"), ("stressed", "1"), ("", ""), ("distressed", "1")][(i + k) % 4]
            rows.append({"clip_id": f"{prefix}:{start + i:04d}_c{k}", "path": f"fake/{i}_{k}.wav",
                         "dataset": dataset, "speaker_id": spk, "speaker": spk, "gender": g,
                         "age": "" if a is None else str(a), "sentence_id": f"{prefix}:s{k}",
                         "source_label": f"{prefix}:X", "flags": "", "state": state, "distress": distress,
                         "split": ""})
    return rows


def fake_table() -> pd.DataFrame:
    """crema_d: 20 speakers (10 male, 10 female) x 3 clips, ages 20..58; ravdess: 12 (6/6) x 2, no age;
    tess: 3 speakers x 2 (disabled unless a test enables it). Two crema_d clips are flagged."""
    crema = speakers_rows("crema_d", "cremad", ["male", "female"] * 10, [20 + 2 * i for i in range(20)], 3, 1001)
    crema[0]["flags"] = "readme_note: fake note"
    crema[4]["flags"] = "duration_below_min"
    rav = speakers_rows("ravdess", "ravdess", ["male", "female"] * 6, [None] * 12, 2)
    tess = speakers_rows("tess", "tess", ["female", "female", "female"], [None] * 3, 2)
    return pd.DataFrame(crema + rav + tess)


def base_config() -> dict[str, Any]:
    return {
        "seed": 1234,
        "paths": {"splits_dir": "data/splits"},
        "datasets": {"crema_d": {"enabled": True}, "ravdess": {"enabled": True}, "tess": {"enabled": None}},
        "splits": {"fractions": {"train": 0.70, "val": 0.15, "test": 0.15}, "stratify_by": ["gender"],
                   "cross_corpus_holdout": None, "frozen": None},
        "subgroups": {"age_band_edges": [30, 50], "min_group_n": 5},
    }


def set_key(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    *parents, last = dotted.split(".")
    node = cfg
    for p in parents:
        node = node[p]
    node[last] = value


def make_root(base: Path, table: pd.DataFrame | None = None, **settings: Any) -> Path:
    """A fake repo root: configs/data.yaml (+ settings) and data/processed/metadata_labelled.csv."""
    cfg = base_config()
    for k, v in settings.items():
        set_key(cfg, k.replace("__", "."), v)
    (base / "configs").mkdir(parents=True, exist_ok=True)
    (base / "configs" / "data.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    processed = base / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    (processed / "metadata_labelled.csv").write_text(
        (fake_table() if table is None else table).to_csv(index=False, lineterminator="\n"), encoding="utf-8")
    return base


def write_cfg(root: Path, **settings: Any) -> None:
    cfg = yaml.safe_load((root / "configs" / "data.yaml").read_text(encoding="utf-8"))
    for k, v in settings.items():
        set_key(cfg, k.replace("__", "."), v)
    (root / "configs" / "data.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")


def load_script() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("make_splits", SCRIPT)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def run(root: Path, *args: str) -> tuple[int, str]:
    lines: list[str] = []
    code = load_script().main(list(args), out=lines.append, root=root)
    return code, "\n".join(lines)


def splits_dir(root: Path) -> Path:
    return root / "data" / "splits"


def read_files(root: Path) -> dict[str, pd.DataFrame]:
    d = splits_dir(root)
    return {p.name: pd.read_csv(p, dtype=str, keep_default_na=False) for p in sorted(d.glob("*.csv"))}


def snapshot(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def leaks(text: str, base: Path) -> list[str]:
    found = [s for s in {str(base), base.as_posix(), str(Path.home()), Path.home().as_posix()} if s in text]
    for user in {getpass.getuser(), os.environ.get("USERNAME", ""), os.environ.get("USER", "")} - {""}:
        if re.search(rf"(?<![A-Za-z]){re.escape(user)}(?![A-Za-z])", text, re.I):
            found.append(f"user name {user!r}")
    found += [m.group(0) for m in re.finditer(r"[A-Za-z]:[\\/]|\\|\.wav\b|fake/", text)]
    return found


# ============================================================================ the test's own checker
def disk_problems(files: dict[str, pd.DataFrame], table: pd.DataFrame, enabled: set[str],
                  holdout: set[str]) -> list[str]:
    """Independent of vaani.data.splits: every hard rule, checked on the files as written."""
    problems: list[str] = []
    excluded = files.get("excluded.csv", pd.DataFrame(columns=["clip_id", "reason"]))
    parts = {n: df for n, df in files.items() if n != "excluded.csv"}
    seen: dict[str, str] = {}
    speaker_file: dict[str, str] = {}
    ds_of = dict(zip(table["clip_id"], table["dataset"]))
    for name, df in parts.items():
        if list(df.columns) != ["clip_id", "speaker_id"]:
            problems.append(f"{name}: columns {list(df.columns)}")
        if list(df["clip_id"]) != sorted(df["clip_id"]):
            problems.append(f"{name}: not sorted by clip_id")
        for c, s in zip(df["clip_id"], df["speaker_id"]):
            if c in seen:
                problems.append(f"clip {c} duplicated ({seen[c]}, {name})")
            seen[c] = name
            if speaker_file.setdefault(s, name) != name:
                problems.append(f"speaker {s} in {speaker_file[s]} and {name}")
            if name.split("_", 1)[0] in ("train", "val") and ds_of.get(c) in holdout:
                problems.append(f"held-out corpus clip {c} in {name}")
    excl = set(excluded["clip_id"])
    problems += [f"excluded clip {c} in a partition" for c in sorted(excl & set(seen))]
    expected = {c for c, d, f in zip(table["clip_id"], table["dataset"], table["flags"]) if d in enabled and not f}
    problems += [f"clip {c} in no partition" for c in sorted(expected - set(seen))]
    problems += [f"clip {c} should not be in a partition" for c in sorted(set(seen) - expected)]
    flagged = {c for c, d, f in zip(table["clip_id"], table["dataset"], table["flags"]) if d in enabled and f}
    if excl != flagged:
        problems.append(f"excluded.csv lists {sorted(excl)} but the flagged clips are {sorted(flagged)}")
    return problems


def check_ok(root: Path, enabled: set[str] = frozenset({"crema_d", "ravdess"}), holdout: set[str] = frozenset()) -> None:
    assert disk_problems(read_files(root), fake_table(), set(enabled), set(holdout)) == []


def test_the_checker_catches_each_violation() -> None:
    """The checker above really fails on overlap, duplicates, hold-out leaks and excluded clips."""
    t = fake_table()
    good = {"train_x.csv": pd.DataFrame({"clip_id": ["cremad:1001_c1"], "speaker_id": ["cremad:1001"]}),
            "excluded.csv": pd.DataFrame({"clip_id": ["cremad:1001_c0"], "reason": ["readme_note: fake note"]})}
    small = t[t["clip_id"].isin(["cremad:1001_c0", "cremad:1001_c1"])]
    assert disk_problems(good, small, {"crema_d"}, set()) == []
    overlap = dict(good, **{"val_x.csv": pd.DataFrame({"clip_id": ["cremad:1001_c2"], "speaker_id": ["cremad:1001"]})})
    small3 = t[t["clip_id"].isin(["cremad:1001_c0", "cremad:1001_c1", "cremad:1001_c2"])]
    assert any("speaker cremad:1001 in" in p for p in disk_problems(overlap, small3, {"crema_d"}, set()))
    dup = dict(good, **{"val_x.csv": good["train_x.csv"]})
    assert any("duplicated" in p for p in disk_problems(dup, small, {"crema_d"}, set()))
    assert any("held-out" in p for p in disk_problems(good, small, {"crema_d"}, {"crema_d"}))
    leak = dict(good, **{"train_x.csv": pd.DataFrame({"clip_id": ["cremad:1001_c0", "cremad:1001_c1"],
                                                       "speaker_id": ["cremad:1001"] * 2})})
    assert any("excluded clip" in p for p in disk_problems(leak, small, {"crema_d"}, set()))


# ============================================================================ counts
@pytest.mark.parametrize("n, expected", [
    (91, (64, 14, 13)),  # 63.7 / 13.65 / 13.65 -> 63+13+13 = 89; +1 train (.70), +1 val (.65 tie, val first)
    (24, (17, 4, 3)),    # 16.8 / 3.6 / 3.6 -> 16+3+3 = 22; +1 train (.8), +1 val (.6 tie, val first)
    (12, (8, 2, 2)),     # 8.4 / 1.8 / 1.8 -> 8+1+1 = 10; +1 val, +1 test (.8 > .4)
    (10, (7, 2, 1)),     # 7.0 / 1.5 / 1.5 -> 7+1+1 = 9; +1 val (.5 tie, val first)
    (6, (4, 1, 1)),      # 4.2 / 0.9 / 0.9 -> 4+0+0 = 4; +1 val, +1 test
    (1, (1, 0, 0)), (0, (0, 0, 0)),
])
def test_largest_remainder_hand_counts(n: int, expected: tuple[int, int, int]) -> None:
    got = largest_remainder(n, F)
    assert got == expected and sum(got) == n


def test_age_bands() -> None:
    edges = (30, 50)
    assert [age_band(a, edges) for a in (18, 29, 30, 49, 50, 74, None)] == \
        ["<30", "<30", "30-49", "30-49", ">=50", ">=50", "missing"]


# ============================================================================ end to end
def test_writes_the_split_files_and_every_rule_holds(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    code, out = run(root)
    assert code == 0, out
    files = read_files(root)
    assert sorted(files) == ["excluded.csv", "test_crema_d.csv", "test_ravdess.csv", "train_crema_d.csv",
                             "train_ravdess.csv", "val_crema_d.csv", "val_ravdess.csv"]
    check_ok(root)
    for name, df in files.items():
        assert list(df.columns) == (["clip_id", "reason"] if name == "excluded.csv" else ["clip_id", "speaker_id"])
    for name, digest in snapshot(splits_dir(root)).items():  # printed hashes match the files
        assert re.search(rf"{re.escape(name)}\s+sha256 {digest}", out), name
    assert leaks(out, tmp_path) == []
    # crema_d: 10 male -> 7/2/1, 10 female -> 7/2/1; 3 clips each, minus 2 excluded clips of speaker 1001
    assert "train: speakers 14" in out and "val: speakers 4" in out and "test: speakers 2" in out
    # ravdess: 6 per gender -> 4/1/1 each -> 8/2/2
    rav = out.split("=== ravdess ===")[1]
    assert "train: speakers 8, clips 16" in rav and "val: speakers 2, clips 4" in rav and "test: speakers 2, clips 4" in rav
    assert "gender (speakers): female 4, male 4" in rav
    assert "age bands (speakers): age not available" in rav
    assert "skipped (dataset disabled in data.yaml): tess: 6 clips" in out


def test_every_speakers_clips_are_in_one_partition(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    assert run(root)[0] == 0
    part_of = {}
    for name, df in read_files(root).items():
        if name != "excluded.csv":
            for s in df["speaker_id"]:
                assert part_of.setdefault(s, name) == name
    t = fake_table()
    kept = t[(t["flags"] == "") & t["dataset"].isin(["crema_d", "ravdess"])]
    assert set(part_of) == set(kept["speaker_id"])  # every speaker with a kept clip is assigned


def test_gender_stratification(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    assert run(root)[0] == 0
    gender = dict(zip(fake_table()["speaker_id"], fake_table()["gender"]))
    files = read_files(root)
    for dataset, per_gender in (("crema_d", (7, 2, 1)), ("ravdess", (4, 1, 1))):
        for part, n in zip(PARTS, per_gender):
            spk = set(files[f"{part}_{dataset}.csv"]["speaker_id"])
            assert sum(gender[s] == "male" for s in spk) == n, (dataset, part)
            assert sum(gender[s] == "female" for s in spk) == n, (dataset, part)


def test_impossible_gender_minimum_exits_1_and_writes_nothing(tmp_path: Path) -> None:
    t = pd.DataFrame(speakers_rows("crema_d", "cremad", ["male"] * 2 + ["female"] * 10, [40] * 12, 2, 1001))
    root = make_root(tmp_path, t, datasets__ravdess__enabled=False)
    code, out = run(root)
    assert code == 1 and "would have no male speaker" in out and not splits_dir(root).exists()


def test_without_stratification_the_gender_minimum_is_still_enforced(tmp_path: Path) -> None:
    t = pd.DataFrame(speakers_rows("crema_d", "cremad", ["male"] * 1 + ["female"] * 19, [40] * 20, 2, 1001))
    root = make_root(tmp_path, t, datasets__ravdess__enabled=False, splits__stratify_by=[])
    code, out = run(root)
    assert code == 1 and "would have no male speaker" in out and not splits_dir(root).exists()


def test_exclusions_are_listed_with_their_reason(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    code, out = run(root)
    assert code == 0
    ex = read_files(root)["excluded.csv"]
    assert list(ex["clip_id"]) == ["cremad:1001_c0", "cremad:1002_c1"]
    assert list(ex["reason"]) == ["readme_note: fake note", "duration_below_min"]
    assert "excluded clips: 2 (by reason: duration_below_min 1, readme_note 1)" in out
    check_ok(root)


def test_held_out_corpus_goes_only_to_crosscorpus(tmp_path: Path) -> None:
    root = make_root(tmp_path, datasets__tess__enabled=True, splits__cross_corpus_holdout=["tess"])
    code, out = run(root)
    assert code == 0, out
    files = read_files(root)
    assert "crosscorpus_tess.csv" in files and not any(n.endswith("_tess.csv") and not n.startswith("crosscorpus")
                                                       for n in files)
    assert len(files["crosscorpus_tess.csv"]) == 6
    check_ok(root, {"crema_d", "ravdess", "tess"}, {"tess"})
    assert "=== tess ===  (cross-corpus hold-out)" in out and "crosscorpus: speakers 3, clips 6" in out


def test_disabled_dataset_is_skipped(tmp_path: Path) -> None:
    root = make_root(tmp_path, datasets__ravdess__enabled=False)
    code, out = run(root)
    assert code == 0 and not any("ravdess" in n for n in read_files(root))
    assert "skipped (dataset disabled in data.yaml): ravdess: 24 clips" in out
    check_ok(root, {"crema_d"})


def test_summary_counts_states_distress_and_age_bands(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    code, out = run(root)
    crema = out.split("=== crema_d ===")[1].split("=== ravdess ===")[0]
    files = read_files(root)
    t = fake_table().set_index("clip_id")
    for part in PARTS:
        ids = list(files[f"{part}_crema_d.csv"]["clip_id"])
        d = t.loc[ids, "distress"]
        assert (f"distress (proxy) clips: positive {int((d == '1').sum())}, negative {int((d == '0').sum())}, "
                f"masked {int((d == '').sum())}") in crema
        st = t.loc[ids, "state"].map(lambda v: v or "no state").value_counts().sort_index()
        assert "clips per state: " + ", ".join(f"{k} {v}" for k, v in st.items()) in crema
    assert crema.count("age bands (speakers): <30") == 3
    assert "FLAG: age bands below min_group_n (5)" in crema  # e.g. 2 test speakers cannot fill a band of 5


# ============================================================================ frozen / force / output
def test_frozen_refuses_even_with_force(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    assert run(root)[0] == 0
    before = snapshot(splits_dir(root))
    write_cfg(root, splits__frozen=True)
    for args in ((), ("--force",)):
        code, out = run(root, *args)
        assert code == 2 and "frozen" in out
        assert snapshot(splits_dir(root)) == before


def test_frozen_writes_nothing_on_a_fresh_root(tmp_path: Path) -> None:
    root = make_root(tmp_path, splits__frozen=True)
    code, out = run(root, "--force")
    assert code == 2 and "frozen" in out and not splits_dir(root).exists()


def test_no_overwrite_without_force_and_all_or_nothing(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    d = splits_dir(root)
    d.mkdir(parents=True)
    (d / "val_ravdess.csv").write_text("old", encoding="utf-8")  # ONE existing target
    code, out = run(root)
    assert code == 2 and "--force" in out and "val_ravdess.csv" in out
    assert sorted(p.name for p in d.iterdir()) == ["val_ravdess.csv"]  # nothing else was written first
    assert (d / "val_ravdess.csv").read_text(encoding="utf-8") == "old"
    code, out = run(root, "--force")
    assert code == 0 and (d / "val_ravdess.csv").read_text(encoding="utf-8").startswith("clip_id,speaker_id")
    check_ok(root)
    before = snapshot(d)
    assert run(root)[0] == 2 and snapshot(d) == before  # a second plain run never replaces


def test_stale_split_files_are_refused_even_with_force(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    d = splits_dir(root)
    d.mkdir(parents=True)
    (d / "train_tess.csv").write_text("clip_id,speaker_id\n", encoding="utf-8")
    for args in ((), ("--force",)):
        code, out = run(root, *args)
        assert code == 2 and "train_tess.csv" in out
        assert sorted(p.name for p in d.iterdir()) == ["train_tess.csv"]


def test_two_runs_are_byte_identical(tmp_path: Path) -> None:
    a = make_root(tmp_path / "a")
    b = make_root(tmp_path / "b")
    assert run(a)[0] == 0 and run(b)[0] == 0
    first = snapshot(splits_dir(a))
    assert snapshot(splits_dir(b)) == first
    assert run(a, "--force")[0] == 0 and snapshot(splits_dir(a)) == first
    assert all(b"\r\n" not in p.read_bytes() for p in splits_dir(a).glob("*.csv"))


def test_the_seed_decides_the_assignment(tmp_path: Path) -> None:
    a = make_root(tmp_path / "a")
    b = make_root(tmp_path / "b", seed=1235)
    assert run(a)[0] == 0 and run(b)[0] == 0
    fa, fb = read_files(a), read_files(b)
    assert any(not fa[n].equals(fb[n]) for n in fa if n != "excluded.csv")  # another seed, another split
    for f in (fa, fb):  # ...but the counts follow the same rule
        assert [len(set(f[f"{p}_crema_d.csv"]["speaker_id"])) for p in PARTS] == [14, 4, 2]


@pytest.mark.parametrize("key", ["seed", "splits.fractions.val", "splits.stratify_by", "subgroups.age_band_edges",
                                 "subgroups.min_group_n", "paths.splits_dir"])
def test_null_setting_exits_2_naming_the_key(tmp_path: Path, key: str) -> None:
    root = make_root(tmp_path, **{key.replace(".", "__"): None})
    code, out = run(root)
    assert code == 2 and key in out and "null" in out and not splits_dir(root).exists()


@pytest.mark.parametrize("settings, match", [
    ({"splits__fractions__train": 0.6}, "sum to 1"),
    ({"splits__fractions__test": 0}, "> 0"),
    ({"splits__stratify_by": ["race"]}, "stratify_by"),
    ({"splits__cross_corpus_holdout": ["unknown_corpus"]}, "cross_corpus_holdout"),
    ({"splits__frozen": "yes"}, "frozen"),
    ({"subgroups__age_band_edges": [50, 30]}, "age_band_edges"),
    ({"seed": True}, "seed"),
])
def test_invalid_settings_exit_2(tmp_path: Path, settings: dict[str, Any], match: str) -> None:
    root = make_root(tmp_path, **settings)
    code, out = run(root)
    assert code == 2 and re.search(match, out) and not splits_dir(root).exists()


@pytest.mark.parametrize("value", ["data/processed", "../splits", "data/splits/sub", "OTHER_ABSOLUTE"])
def test_other_output_folders_are_refused(tmp_path: Path, value: str) -> None:
    root = make_root(tmp_path / "root")
    if value == "OTHER_ABSOLUTE":
        value = str(tmp_path / "elsewhere")
    write_cfg(root, paths__splits_dir=value)
    before = snapshot(tmp_path)
    code, out = run(root)
    assert code == 2 and "data/splits" in out and snapshot(tmp_path) == before
    assert leaks(out, tmp_path) == []


def test_write_files_refuses_other_names(tmp_path: Path) -> None:
    settings = SplitSettings.from_config(base_config())
    with pytest.raises(splits.SplitOutputError, match="not split file names"):
        splits.write_files({"notes.txt": "x", "train_crema_d.csv": "x"}, tmp_path / "s", False, settings)
    assert not (tmp_path / "s").exists()


def test_missing_input_exits_2(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    (root / "data" / "processed" / "metadata_labelled.csv").unlink()
    code, out = run(root)
    assert code == 2 and "not found" in out and "apply_labels" in out and not splits_dir(root).exists()


@pytest.mark.parametrize("change, match", [
    (lambda t: t.__setitem__("speaker_id", t["speaker_id"].where(t.index != 3, "")), "empty speaker_id"),
    (lambda t: t.__setitem__("clip_id", t["clip_id"].where(t.index != 3, t.loc[2, "clip_id"])), "not unique"),
    (lambda t: t.__setitem__("gender", t["gender"].where(t.index != 7, "female" if t.loc[7, "gender"] == "male"
                                                         else "male")), "more than one gender"),
])
def test_bad_tables_exit_1(tmp_path: Path, change: Any, match: str) -> None:
    t = fake_table()
    change(t)
    root = make_root(tmp_path, t)
    code, out = run(root)
    assert code == 1 and match in out and not splits_dir(root).exists()


def test_real_data_yaml_settings_parse() -> None:
    """The real configs/data.yaml (no data read) gives valid settings."""
    cfg = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))
    s = SplitSettings.from_config(cfg)
    assert sum(s.fractions) == 1 and isinstance(s.seed, int) and set(s.stratify_by) <= {"gender", "age_band"}


def test_plan_problems_flags_a_tampered_plan() -> None:
    settings = SplitSettings.from_config(base_config())
    t = fake_table()
    plan = splits.make_plan(t, settings)
    assert splits.plan_problems(plan, t, settings) == []
    files = dict(plan.files)
    moved = files["train_crema_d.csv"].iloc[:1]
    files["val_crema_d.csv"] = pd.concat([files["val_crema_d.csv"], moved], ignore_index=True)
    bad = splits.SplitPlan(files, plan.excluded, plan.clips, plan.skipped_disabled)
    problems = splits.plan_problems(bad, t, settings)
    assert any("more than one" in p for p in problems)
