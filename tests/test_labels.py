"""P1.3 label mapping: configs/states_mapping.yaml, src/vaani/training/labels.py, scripts/apply_labels.py.

Tests use small FAKE metadata tables in temporary folders; data/processed/ is never read.
"""

from __future__ import annotations

import copy
import csv
import getpass
import hashlib
import importlib.util
import inspect
import os
import re
import types
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from vaani.data.loaders import CREMAD_EMOTIONS, CREMAD_PREFIX, RAVDESS_EMOTIONS, RAVDESS_PREFIX
from vaani.data.tables import TABLE_COLUMNS
from vaani.training import labels
from vaani.training.labels import LabelError, LabelMapping, UnmappedLabelError, apply_mapping

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "states_mapping.yaml"
SCRIPT = ROOT / "scripts" / "apply_labels.py"

# Hand-copied from the P1.3 prompt (docs/DATA.md Section 3): label -> (state, arousal, valence, distress).
EXPECTED: dict[str, tuple[str | None, float, float, int | None]] = {
    "cremad:ANG": ("angry", 0.7, -0.6, 0), "ravdess:05": ("angry", 0.7, -0.6, 0),
    "cremad:FEA": ("stressed", 0.6, -0.6, 1), "ravdess:06": ("stressed", 0.6, -0.6, 1),
    "cremad:SAD": ("distressed", -0.4, -0.6, 1), "ravdess:04": ("distressed", -0.4, -0.6, 1),
    "cremad:NEU": ("calm", 0.0, 0.0, 0), "ravdess:01": ("calm", 0.0, 0.0, 0),
    "ravdess:02": ("calm", -0.5, 0.3, 0),
    "cremad:HAP": (None, 0.6, 0.8, 0), "ravdess:03": (None, 0.6, 0.8, 0),
    "cremad:DIS": (None, 0.3, -0.7, None), "ravdess:07": (None, 0.3, -0.7, None),
    "ravdess:08": (None, 0.7, 0.3, None),
}
TARGET_STATES = ["calm", "stressed", "angry", "evasive", "distressed", "resigned", "cooperative"]
UNCOVERED = ["evasive", "resigned", "cooperative"]


# ============================================================================ helpers
def read_config() -> dict[str, Any]:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def real_mapping() -> LabelMapping:
    return LabelMapping.from_config(read_config())


def fake_table(labels_: list[str] | None = None) -> pd.DataFrame:
    """A small FAKE metadata table (P1.2 columns, all strings, as the script reads it), unsorted."""
    rows = []
    for i, lab in enumerate(labels_ or list(EXPECTED)):
        ds, prefix = ("crema_d", CREMAD_PREFIX) if lab.startswith("cremad:") else ("ravdess", RAVDESS_PREFIX)
        row = {c: "" for c in TABLE_COLUMNS}
        row.update(clip_id=f"{prefix}:fake{99 - i:02d}", path=f"fake/{i}.wav", dataset=ds,
                   speaker_id=f"{prefix}:s{i % 3}", speaker=f"{prefix}:s{i % 3}", sentence_id=f"{prefix}:t{i % 2}",
                   source_label=lab, duration_s="1.25", intensity="High" if i % 2 else "", flags="")
        rows.append(row)
    rows[0]["flags"] = "readme_note: fake note | duration_below_min"
    return pd.DataFrame(rows, columns=list(TABLE_COLUMNS))


def load_script() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("apply_labels", SCRIPT)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def setup_processed(base: Path, table: pd.DataFrame | None = None) -> Path:
    processed = base / "data" / "processed"
    processed.mkdir(parents=True)
    (processed / "metadata.csv").write_text((fake_table() if table is None else table).to_csv(
        index=False, lineterminator="\n"), encoding="utf-8")
    return processed


def run(processed: Path, *args: str, configs: Path | None = None) -> tuple[int, str]:
    lines: list[str] = []
    argv = [*args] + ([] if configs is None else ["--configs-dir", str(configs)])
    code = load_script().main(argv, out=lines.append, processed_dir=processed)
    return code, "\n".join(lines)


def leaks(text: str, base: Path) -> list[str]:
    found = [s for s in {str(base), base.as_posix(), str(Path.home()), Path.home().as_posix()} if s in text]
    for user in {getpass.getuser(), os.environ.get("USERNAME", ""), os.environ.get("USER", "")} - {""}:
        if re.search(rf"(?<![A-Za-z]){re.escape(user)}(?![A-Za-z])", text, re.I):
            found.append(f"user name {user!r}")
    found += [m.group(0) for m in re.finditer(r"[A-Za-z]:[\\/]|\\|\.wav\b", text)]
    return found


def snapshot(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def by_label(df: pd.DataFrame) -> dict[str, pd.Series]:
    return {r["source_label"]: r for _, r in df.iterrows()}


# ============================================================================ the config
def test_config_matches_the_decided_table() -> None:
    m = real_mapping()
    assert list(m.target_states) == TARGET_STATES
    assert list(m.uncovered_states) == UNCOVERED
    assert set(m.uncovered_states.values()) == {"no source data in the public corpora"}
    got = {k: (e.state, e.arousal, e.valence, e.distress) for k, e in m.entries.items()}
    assert got == EXPECTED


def test_masked_values_are_explicit_nulls_in_the_yaml() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    raw = {k: v for block in read_config()["source_labels"].values() if block for k, v in block.items()}
    for label, (state, _, _, distress) in EXPECTED.items():
        assert set(raw[label]) == {"state", "arousal", "valence", "distress"}  # keys present, not omitted
        if state is None:
            assert raw[label]["state"] is None
        if distress is None:
            assert raw[label]["distress"] is None
    assert "docs/DATA.md Section 3" in text
    assert not re.search(r"state:\s*(?:masked|none|0)\b", text, re.I)  # never a placeholder name or 0


def test_every_documented_code_has_a_mapping_entry() -> None:
    """Coverage against the loaders' documented code tables (CREMA-D README, RAVDESS Zenodo)."""
    documented = {f"{CREMAD_PREFIX}:{c}" for c in CREMAD_EMOTIONS} | {f"{RAVDESS_PREFIX}:{c}" for c in RAVDESS_EMOTIONS}
    entries = set(real_mapping().entries)
    assert sorted(documented - entries) == [], "documented codes without a mapping entry"
    assert sorted(entries - documented) == [], "mapping entries for codes the loaders never produce"


def test_every_mapping_entry_targets_a_listed_state() -> None:
    cfg = read_config()
    targets = set(cfg["target_states"])
    states = {v["state"] for block in cfg["source_labels"].values() if block for v in block.values()}
    assert states - {None} <= targets
    assert targets == (states - {None}) | set(cfg["uncovered_states"])  # each state is mapped or listed uncovered
    bad = copy.deepcopy(cfg)
    bad["source_labels"]["crema_d"]["cremad:FEA"]["state"] = "worried"
    with pytest.raises(LabelError, match="not in target_states"):
        LabelMapping.from_config(bad)


def test_names_match_the_loss() -> None:
    from vaani.models.losses import TARGETS, supervised_contrastive_loss
    assert labels.TARGETS == TARGETS
    out = apply_mapping(fake_table(), real_mapping())
    for t in TARGETS:
        assert t in out.columns and f"{t}_available" in out.columns
    assert "state_available" in inspect.signature(supervised_contrastive_loss).parameters


@pytest.mark.parametrize("mutate, match", [
    (lambda c: c["source_labels"]["crema_d"]["cremad:ANG"].__setitem__("arousal", 1.5), r"\[-1, 1\]"),
    (lambda c: c["source_labels"]["ravdess"]["ravdess:02"].__setitem__("valence", -1.01), r"\[-1, 1\]"),
    (lambda c: c["source_labels"]["crema_d"]["cremad:ANG"].__setitem__("arousal", float("nan")), "finite"),
    (lambda c: c["source_labels"]["crema_d"]["cremad:ANG"].__setitem__("arousal", True), "finite number"),
    (lambda c: c["source_labels"]["crema_d"]["cremad:ANG"].__setitem__("distress", 2), "distress"),
    (lambda c: c["source_labels"]["crema_d"]["cremad:ANG"].__setitem__("distress", True), "distress"),
    (lambda c: c["source_labels"]["crema_d"]["cremad:ANG"].pop("valence"), "exactly the keys"),
    (lambda c: c["source_labels"]["crema_d"].__setitem__("ravdess:05", c["source_labels"]["ravdess"]["ravdess:05"]),
     "prefix|mapped twice"),
    (lambda c: c["source_labels"]["crema_d"].__setitem__("ANG", {"state": None, "arousal": 0, "valence": 0,
                                                                 "distress": 0}), "prefix"),
    (lambda c: c["source_labels"]["crema_d"]["cremad:ANG"].__setitem__("state", "evasive"), "uncovered but mapped"),
    (lambda c: c["uncovered_states"].pop("resigned"), "not listed in uncovered_states"),
    (lambda c: c.__setitem__("target_states", None), "target_states"),
    (lambda c: c.__setitem__("target_states", ["calm", "calm"]), "duplicates"),
], ids=["arousal>1", "valence<-1", "nan", "bool", "distress2", "distress_bool", "missing_key", "wrong_block",
        "no_prefix", "uncovered_mapped", "unlisted_state", "null_states", "dup_states"])
def test_invalid_configs_are_refused(mutate: Any, match: str) -> None:
    cfg = copy.deepcopy(read_config())
    mutate(cfg)
    with pytest.raises(LabelError, match=match):
        LabelMapping.from_config(cfg)


# ============================================================================ applying the mapping
def test_every_source_label_gets_its_values() -> None:
    out = apply_mapping(fake_table(), real_mapping())
    rows = by_label(out)
    assert set(rows) == set(EXPECTED)
    for label, (state, arousal, valence, distress) in EXPECTED.items():
        r = rows[label]
        assert (r["state"] if not pd.isna(r["state"]) else None) == state, label
        assert r["arousal"] == arousal and r["valence"] == valence, label
        assert (None if pd.isna(r["distress"]) else int(r["distress"])) == distress, label


def test_masked_values_are_null_and_flags_false() -> None:
    out = apply_mapping(fake_table(), real_mapping())
    for label, r in by_label(out).items():
        state, _, _, distress = EXPECTED[label]
        assert bool(r["state_available"]) is (state is not None)
        assert bool(r["distress_available"]) is (distress is not None)
        assert bool(r["arousal_available"]) and bool(r["valence_available"])
        if state is None:
            assert pd.isna(r["state"])
        if distress is None:
            assert pd.isna(r["distress"])
    for c in labels.AVAILABLE_COLUMNS:
        assert out[c].dtype == bool


def test_label_type_columns_are_exact() -> None:
    out = apply_mapping(fake_table(), real_mapping())
    assert set(out["label_type_arousal"]) == {"derived"}
    assert set(out["label_type_valence"]) == {"derived"}
    assert set(out["label_type_distress"]) == {"proxy"}
    added = [c for c in out.columns if c not in TABLE_COLUMNS]
    assert set(out["label_type_state"].dropna()) == {"mapped"}
    assert added == ["arousal", "valence", "distress", "label_type_state", "label_type_arousal", "label_type_valence",
                     "label_type_distress", "state_available", "arousal_available", "valence_available",
                     "distress_available"]


def test_label_type_state_is_mapped_where_a_state_exists_and_empty_where_masked(tmp_path: Path) -> None:
    out = apply_mapping(fake_table(), real_mapping())
    for label, r in by_label(out).items():
        state = EXPECTED[label][0]
        if state is None:
            assert pd.isna(r["label_type_state"]) and not bool(r["state_available"]), label
        else:
            assert r["label_type_state"] == "mapped" and bool(r["state_available"]), label
    assert list(out["label_type_state"].isna()) == list(out["state"].isna())
    assert labels.LABEL_TYPE_STATE == "mapped"
    doc = labels.__doc__ or ""
    assert "MAPPED ACTED-EMOTION CATEGORY" in doc and "NOT a human-rated state" in doc
    # in the written CSV: "mapped" or an explicit empty cell
    processed = setup_processed(tmp_path)
    assert run(processed)[0] == 0
    with (processed / "metadata_labelled.csv").open(encoding="utf-8", newline="") as fh:
        rows = {x["source_label"]: x for x in csv.DictReader(fh)}
    assert rows["cremad:FEA"]["label_type_state"] == "mapped" and rows["ravdess:02"]["label_type_state"] == "mapped"
    for masked in ("cremad:HAP", "cremad:DIS", "ravdess:03", "ravdess:07", "ravdess:08"):
        assert rows[masked]["label_type_state"] == "" and rows[masked]["state"] == ""


def test_arousal_and_valence_in_range() -> None:
    out = apply_mapping(fake_table(), real_mapping())
    for c in ("arousal", "valence"):
        assert out[c].notna().all() and out[c].between(-1.0, 1.0).all()
        assert out[c].dtype == "float64"


def test_rows_columns_and_flags_are_unchanged() -> None:
    table = fake_table()
    before = table.copy()
    out = apply_mapping(table, real_mapping())
    pd.testing.assert_frame_equal(table, before)  # input untouched
    assert len(out) == len(table)  # no row dropped
    assert list(out["clip_id"]) == sorted(table["clip_id"])
    merged = out.set_index("clip_id")
    assert set(merged.index) == set(table["clip_id"])
    for c in TABLE_COLUMNS:
        if c not in ("state", "clip_id"):
            assert (merged[c] == table.set_index("clip_id")[c].loc[merged.index]).all(), c
    assert merged.loc[table.loc[0, "clip_id"], "flags"] == "readme_note: fake note | duration_below_min"


def test_intensity_is_not_used() -> None:
    a = fake_table()
    b = a.copy()
    b["intensity"] = "Low"
    cols = list(labels.LABEL_COLUMNS)
    pd.testing.assert_frame_equal(apply_mapping(a, real_mapping())[cols], apply_mapping(b, real_mapping())[cols])


def test_unmapped_label_fails_and_names_the_label() -> None:
    table = fake_table(["cremad:ANG", "cremad:XYZ", "ravdess:09"])
    with pytest.raises(UnmappedLabelError) as exc:
        apply_mapping(table, real_mapping())
    msg = str(exc.value)
    assert "cremad:XYZ" in msg and "ravdess:09" in msg and "fake/" not in msg and ".wav" not in msg


def test_missing_source_label_fails() -> None:
    table = fake_table(["cremad:ANG", "cremad:SAD"])
    table.loc[1, "source_label"] = ""
    with pytest.raises(UnmappedLabelError, match="no source_label"):
        apply_mapping(table, real_mapping())


def test_already_labelled_input_is_refused() -> None:
    table = fake_table()
    table.loc[0, "state"] = "calm"
    with pytest.raises(LabelError, match="state column must be empty"):
        apply_mapping(table, real_mapping())
    again = apply_mapping(fake_table(), real_mapping())
    with pytest.raises(LabelError):
        apply_mapping(again, real_mapping())


# ============================================================================ the script
def test_script_writes_the_labelled_table_and_summary(tmp_path: Path) -> None:
    processed = setup_processed(tmp_path)
    source_before = (processed / "metadata.csv").read_bytes()
    code, out = run(processed)
    assert code == 0, out
    assert (processed / "metadata.csv").read_bytes() == source_before  # never overwritten
    assert sorted(p.name for p in processed.iterdir()) == ["metadata.csv", "metadata_labelled.csv"]
    # fake table: one row per label -> calm 3, stressed 2, angry 2, distressed 2, others 0, no state 5
    for state, n in (("calm", 3), ("stressed", 2), ("angry", 2), ("evasive", 0), ("distressed", 2),
                     ("resigned", 0), ("cooperative", 0), ("no state", 5)):
        assert re.search(rf"^\s+{state}\s+{n}$", out, re.M), (state, out)
    assert "distress (proxy): 1: 4, 0: 7, masked: 3" in out
    assert "uncovered states (no source data, not mapped): evasive, resigned, cooperative" in out
    assert "rows written: 14 to data/processed/metadata_labelled.csv" in out
    assert leaks(out, tmp_path) == []


def test_output_has_empty_cells_and_is_sorted(tmp_path: Path) -> None:
    processed = setup_processed(tmp_path)
    assert run(processed)[0] == 0
    with (processed / "metadata_labelled.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["clip_id"] for r in rows] == sorted(r["clip_id"] for r in rows)
    r = {x["source_label"]: x for x in rows}
    assert r["cremad:DIS"]["state"] == "" and r["cremad:DIS"]["distress"] == ""
    assert r["cremad:DIS"]["state_available"] == "False" and r["cremad:DIS"]["distress_available"] == "False"
    assert r["cremad:SAD"]["state"] == "distressed" and r["cremad:SAD"]["distress"] == "1"
    assert r["cremad:SAD"]["arousal"] == "-0.4" and r["cremad:SAD"]["label_type_distress"] == "proxy"
    assert r["cremad:ANG"]["intensity"] == "" and r["cremad:ANG"]["split"] == ""  # empty input cells stay empty
    text = (processed / "metadata_labelled.csv").read_text(encoding="utf-8")
    assert not re.search(r"(?:^|,)(?:nan|NaN|None|<NA>)(?:,|$)", text, re.M)


def test_two_runs_give_a_byte_identical_file(tmp_path: Path) -> None:
    processed = setup_processed(tmp_path)
    assert run(processed)[0] == 0
    first = (processed / "metadata_labelled.csv").read_bytes()
    assert run(processed, "--overwrite")[0] == 0
    assert (processed / "metadata_labelled.csv").read_bytes() == first
    assert b"\r\n" not in first


@pytest.mark.parametrize("out_arg", ["metadata.csv", "../labelled.csv", "sub/labelled.csv", "labelled.txt",
                                     "OTHER_ABSOLUTE"])
def test_other_output_folders_are_refused(tmp_path: Path, out_arg: str) -> None:
    processed = setup_processed(tmp_path)
    if out_arg == "OTHER_ABSOLUTE":
        out_arg = str(tmp_path / "elsewhere" / "labelled.csv")
    before = snapshot(tmp_path)
    code, out = run(processed, "--out", out_arg)
    assert code == 2 and "refused" in out
    assert snapshot(tmp_path) == before
    assert leaks(out, tmp_path) == []


def test_metadata_csv_is_never_overwritten_even_with_overwrite(tmp_path: Path) -> None:
    processed = setup_processed(tmp_path)
    before = snapshot(tmp_path)
    code, out = run(processed, "--out", "metadata.csv", "--overwrite")
    assert code == 2 and "never metadata.csv" in out and snapshot(tmp_path) == before


def test_overwrite_is_refused_unless_asked(tmp_path: Path) -> None:
    processed = setup_processed(tmp_path)
    (processed / "metadata_labelled.csv").write_text("old", encoding="utf-8")
    code, out = run(processed)
    assert code == 2 and "--overwrite" in out
    assert (processed / "metadata_labelled.csv").read_text(encoding="utf-8") == "old"
    assert run(processed, "--overwrite")[0] == 0
    assert (processed / "metadata_labelled.csv").read_text(encoding="utf-8").startswith("clip_id,")


def test_missing_input_exits_2(tmp_path: Path) -> None:
    processed = tmp_path / "data" / "processed"
    code, out = run(processed)
    assert code == 2 and "not found" in out and "build_metadata" in out
    assert leaks(out, tmp_path) == [] and not processed.exists()


def test_unmapped_label_in_the_input_exits_1(tmp_path: Path) -> None:
    processed = setup_processed(tmp_path, fake_table(["cremad:ANG", "cremad:XYZ"]))
    code, out = run(processed)
    assert code == 1 and "cremad:XYZ" in out and not (processed / "metadata_labelled.csv").exists()


def test_invalid_mapping_config_exits_2(tmp_path: Path) -> None:
    processed = setup_processed(tmp_path)
    cfg = read_config()
    cfg["target_states"] = None
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "states_mapping.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    code, out = run(processed, configs=configs)
    assert code == 2 and "target_states" in out and not (processed / "metadata_labelled.csv").exists()


def test_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        load_script().main(["--help"])
    assert exc.value.code == 0
    text = capsys.readouterr().out
    assert "--overwrite" in text and "metadata_labelled.csv" in text
