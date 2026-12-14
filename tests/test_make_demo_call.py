"""scripts/make_demo_call.py lead-in rule (D4b). SYNTHETIC audio generated here; no dataset read."""

from __future__ import annotations

import csv
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_demo_call", ROOT / "scripts" / "make_demo_call.py")
M = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("make_demo_call", M)  # dataclasses look the module up while it loads
_spec.loader.exec_module(M)

SR = M.SR


def _rule() -> M.WindowRule:
    return M.window_rule(ROOT)  # the engine's real window / VAD settings (read only)


def _tone(seconds: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _quiet(seconds: float) -> np.ndarray:
    return (np.random.default_rng(0).standard_normal(int(seconds * SR)) * M.GAP_RMS).astype(np.float32)


def test_voiced_windows_follows_the_engine_rule():
    rule = _rule()
    assert rule.window_samples == 3 * SR and rule.hop_samples == SR
    # 2 s of tone, then 3 s of near-silence: windows end at 3, 4, 5 s; voiced fraction 2/3, ~1/3, 0
    audio = np.concatenate([_tone(2.0), _quiet(3.0)])
    assert M.voiced_windows(audio, rule) == (2 if rule.min_voiced_fraction <= 0.33 else 1)
    assert M.voiced_windows(_quiet(10.0), rule) == 0
    assert M.voiced_windows(_tone(2.5), rule) == 0  # shorter than one window: no full window


def test_choose_lead_adds_sentences_until_enough_voiced_seconds_and_is_reproducible():
    rule = _rule()
    clips = {f"s{i}": _tone(2.0) for i in range(8)}
    got = M.choose_lead(sorted(clips), clips.__getitem__, np.random.default_rng(1), 7, rule, 6.0)
    assert got is not None
    chosen, lead, nv = got
    assert nv * rule.hop_s >= 6.0
    # minimal: without its last sentence the lead-in would be too short
    shorter = M.join([clips[s] for s in chosen[:-1]], M.gap_rng(7), trailing_gap=True)
    assert M.voiced_windows(shorter, rule) * rule.hop_s < 6.0
    # the same seed gives the same sentences and bit-identical audio (gap noise included)
    again = M.choose_lead(sorted(clips), clips.__getitem__, np.random.default_rng(1), 7, rule, 6.0)
    assert again[0] == chosen and np.array_equal(again[1], lead)
    assert np.array_equal(M.join([clips[s] for s in chosen], M.gap_rng(7), trailing_gap=True), lead)


def _fake_root(tmp: Path) -> Path:
    """A synthetic repo tree: real configs (copied, read only), fake splits, metadata and 16 kHz clips."""
    root = tmp / "repo"
    (root / "configs").mkdir(parents=True)
    for name in ("data.yaml", "model.yaml", "streaming.yaml"):
        shutil.copyfile(ROOT / "configs" / name, root / "configs" / name)
    cfg = yaml.safe_load((root / "configs" / "data.yaml").read_text(encoding="utf-8"))
    paths = cfg["paths"]
    raw = root / paths["raw_dir"] / cfg["datasets"]["crema_d"]["root"]
    raw.mkdir(parents=True)
    (root / paths["splits_dir"]).mkdir(parents=True, exist_ok=True)
    (root / paths["metadata_csv"]).parent.mkdir(parents=True, exist_ok=True)
    meta, splits = [], {"test": [], "train": [], "val": []}
    # D4e: demo calls come from VALIDATION speakers only; a test-split speaker must be refused
    spk = {"cremad:9001": "val", "cremad:9002": "val", "cremad:8001": "train", "cremad:8002": "test"}
    sents = [f"cremad:S{i:02d}" for i in range(12)]
    rng = np.random.default_rng(0)
    for s, split in spk.items():
        for j, sent in enumerate(sents):
            for lab in ("NEU", "FEA", "SAD"):
                cid = f"{s}_{j}_{lab}"
                rel = f"{cid.replace(':', '_')}.wav"
                if split == "val":
                    x = (0.2 * np.sin(2 * np.pi * (150 + 10 * j) * np.arange(int(2.5 * SR)) / SR)
                         + 0.01 * rng.standard_normal(int(2.5 * SR))).astype(np.float32)
                    soundfile.write(str(raw / rel), x, SR, subtype="PCM_16")
                meta.append({"clip_id": cid, "path": rel, "speaker_id": s, "gender": "female", "sentence_id": sent,
                             "source_label": f"cremad:{lab}", "intensity": "Unspecified", "flags": ""})
                splits[split].append({"clip_id": cid, "speaker_id": s})
    for split, rows in splits.items():
        _write_csv(root / paths["splits_dir"] / f"{split}_crema_d.csv", rows)
    _write_csv(root / paths["metadata_csv"], meta)
    return root


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _pcm16(x: np.ndarray, tmp: Path) -> np.ndarray:
    p = tmp / "q.wav"
    soundfile.write(str(p), x, SR, subtype="PCM_16")
    return soundfile.read(str(p), dtype="float32")[0]


@pytest.mark.parametrize("lead", [["--lead-sentences", "4"], []], ids=["four_sentences", "voiced_rule"])
def test_builder_and_diagnostic_build_identical_calls_for_a_speaker(tmp_path: Path, lead: list[str]) -> None:
    root = _fake_root(tmp_path)
    assert M.main(["--speaker", "cremad:9002", "--no-scenes", *lead], root=root) == 0
    files = {c: soundfile.read(str(root / "demo" / "calls" / f"call_{c}_{e}.wav"), dtype="float32")[0]
             for c, e, _ in M.CALLS}
    # the diagnostic's path: every speaker of the split, another speaker built first
    inp = M.read_inputs("val", root)
    rule = M.window_rule(root)
    n = 4 if lead else None
    other = M.build_calls("cremad:9001", M.speaker_clips(inp, "cremad:9001"), inp.raw_root, 1234, rule,
                          lead_sentences=n)
    b = M.build_calls("cremad:9002", M.speaker_clips(inp, "cremad:9002"), inp.raw_root, 1234, rule,
                      lead_sentences=n)
    assert other is not None and b is not None
    for c in files:
        assert np.array_equal(_pcm16(b.calls[c], tmp_path), files[c])
    if lead:
        assert len(b.lead) == 4
    # a rebuild of the same speaker gives the same sentences and samples
    again = M.build_calls("cremad:9002", M.speaker_clips(inp, "cremad:9002"), inp.raw_root, 1234, rule,
                          lead_sentences=n)
    assert (again.lead, again.targets) == (b.lead, b.targets)
    assert all(np.array_equal(again.calls[c], b.calls[c]) for c in b.calls)
    # neutral orders: 3 distinct orders of the same 8 sentences, the first is call A's order
    orders = M.neutral_orders(b, 1234)
    assert len(orders) == 3 and len({tuple(o) for o in orders}) == 3
    assert orders[0] == [*b.lead, *b.targets] and all(sorted(o) == sorted(orders[0]) for o in orders)
    assert np.array_equal(M.neutral_call(b, orders[0], 1234), b.calls["a"])
    assert orders == M.neutral_orders(again, 1234)


def test_builder_refuses_a_speaker_from_another_split(tmp_path: Path) -> None:
    root = _fake_root(tmp_path)
    for spk in ("cremad:8002", "cremad:8001"):  # a TEST-split and a TRAIN-split speaker
        assert M.main(["--speaker", spk, "--no-scenes"], root=root) == 2
    assert not (root / "demo" / "calls").exists() or not any((root / "demo" / "calls").iterdir())


def test_speaker_number_is_the_anonymous_validation_numbering(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    root = _fake_root(tmp_path)
    inp = M.read_inputs("val", root)
    assert M.speaker_pool(inp) == ["cremad:9001", "cremad:9002"]  # id order, train/test speakers excluded
    assert M.main(["--val-speaker-number", "2", "--no-scenes", "--lead-sentences", "4"], root=root) == 0
    out = capsys.readouterr().out
    assert "speaker: V02 (validation speaker 2 of 2" in out
    assert not any(s in out for s in ("cremad:9001", "cremad:9002", "cremad:8001", "cremad:8002"))  # no speaker id
    by_number = {c: soundfile.read(str(root / "demo" / "calls" / f"call_{c}_{e}.wav"), dtype="float32")[0]
                 for c, e, _ in M.CALLS}
    assert M.main(["--speaker", "cremad:9002", "--no-scenes", "--lead-sentences", "4", "--overwrite"], root=root) == 0
    for c, e, _ in M.CALLS:
        assert np.array_equal(soundfile.read(str(root / "demo" / "calls" / f"call_{c}_{e}.wav"), dtype="float32")[0],
                              by_number[c])
    for bad in ("0", "3"):
        assert M.main(["--val-speaker-number", bad, "--no-scenes", "--overwrite"], root=root) == 2


def test_choose_lead_refuses_rather_than_repeating_sentences():
    rule = _rule()
    clips = {f"s{i}": _tone(1.0) for i in range(2)}
    assert M.choose_lead(sorted(clips), clips.__getitem__, np.random.default_rng(1), 7, rule, 12.0) is None
