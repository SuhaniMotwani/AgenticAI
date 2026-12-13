"""Training data pipeline (src/vaani/training/pipeline.py) on FAKE data in temporary folders.

The labelled table is made by the real labels code (apply_mapping on a fake metadata table with
the real configs/states_mapping.yaml); split CSVs, waveforms (synthetic sines), features and the
augmenter are fakes. Nothing under data/ is read.
"""

from __future__ import annotations

import getpass
import io
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from vaani.data.tables import TABLE_COLUMNS
from vaani.models.heads import HeadOutputs
from vaani.models.losses import MultiTaskLoss
from vaani.training import pipeline as P
from vaani.training.labels import LabelMapping, apply_mapping
from vaani.training.pipeline import (
    BranchB,
    PipelineConfigError,
    PipelineError,
    PipelineSettings,
    TrainingPipeline,
    class_weights,
    state_indices,
    window_specs,
)

ROOT = Path(__file__).resolve().parents[1]
SR = 1000  # test-only sample rate (fake configs): 3 s window = 3000 samples, 1 s hop = 1000
TRAIN_SPK = [f"cremad:{1001 + i}" for i in range(8)]
VAL_SPK = ["cremad:1009", "cremad:1010"]
TEST_SPK = ["cremad:1011", "cremad:1012"]
ALL_EMO = ("ANG", "FEA", "SAD", "NEU", "HAP", "DIS")
VALTEST_EMO = ("ANG", "NEU", "HAP", "DIS")
STATES = ["calm", "stressed", "angry", "evasive", "distressed", "resigned", "cooperative"]
EXCLUDED_CLIP = "cremad:1003_s0_FEA"


# ============================================================================ fakes
def fake_table() -> pd.DataFrame:
    """Labelled table via the REAL apply_mapping. Train speakers 1001/1002 have no SAD clips;
    val/test speakers only ANG, NEU, HAP, DIS (so all-split counts differ from train counts)."""
    rows = []
    for i, spk in enumerate(TRAIN_SPK + VAL_SPK + TEST_SPK):
        actor = spk.split(":")[1]
        emos = ALL_EMO if spk in TRAIN_SPK else VALTEST_EMO
        for sent in ("s0", "s1"):
            for emo in emos:
                if spk in ("cremad:1001", "cremad:1002") and emo == "SAD":
                    continue
                row = {c: "" for c in TABLE_COLUMNS}
                row.update(clip_id=f"cremad:{actor}_{sent}_{emo}", path=f"AudioWAV/{actor}_{sent}_{emo}.wav",
                           dataset="crema_d", speaker_id=spk, speaker=spk, gender="male" if i % 2 else "female",
                           age=str(22 + 4 * i), sentence_id=f"cremad:{sent}", source_label=f"cremad:{emo}")
                rows.append(row)
    raw = pd.DataFrame(rows, columns=list(TABLE_COLUMNS))
    mapping = LabelMapping.from_config(yaml.safe_load((ROOT / "configs" / "states_mapping.yaml").read_text("utf-8")))
    labelled = apply_mapping(raw, mapping)
    # as the pipeline reads it from CSV: strings, empty cells for missing values
    return pd.read_csv(io.StringIO(labelled.to_csv(index=False, na_rep="")), dtype=str, keep_default_na=False)


def write_splits(d: Path, table: pd.DataFrame, overrides: dict[str, list[tuple[str, str]]] | None = None) -> None:
    d.mkdir(parents=True, exist_ok=True)
    by = {"train": TRAIN_SPK, "val": VAL_SPK, "test": TEST_SPK}
    for part, spks in by.items():
        sel = table[table["speaker_id"].isin(spks) & (table["clip_id"] != EXCLUDED_CLIP)]
        rows = list(zip(sel["clip_id"], sel["speaker_id"]))
        rows += (overrides or {}).get(part, [])
        pd.DataFrame(sorted(rows), columns=["clip_id", "speaker_id"]).to_csv(d / f"{part}_crema_d.csv", index=False)
    pd.DataFrame({"clip_id": [EXCLUDED_CLIP], "reason": ["readme_note: fake"]}).to_csv(d / "excluded.csv",
                                                                                       index=False)


def configs(**overrides: Any) -> dict[str, dict[str, Any]]:
    cfg = {
        "data": {"audio": {"sample_rate_hz": SR}, "subgroups": {"age_band_edges": [30, 50]},
                 "datasets": {"crema_d": {"enabled": True}, "ravdess": {"enabled": None}}},
        "model": {"window": {"length_s": 3, "hop_s": 1}},
        "train": {"seeds": [11, 12], "class_weighting": "inverse_frequency", "batch_size": 4,
                  "contrastive": {"sentences_per_batch": 1, "affects_per_sentence": 2, "clips_per_affect": 2},
                  "augmentation": {"telephony_prob": None},
                  # test values: 32 no-state train clips, 3 x 4 = 12 per epoch (epochs 0 and 1 are disjoint)
                  "epoch": {"state_batches_per_epoch": 5, "no_state_batches_per_epoch": 3}},
        "states_mapping": {"target_states": list(STATES)},
        "telephony": {"apply": {"train_augmentation_prob": 0.5}},
    }
    for k, v in overrides.items():
        *parents, last = k.split("__")
        node = cfg
        for p in parents:
            node = node[p]
        node[last] = v
    return cfg


def settings(seed: int = 11, **overrides: Any) -> PipelineSettings:
    return PipelineSettings.from_configs(seed=seed, **configs(**overrides))


def wave(clip: dict[str, Any]) -> np.ndarray:
    """Synthetic sine; length 2.5 s .. 5.5 s depending on the clip (some shorter than a window)."""
    n = int(SR * (2.5 + (sum(map(ord, clip["clip_id"])) % 4)))
    return (0.1 * np.sin(2 * np.pi * 50 * np.arange(n) / SR)).astype(np.float32)


def features(clip: dict[str, Any], windows: Any) -> BranchB:
    n = len(windows)
    missing = np.zeros((n, 3), dtype=bool)
    missing[[w.padded for w in windows]] = True  # a window the cache would not have
    return BranchB(np.zeros((n, 3), dtype=np.float32), missing, np.ones(n, dtype=bool))


class FakeAugmenter:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, audio: np.ndarray, sr: int, clip_id: str) -> tuple[np.ndarray, str]:
        self.calls.append(clip_id)
        return audio * 0.5, "g711_mulaw"


def build(tmp_path: Path, s: PipelineSettings | None = None, table: pd.DataFrame | None = None,
          augmenter: FakeAugmenter | None = None, write: bool = True) -> TrainingPipeline:
    t = fake_table() if table is None else table
    if write:
        write_splits(tmp_path / "splits", t)
    return TrainingPipeline(t, tmp_path / "splits", s or settings(), features=features, waveforms=wave,
                            augmenter=augmenter or FakeAugmenter(), codec_classes=("g711_alaw", "g711_mulaw"))


def all_val(pipe: TrainingPipeline, part: str = "val") -> list[Any]:
    return list(pipe.batches(part))


# ============================================================================ labels
def test_state_index_follows_target_states_order(tmp_path: Path) -> None:
    reordered = ["angry", "cooperative", "distressed", "calm", "evasive", "resigned", "stressed"]
    for states in (STATES, reordered):
        pipe = build(tmp_path / "_".join(states[:2]), settings(states_mapping__target_states=states))
        for b in all_val(pipe):
            for k, cid in enumerate(b.clip_ids):
                state = pipe.clips.set_index("clip_id").at[cid, "state"]
                expect = -1 if state is None else states.index(state)
                assert int(b.labels.state[k]) == expect, (states, cid)
    assert state_indices(["angry", None, "calm"], reordered).tolist() == [0, -1, 3]


def test_masked_state_keeps_arousal_valence_and_distress(tmp_path: Path) -> None:
    pipe = build(tmp_path)
    seen = set()
    for b in all_val(pipe):
        lab, av = b.labels, b.labels.available
        for k, cid in enumerate(b.clip_ids):
            emo = cid.rsplit("_", 1)[1]
            if emo == "HAP":  # no state, distress 0 (table: +0.6 / +0.8 / 0)
                assert not av["state"][k] and int(lab.state[k]) == -1
                assert av["arousal"][k] and av["valence"][k] and av["distress"][k]
                assert lab.arousal[k].item() == pytest.approx(0.6) and lab.valence[k].item() == pytest.approx(0.8)
                assert lab.distress[k].item() == 0.0
                seen.add(emo)
            if emo == "DIS":  # no state, distress masked (+0.3 / -0.7 / masked)
                assert not av["state"][k] and not av["distress"][k] and torch.isnan(lab.distress[k])
                assert av["arousal"][k] and lab.valence[k].item() == pytest.approx(-0.7)
                seen.add(emo)
            if emo == "ANG":
                assert av["state"][k] and av["distress"][k] and lab.distress[k].item() == 0.0
    assert seen == {"HAP", "DIS"}


def test_label_types_reach_the_batch(tmp_path: Path) -> None:
    pipe = build(tmp_path)
    b = next(iter(pipe.batches("val")))
    assert set(b.label_types) == {"arousal", "valence", "state", "distress"}
    for k, cid in enumerate(b.clip_ids):
        has_state = bool(b.labels.available["state"][k])
        assert b.label_types["state"][k] == ("mapped" if has_state else "")
        assert b.label_types["arousal"][k] == "derived" and b.label_types["valence"][k] == "derived"
        assert b.label_types["distress"][k] == "proxy"
    for t in ("arousal", "valence", "state", "distress"):
        assert b.labels.non_real[t].all()  # mapped / derived / proxy: none is human-rated


def test_labels_work_with_the_real_loss(tmp_path: Path) -> None:
    pipe = build(tmp_path)
    cw = class_weights(pipe.clips, pipe.settings)
    loss = MultiTaskLoss({"arousal_ccc": 1.0, "valence_ccc": 1.0, "state_ce": 1.0, "distress_bce": 1.0},
                         cw.weights, distress_pos_weight=1.0)
    b = next(iter(pipe.batches("val")))
    n = b.labels.batch_size
    out = HeadOutputs(torch.zeros(n), torch.zeros(n), torch.zeros(n, len(STATES)), torch.zeros(n))
    assert torch.isfinite(loss(out, b.labels).total)


# ============================================================================ class weights
def test_class_weights_use_train_only_and_uncovered_states_get_one(tmp_path: Path) -> None:
    pipe = build(tmp_path)
    cw = class_weights(pipe.clips, pipe.settings)
    # train: 8 speakers x 2 sentences -> angry 16, stressed 16 - 1 excluded = 15, calm 16,
    # distressed 16 - 4 (1001/1002 have no SAD) = 12; N = 59, K = 4 -> w = 59 / (4 n)
    assert dict(cw.train_counts) == {"calm": 16, "stressed": 15, "angry": 16, "evasive": 0, "distressed": 12,
                                     "resigned": 0, "cooperative": 0}
    expected = [59 / 64, 59 / 60, 59 / 64, 1.0, 59 / 48, 1.0, 1.0]
    assert cw.weights == pytest.approx(expected)
    assert cw.uncovered == ("evasive", "resigned", "cooperative")
    lines = "\n".join(pipe.summary_lines())
    assert "uncovered states (weight 1.0): evasive, resigned, cooperative" in lines


def test_class_weighting_null_is_refused(tmp_path: Path) -> None:
    pipe = build(tmp_path, settings(train__class_weighting=None))
    with pytest.raises(PipelineConfigError, match="class_weighting"):
        class_weights(pipe.clips, pipe.settings)
    assert any("class weights: not computed" in line for line in pipe.summary_lines())


# ============================================================================ refusals
@pytest.mark.parametrize("case, match", [
    ("clip_in_two", "more than one partition"),
    ("speaker_in_two", "speakers in more than one partition"),
    ("missing_clip", "missing from the labelled table"),
    ("excluded_in_partition", "excluded clips in a partition"),
    ("wrong_speaker", "speaker_id differs"),
])
def test_refusals(tmp_path: Path, case: str, match: str) -> None:
    t = fake_table()
    d = tmp_path / "splits"
    if case == "clip_in_two":
        write_splits(d, t, {"val": [("cremad:1001_s0_ANG", "cremad:1001")]})
    elif case == "speaker_in_two":
        # move one val clip into train (its speaker is then in train and val)
        write_splits(d, t)
        val = pd.read_csv(d / "val_crema_d.csv", dtype=str)
        moved, val = val.iloc[:1], val.iloc[1:]
        val.to_csv(d / "val_crema_d.csv", index=False)
        pd.concat([pd.read_csv(d / "train_crema_d.csv", dtype=str), moved]).to_csv(d / "train_crema_d.csv", index=False)
    elif case == "missing_clip":
        write_splits(d, t, {"test": [("cremad:9999_s0_ANG", "cremad:9999")]})
    elif case == "excluded_in_partition":
        write_splits(d, t, {"train": [(EXCLUDED_CLIP, "cremad:1003")]})
    elif case == "wrong_speaker":
        write_splits(d, t, {"test": [("cremad:1001_s1_NEU", "cremad:1011")]})
        tr = pd.read_csv(d / "train_crema_d.csv", dtype=str)
        tr[tr["clip_id"] != "cremad:1001_s1_NEU"].to_csv(d / "train_crema_d.csv", index=False)
    with pytest.raises(PipelineError, match=match):
        build(tmp_path, table=t, write=False)


def test_missing_split_files_and_crosscorpus_conflict(tmp_path: Path) -> None:
    t = fake_table()
    write_splits(tmp_path / "splits", t)
    (tmp_path / "splits" / "test_crema_d.csv").unlink()
    with pytest.raises(PipelineError, match="missing split files"):
        build(tmp_path, table=t, write=False)
    write_splits(tmp_path / "splits", t)
    (tmp_path / "splits" / "crosscorpus_crema_d.csv").write_text("clip_id,speaker_id\n", encoding="utf-8")
    with pytest.raises(PipelineError, match="both a crosscorpus file"):
        build(tmp_path, table=t, write=False)


def test_partitions_limit_the_split_files_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    t = fake_table()
    write_splits(tmp_path / "splits", t)
    opened: list[str] = []
    real_open = builtins.open

    def spy(file: Any, *a: Any, **k: Any) -> Any:
        opened.append(Path(str(file)).name)
        return real_open(file, *a, **k)

    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(io, "open", spy)
    (tmp_path / "splits" / "test_crema_d.csv").unlink()  # not needed, not looked for
    pipe = TrainingPipeline(t, tmp_path / "splits", settings(), features=features, waveforms=wave,
                            augmenter=FakeAugmenter(), codec_classes=("g711_alaw", "g711_mulaw"),
                            partitions=("val", "train"))
    assert "train_crema_d.csv" in opened and "val_crema_d.csv" in opened
    assert not [n for n in opened if n.startswith("test_")]
    assert pipe.partitions == ("train", "val") and pipe.positions("test") == [] and pipe.plans("test") == []
    assert set(pipe.clips["split"]) == {"train", "val"}
    with pytest.raises(ValueError, match="partitions"):
        TrainingPipeline(t, tmp_path / "splits", settings(), features=features, waveforms=wave, partitions=("dev",))


def test_telephony_augmenter_class_pickles() -> None:
    import pickle

    aug = P.TelephonyAugmenter(simulator="placeholder")  # the simulator itself needs ffmpeg; only pickling is checked
    assert pickle.loads(pickle.dumps(aug)).simulator == "placeholder"


def test_state_not_in_target_states_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PipelineError, match="not in states_mapping.yaml target_states"):
        build(tmp_path, settings(states_mapping__target_states=["calm", "angry"]))


# ============================================================================ augmentation
def test_augmentation_only_on_train(tmp_path: Path) -> None:
    aug = FakeAugmenter()
    pipe = build(tmp_path, augmenter=aug)
    for part in ("val", "test"):
        for b in pipe.batches(part):
            assert not any(b.augmented)
            assert not b.adversary.available["codec"].any()
    assert aug.calls == []
    train = [b for b in pipe.batches("train", epoch=0)]
    flags = [a for b in train for a in b.augmented]
    assert any(flags) and not all(flags)  # p = 0.5
    assert len(aug.calls) == sum(flags)
    for b in train:  # codec target only for augmented clips
        per_window = torch.tensor([b.augmented[i] for i in b.window_clip.tolist()])
        assert torch.equal(b.adversary.available["codec"], per_window)


class AudioProvider:
    """needs_audio provider: z = (sum of |audio| it was given, number of real samples)."""

    needs_audio = True

    def __call__(self, clip: dict[str, Any], windows: Any, *, audio: np.ndarray, mask: np.ndarray) -> BranchB:
        n = len(windows)
        assert audio.shape == mask.shape == (n, 3000) and mask.dtype == bool
        z = np.stack([np.abs(audio).sum(1), mask.sum(1)], axis=1).astype(np.float32)
        return BranchB(z, np.zeros((n, 2), dtype=bool), np.ones(n, dtype=bool))


def test_audio_feature_provider_sees_the_same_augmented_audio_as_the_model(tmp_path: Path) -> None:
    t = fake_table()
    write_splits(tmp_path / "splits", t)
    pipe = TrainingPipeline(t, tmp_path / "splits", settings(), features=AudioProvider(), waveforms=wave,
                            augmenter=FakeAugmenter(), codec_classes=("g711_alaw", "g711_mulaw"))
    batches = list(pipe.batches("train")) + list(pipe.batches("val"))
    assert any(any(b.augmented) for b in batches)  # FakeAugmenter halves the audio
    for b in batches:
        # sum |x| of a 0.1-amplitude sine is ~190 per full window; halving by the augmenter is easy to see
        assert torch.allclose(b.inputs["z"][:, 0], b.inputs["waveform"].abs().sum(1), rtol=1e-4)
        assert torch.equal(b.inputs["z"][:, 1], b.inputs["waveform_mask"].sum(1).float())


def test_augmentation_probability_zero_and_null(tmp_path: Path) -> None:
    aug = FakeAugmenter()
    pipe = build(tmp_path, settings(telephony__apply__train_augmentation_prob=0.0), augmenter=aug)
    assert not any(a for b in pipe.batches("train") for a in b.augmented) and aug.calls == []
    pipe = build(tmp_path, settings(telephony__apply__train_augmentation_prob=None))
    with pytest.raises(PipelineConfigError, match="apply.train_augmentation_prob"):
        next(iter(pipe.batches("train")))
    assert len(list(pipe.batches("val"))) > 0  # val/test do not need it


# ============================================================================ batches and windows
def test_train_uses_the_matched_text_sampler_and_keeps_no_state_clips(tmp_path: Path) -> None:
    pipe = build(tmp_path)
    plans = pipe.plans("train", 0)
    matched = [p for p in plans if p.matched_text]
    assert matched and all(len(p.positions) == 4 for p in matched)  # 1 sentence x 2 states x 2 clips
    for p in matched:
        rows = pipe.clips.iloc[list(p.positions)]
        assert rows["sentence_id"].nunique() == 1 and rows["state"].nunique() == 2
    no_state = {i for i in pipe.positions("train") if pipe.clips.at[i, "state"] is None}
    extra = {pos for p in plans if not p.matched_text for pos in p.positions}
    assert len(extra) == 12 and extra <= no_state  # 3 batches x 4 clips, without replacement
    # HAP / DIS training clips still reach a batch: the rotation covers all 32 within 3 epochs
    covered = {pos for e in range(3) for p in pipe.plans("train", e) if not p.matched_text for pos in p.positions}
    assert covered == no_state
    assert all(pipe.clips.at[i, "split"] == "train" for p in plans for i in p.positions)


# ---------------------------------------------------------------------------- epoch composition
def _no_state(pipe: TrainingPipeline) -> set[int]:
    return {i for i in pipe.positions("train") if pipe.clips.at[i, "state"] is None}


@pytest.mark.parametrize("n_state, n_none", [(5, 3), (1, 0), (7, 8)])
def test_epoch_has_exactly_the_configured_state_and_no_state_batches(tmp_path: Path, n_state: int,
                                                                     n_none: int) -> None:
    pipe = build(tmp_path, settings(train__epoch={"state_batches_per_epoch": n_state,
                                                  "no_state_batches_per_epoch": n_none}))
    no_state = _no_state(pipe)
    for epoch in (0, 1, 2):
        plans = pipe.plans("train", epoch)
        state = [p for p in plans if p.matched_text]
        extra = [p for p in plans if not p.matched_text]
        assert (len(state), len(extra)) == (n_state, n_none)
        assert all(len(p.positions) == 4 for p in plans)  # full batches only
        assert all(pipe.clips.at[i, "state"] is not None for p in state for i in p.positions)
        assert all(i in no_state for p in extra for i in p.positions)


def test_no_state_batches_are_interleaved_evenly_not_appended(tmp_path: Path) -> None:
    pipe = build(tmp_path)  # 5 state + 3 no-state batches
    for epoch in (0, 1):
        kinds = "".join("S" if p.matched_text else "N" for p in pipe.plans("train", epoch))
        assert kinds == "SNSSNSNS", kinds  # no-state batch j sits at (j + 1/2) / 3 of the epoch
    # the real-config shape (60 + 20): exactly one no-state batch in every 4 consecutive batches
    s = [P.BatchPlan("train", (i,), True) for i in range(60)]
    n = [P.BatchPlan("train", (100 + j,), False) for j in range(20)]
    mixed = P.interleave(s, n)
    assert [p for p in mixed if p.matched_text] == s and [p for p in mixed if not p.matched_text] == n
    assert all(sum(not p.matched_text for p in mixed[k:k + 4]) == 1 for k in range(0, 80, 4))
    assert P.interleave(s[:3], []) == s[:3]


def test_sampler_passes_use_different_seeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seeds: list[int] = []
    real = P.MatchedTextBatchSampler

    class Spy(real):  # type: ignore[misc, valid-type]
        def __init__(self, metadata: Any, config: Any, seed: int, *a: Any, **k: Any) -> None:
            seeds.append(seed)
            super().__init__(metadata, config, seed, *a, **k)

    monkeypatch.setattr(P, "MatchedTextBatchSampler", Spy)
    pipe = build(tmp_path, settings(train__epoch={"state_batches_per_epoch": 9, "no_state_batches_per_epoch": 0}))
    per_pass = len(real(pipe.clips, pipe.settings.need_sampler(), 11).epoch_batches(0))
    assert 1 <= per_pass < 9  # so the epoch needs several passes
    seeds.clear()
    plans = pipe.plans("train", 0)
    passes = -(-9 // per_pass)
    assert seeds == [P.pass_seed(11, 0, k) for k in range(passes)] and len(set(seeds)) == passes
    # re-drawn every pass: no batch of the epoch repeats another one
    assert len({p.positions for p in plans}) == len(plans) == 9
    seeds.clear()
    pipe.plans("train", 1)
    assert not set(seeds) & {P.pass_seed(11, 0, k) for k in range(passes)}  # epoch enters the seed too


def test_successive_epochs_cover_different_no_state_clips(tmp_path: Path) -> None:
    pipe = build(tmp_path)  # 32 no-state train clips, 3 x 4 = 12 drawn per epoch
    drawn = [[i for p in pipe.plans("train", e) if not p.matched_text for i in p.positions] for e in range(3)]
    for d in drawn:
        assert len(d) == len(set(d)) == 12  # without replacement
    assert not set(drawn[0]) & set(drawn[1])  # epoch 1 continues where epoch 0 stopped
    assert set(drawn[2]) & set(drawn[0]) and set(drawn[0]) | set(drawn[1]) | set(drawn[2]) == _no_state(pipe)
    # deterministic: the same (seed, epoch) gives the same draw
    assert [i for p in build(tmp_path / "b").plans("train", 1) if not p.matched_text for i in p.positions] == drawn[1]


def test_epoch_composition_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = build(tmp_path, settings(train__epoch={"state_batches_per_epoch": 5, "no_state_batches_per_epoch": 9}))
    with pytest.raises(P.EpochCompositionError, match=r"no_state_batches_per_epoch is 9 .* 32 clips .* at most 8"):
        pipe.plans("train", 0)
    monkeypatch.setattr(P.MatchedTextBatchSampler, "epoch_batches", lambda self, epoch: [])
    with pytest.raises(P.EpochCompositionError, match="yielded no batch"):
        build(tmp_path / "b").plans("train", 0)
    assert issubclass(P.EpochCompositionError, PipelineConfigError)  # exit code 2 in the training loop


@pytest.mark.parametrize("epoch_block, missing", [
    (None, "epoch.state_batches_per_epoch, train.yaml epoch.no_state_batches_per_epoch"),
    ({"state_batches_per_epoch": 5}, "train.yaml epoch.no_state_batches_per_epoch"),
    ({"state_batches_per_epoch": None, "no_state_batches_per_epoch": 3}, "train.yaml epoch.state_batches_per_epoch"),
])
def test_missing_epoch_keys_are_named_when_train_batches_are_planned(tmp_path: Path, epoch_block: Any,
                                                                     missing: str) -> None:
    pipe = build(tmp_path, settings(train__epoch=epoch_block))
    with pytest.raises(PipelineConfigError, match=re.escape(missing)):
        pipe.plans("train", 0)
    assert pipe.plans("val")  # val/test do not need it


def test_val_and_test_are_sequential_without_sampler(tmp_path: Path) -> None:
    pipe = build(tmp_path)
    for part in ("val", "test"):
        plans = pipe.plans(part)
        flat = [i for p in plans for i in p.positions]
        assert flat == pipe.positions(part) and all(len(p.positions) <= 4 for p in plans)
        ids = list(pipe.clips.iloc[flat]["clip_id"])
        assert ids == sorted(ids) and not any(p.matched_text for p in plans)


def test_window_specs_pad_and_never_drop_the_end() -> None:
    cases = {2500: [(0, 2500, True)], 3000: [(0, 3000, False)],
             4500: [(0, 3000, False), (1000, 4000, False), (2000, 4500, True)],
             5000: [(0, 3000, False), (1000, 4000, False), (2000, 5000, False)],
             5500: [(0, 3000, False), (1000, 4000, False), (2000, 5000, False), (3000, 5500, True)]}
    for n, expect in cases.items():
        specs = window_specs(n, 3000, 1000, SR)
        assert [(w.start, w.end, w.padded) for w in specs] == expect
        assert specs[-1].end == n


def test_batch_windows_and_masks(tmp_path: Path) -> None:
    pipe = build(tmp_path)
    b = next(iter(pipe.batches("val")))
    w, m = b.inputs["waveform"], b.inputs["waveform_mask"]
    assert w.shape[1] == 3000 and m.dtype == torch.bool and w.shape == m.shape
    assert torch.all(w[~m] == 0)
    for k, clip_id in enumerate(b.clips):
        row = pipe.clips.set_index("clip_id").loc[clip_id].to_dict()
        row["clip_id"] = clip_id
        n = wave(row).shape[0]
        specs = window_specs(n, 3000, 1000, SR)
        assert int((b.window_clip == k).sum()) == len(specs)
        assert int(m[b.window_clip == k].sum()) == sum(s.end - s.start for s in specs)
    assert set(b.inputs) == {"waveform", "waveform_mask", "z", "missing", "voiced"}


def test_adversary_targets_are_separate_and_from_train_only(tmp_path: Path) -> None:
    pipe = build(tmp_path)
    assert set(pipe.label_space.classes["speaker"]) == set(TRAIN_SPK)
    assert not any(k in pipe.label_space.classes for k in ("lexical",))
    b = next(iter(pipe.batches("val")))
    assert set(b.adversary.values) == {"speaker", "gender", "age", "codec"}
    assert not b.adversary.available["speaker"].any()  # val speakers are not training classes: masked
    assert b.adversary.available["gender"].all() and b.adversary.available["age"].all()
    for k in ("speaker", "gender", "age", "codec"):
        assert k not in b.inputs
    with pytest.raises(NotImplementedError, match="later prompt"):
        TrainingPipeline(fake_table(), tmp_path / "splits", settings(), features=features, waveforms=wave,
                         lexical_provider=object())


# ============================================================================ determinism
def _train_signature(pipe: TrainingPipeline, epoch: int) -> list[tuple[tuple[int, ...], tuple[bool, ...]]]:
    return [(b.clips, b.augmented) for b in pipe.batches("train", epoch)]  # type: ignore[misc]


def test_same_seed_same_order_other_seed_differs(tmp_path: Path) -> None:
    a = build(tmp_path / "a")
    b = build(tmp_path / "b")
    for epoch in (0, 1):
        assert _train_signature(a, epoch) == _train_signature(b, epoch)
    assert _train_signature(a, 0) != _train_signature(a, 1)
    c = build(tmp_path / "c", settings(seed=12))
    assert _train_signature(c, 0) != _train_signature(a, 0)
    x, y = next(iter(a.batches("train", 0))), next(iter(b.batches("train", 0)))
    assert torch.equal(x.inputs["waveform"], y.inputs["waveform"])


# ============================================================================ config keys
@pytest.mark.parametrize("key, match", [
    ("train__seeds", "train.yaml seeds"),
    ("data__audio__sample_rate_hz", "audio.sample_rate_hz"),
    ("states_mapping__target_states", "target_states"),
    ("model__window__hop_s", "window.hop_s"),
    ("data__subgroups__age_band_edges", "age_band_edges"),
])
def test_null_needed_keys_are_named(key: str, match: str) -> None:
    with pytest.raises(PipelineConfigError, match=match):
        settings(**{key: None})


def test_part_specific_nulls_stop_only_that_part(tmp_path: Path) -> None:
    pipe = build(tmp_path, settings(train__batch_size=None))
    with pytest.raises(PipelineConfigError, match="batch_size"):
        pipe.plans("val")
    pipe = build(tmp_path, settings(train__contrastive={"sentences_per_batch": None, "affects_per_sentence": 2,
                                                        "clips_per_affect": 2}))
    with pytest.raises(PipelineConfigError, match="contrastive.sentences_per_batch"):
        pipe.plans("train")
    assert pipe.plans("val")


def test_seed_must_be_one_of_train_seeds() -> None:
    with pytest.raises(PipelineConfigError, match="one of train.yaml seeds"):
        settings(seed=99)


def test_conflicting_augmentation_probabilities_are_refused() -> None:
    with pytest.raises(PipelineConfigError, match="disagree"):
        settings(train__augmentation={"telephony_prob": 0.9})


def test_real_configs_load_and_match_the_files() -> None:
    """The repo's filled configs (no data read) give settings equal to the files' values."""
    cfgs = P.read_configs(ROOT / "configs")
    t, tel = cfgs["train"], cfgs["telephony"]
    s = PipelineSettings.from_configs(seed=t["seeds"][0], **cfgs)
    assert s.seed == t["seeds"][0] and s.class_weighting == t["class_weighting"] and s.batch_size == t["batch_size"]
    assert s.target_states == tuple(cfgs["states_mapping"]["target_states"])
    assert s.need_sampler().batch_size == (t["contrastive"]["sentences_per_batch"]
                                           * t["contrastive"]["affects_per_sentence"]
                                           * t["contrastive"]["clips_per_affect"])
    assert s.need_augmentation_prob() == tel["apply"]["train_augmentation_prob"]
    # names the key if train.yaml has no epoch block yet
    assert s.need_epoch_composition() == (t["epoch"]["state_batches_per_epoch"],
                                          t["epoch"]["no_state_batches_per_epoch"])
    assert s.sample_rate_hz == cfgs["data"]["audio"]["sample_rate_hz"]
    assert (s.window_samples, s.hop_samples) == (cfgs["model"]["window"]["length_s"] * s.sample_rate_hz,
                                                 cfgs["model"]["window"]["hop_s"] * s.sample_rate_hz)


@pytest.mark.parametrize("key,match", [
    ("train__seeds", "train.yaml seeds"),
    ("data__audio__sample_rate_hz", "data.yaml audio.sample_rate_hz"),
])
def test_real_configs_copy_names_a_nulled_key(key: str, match: str) -> None:
    """Null refusal on an IN-MEMORY copy of the real configs (the files are not touched)."""
    cfgs = P.read_configs(ROOT / "configs")
    *parents, last = key.split("__")
    node: Any = cfgs
    for p in parents:
        node = node[p]
    node[last] = None
    with pytest.raises(PipelineConfigError, match=match):
        PipelineSettings.from_configs(seed=42, **cfgs)


def test_summary_has_counts_and_no_paths(tmp_path: Path) -> None:
    pipe = build(tmp_path)
    text = "\n".join(pipe.summary_lines())
    assert "train: clips 91, speakers 8" in text and "val: clips 16, speakers 2" in text
    assert "class weights (train only): calm 0.9219" in text
    assert re.search(r"distress \(proxy\): positive \d+, negative \d+, masked \d+", text)
    for s in (str(tmp_path), tmp_path.as_posix(), str(Path.home())):
        assert s not in text
    for user in {getpass.getuser(), os.environ.get("USERNAME", "")} - {""}:
        assert not re.search(rf"(?<![A-Za-z]){re.escape(user)}(?![A-Za-z])", text, re.I)
    assert ".wav" not in text and "\\" not in text
