"""Training loop (src/vaani/training/train.py, scripts/train.py) on FAKE data in temporary folders.

TEST VALUES ONLY (never the human's values): fake configs, a fake labelled table (made by the REAL
label mapping from configs/states_mapping.yaml), fake split CSVs, synthetic tones at a 1 kHz test
sample rate, a fake openSMILE backend, a fake telephony augmenter and a tiny randomly initialised
WavLM. Nothing under data/ is read and nothing is written into the repository.

Fake data: train speakers 1001-1006, val 1007-1008, test 1009-1010 (CREMA-D-style ids); sentences
s0 (3.0 s, one window) and s1 (4.5 s, three windows, the last one padded); digital-silence clips are
unvoiced; one 0.3 s clip is voiced but shorter than the tiny WavLM's 400-sample minimum.
"""

from __future__ import annotations

import builtins
import copy
import io
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from transformers import WavLMConfig, WavLMModel

from vaani.data.tables import TABLE_COLUMNS
from vaani.features.baseline import PopulationStats
from vaani.features.egemaps import EGEMAPS_COLUMNS, N_FEATURES, PAUSE_RATIO_PROXY, SPEECH_RATE_PROXY
from vaani.models.adversaries import Adversaries
from vaani.models.fusion import FusionModel
from vaani.models.losses import ContrastiveLoss
from vaani.models.wavlm_branch import WavLMBranch, WavLMBranchConfig
from vaani.training import train as T
from vaani.training.labels import LabelMapping, apply_mapping
from vaani.training.pipeline import TrainingPipeline

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SR = 1000
STATES = ["calm", "stressed", "angry", "evasive", "distressed", "resigned", "cooperative"]
TRAIN_SPK = [f"cremad:{1001 + i}" for i in range(6)]
VAL_SPK = ["cremad:1007", "cremad:1008"]
TEST_SPK = ["cremad:1009", "cremad:1010"]
AGES = dict(zip(TRAIN_SPK + VAL_SPK + TEST_SPK, [24, 28, 35, 45, 55, 60, 33, 52, 27, 41]))
TRAIN_EMO = ("ANG", "FEA", "SAD", "NEU", "HAP", "DIS")
VAL_EMO = ("ANG", "FEA", "SAD", "NEU", "HAP")
AMP = {"ANG": 0.3, "FEA": 0.2, "SAD": 0.05, "NEU": 0.1, "HAP": 0.25, "DIS": 0.15}
SILENT = {"cremad:1006_s0_HAP", "cremad:1006_s0_ANG", "cremad:1007_s1_NEU"}  # digital silence: unvoiced
SHORT = {"cremad:1005_s0_DIS"}  # 0.3 s: voiced, but fewer samples than WavLM needs
PRED_COLUMNS = (["clip_id", "speaker_id", "window", *(f"logit_{s}" for s in STATES), "arousal", "valence",
                 "distress_logit", "true_arousal", "arousal_available", "true_valence", "valence_available",
                 "true_state", "state_available", "true_distress", "distress_available",
                 "label_type_arousal", "label_type_valence", "label_type_state", "label_type_distress"])

FILLER = tuple(f"fake_functional_{i:02d}" for i in range(N_FEATURES - len(EGEMAPS_COLUMNS)))
NAMES88 = tuple(EGEMAPS_COLUMNS.values()) + FILLER
NAMES90 = NAMES88 + (SPEECH_RATE_PROXY, PAUSE_RATIO_PROXY)
WAVLM_BUILDS: list[str] = []


# ============================================================================ fakes (module level: picklable)
def fake_backend_factory() -> tuple[Callable[[np.ndarray, int], dict[str, float]], list[str]]:
    """Fake openSMILE: functional i = RMS * (i + 1); voiced-segment columns fixed (derived proxies 2.0, 0.5)."""
    def run(x: np.ndarray, sr: int) -> dict[str, float]:
        x64 = np.asarray(x, dtype=np.float64)
        rms = math.sqrt(float(np.mean(x64 * x64)))
        out = {n: rms * (i + 1) for i, n in enumerate(NAMES88)}
        out[EGEMAPS_COLUMNS["voiced_segments_per_sec"]] = 2.0
        out[EGEMAPS_COLUMNS["mean_voiced_segment_s"]] = 0.25
        return out

    return run, list(NAMES88)


def clip_audio(clip_id: str) -> np.ndarray:
    actor, sent, emo = clip_id.split(":")[1].split("_")
    seconds = 0.3 if clip_id in SHORT else (3.0 if sent == "s0" else 4.5)
    n = int(seconds * SR)
    if clip_id in SILENT:
        return np.zeros(n, np.float32)
    hz = 40 + 5 * (int(actor) % 5)
    return (AMP[emo] * np.sin(2 * np.pi * hz * np.arange(n) / SR)).astype(np.float32)


class Waves:
    """Waveform provider: records the clips it was asked for (in this process)."""

    def __init__(self) -> None:
        self.clips: list[str] = []

    def __call__(self, row: dict[str, Any]) -> np.ndarray:
        self.clips.append(row["clip_id"])
        return clip_audio(row["clip_id"])


class FakeAugmenter:
    """Stands in for the telephony chain: halves the audio; records the clip ids it augmented."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, audio: np.ndarray, sr: int, clip_id: str) -> tuple[np.ndarray, str]:
        self.calls.append(clip_id)
        return (audio * 0.5).astype(np.float32), "g711_mulaw" if len(clip_id) % 2 else "g711_alaw"


def tiny_wavlm(config: WavLMBranchConfig) -> WavLMBranch:
    """A tiny randomly initialised WavLM (seeded, so every build is identical)."""
    WAVLM_BUILDS.append("built")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        enc = WavLMModel(WavLMConfig(hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                                     intermediate_size=32, conv_dim=(8,) * 7, num_conv_pos_embeddings=16,
                                     num_conv_pos_embedding_groups=2))
    return WavLMBranch(config, enc)


def make_deps(**kw: Any) -> T.Deps:
    d = dict(waveforms=Waves(), backend_factory=fake_backend_factory, augmenter=FakeAugmenter(),
             codec_classes=("g711_alaw", "g711_mulaw"), wavlm_factory=tiny_wavlm, cuda_available=lambda: False)
    d.update(kw)
    return T.Deps(**d)


@pytest.fixture(autouse=True)
def _reset() -> None:
    WAVLM_BUILDS.clear()


# ============================================================================ fake repository
def configs() -> dict[str, dict[str, Any]]:
    """TEST VALUES ONLY."""
    return {
        "data": {"audio": {"sample_rate_hz": SR}, "subgroups": {"age_band_edges": [30, 50]},
                 "paths": {"raw_dir": "data/raw"},
                 "datasets": {"crema_d": {"enabled": True, "root": "CREMA-D"}, "ravdess": {"enabled": None}}},
        "model": {
            "seed": 0, "window": {"length_s": 3, "hop_s": 1},
            "wavlm": {"checkpoint": None, "run_up_to_layer": 2, "use_layers": [1, 2], "layer_weighting": "softmax",
                      "pooling": "mean_std", "freeze_encoder": True, "embedding_dim": 32},
            "egemaps": {"feature_set": "eGeMAPSv02", "feature_level": "functionals"},
            "baselining": {"enabled": True, "warmup_voiced_s": 4, "min_voiced_s": 2, "ema_alpha": 0.5,
                           "min_std_ratio": 0.5, "clip_z": 3, "apply_to": "egemaps_only",
                           "population_stats_path": "data/processed/pop_test.json"},
            "fusion": {"input_dim_b": 90, "proj_dim_a": 8, "proj_dim_b": 8, "hidden_dim": 16, "dropout": 0.0},
            "heads": {"num_states": 7},
            "adversaries": {"label_space_path": None,
                            "lexical": {"enabled": False, "target": "word_bag", "vocab_top_k": 10, "hidden_dim": 4},
                            "speaker": {"enabled": True, "num_classes": 6, "hidden_dim": 8},
                            "gender": {"enabled": True, "num_classes": 2, "hidden_dim": 8},
                            "age": {"enabled": True, "num_classes": 3, "hidden_dim": 8},
                            "codec": {"enabled": True, "num_classes": 2, "hidden_dim": 8}},
        },
        "streaming": {"vad": {"method": "energy", "frame_s": 0.02, "threshold_dbfs": -40.0,
                              "min_voiced_fraction": 0.5}},
        "train": {
            "seeds": [5], "device": "cpu", "num_workers": 0,
            "optim": {"optimizer": "adamw", "lr": 0.01, "weight_decay": 0.0, "scheduler": "cosine",
                      "grad_clip_norm": 1.0, "mixed_precision": False},
            "batch_size": 4, "max_epochs": 2,
            "early_stopping": {"monitor": "val_selection_score", "patience": 2, "min_delta": 0.0},
            "loss_weights": {"arousal_ccc": 1.0, "valence_ccc": 1.0, "state_ce": 1.0, "distress_bce": 1.0,
                             "adv_lexical": 0.1, "adv_speaker": 0.1, "adv_gender": 0.1, "adv_age": 0.1,
                             "adv_codec": 0.1, "contrastive": 0.2},
            "class_weighting": "inverse_frequency", "class_weights_path": None, "state_class_weights": None,
            "distress_pos_weight": 1.0,
            "grl_schedule": {"shape": "linear", "lambda_start": 0.0, "lambda_end": 1.0, "ramp_steps": 10},
            "contrastive": {"temperature": 0.1, "hard_negative_weight": 2.0, "sentences_per_batch": 1,
                            "affects_per_sentence": 2, "clips_per_affect": 2},
            "augmentation": {"telephony_prob": None},
            "ablation": {"disable_adversaries": False, "disable_contrastive": False, "disable_baselining": False,
                         "branches": "both"},
            "tiny": {"num_clips": 8, "epochs": 1},
            # 5 matched-text batches (about 3 sampler passes of 2) + 6 x 4 = all 24 no-state train clips
            "epoch": {"state_batches_per_epoch": 5, "no_state_batches_per_epoch": 6},
            "checkpoint": {"dir": "models/checkpoints", "every_n_epochs": 1},
            "logging": {"metrics_json": "logs/metrics.json"},
        },
        "states_mapping": yaml.safe_load((ROOT / "configs" / "states_mapping.yaml").read_text(encoding="utf-8")),
        "telephony": {"apply": {"train_augmentation_prob": 0.5}},
        "safety": {"operating_point": {"target_false_alarm_rate": 0.25}},
    }


def set_key(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    *parents, last = dotted.split(".")
    node = cfg
    for p in parents:
        node = node[p]
    node[last] = value


def fake_table() -> pd.DataFrame:
    rows = []
    for i, spk in enumerate(TRAIN_SPK + VAL_SPK + TEST_SPK):
        actor = spk.split(":")[1]
        emos = TRAIN_EMO if spk in TRAIN_SPK else VAL_EMO
        for sent in ("s0", "s1"):
            for emo in emos:
                if spk in ("cremad:1001", "cremad:1002") and emo == "SAD":
                    continue  # train class counts differ from val ones
                row = {c: "" for c in TABLE_COLUMNS}
                row.update(clip_id=f"cremad:{actor}_{sent}_{emo}", path=f"AudioWAV/{actor}_{sent}_{emo}.wav",
                           dataset="crema_d", speaker_id=spk, speaker=spk, gender="male" if i % 2 else "female",
                           age=str(AGES[spk]), sentence_id=f"cremad:{sent}", source_label=f"cremad:{emo}")
                rows.append(row)
    raw = pd.DataFrame(rows, columns=list(TABLE_COLUMNS))
    labelled = apply_mapping(raw, LabelMapping.from_config(configs()["states_mapping"]))
    return pd.read_csv(io.StringIO(labelled.to_csv(index=False, na_rep="")), dtype=str, keep_default_na=False)


def fake_repo(tmp_path: Path, edit: Callable[[dict[str, Any]], None] | None = None, *,
              stats: bool = True) -> Path:
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    cfgs = configs()
    if edit is not None:
        edit(cfgs)
    for name, cfg in cfgs.items():
        (root / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    table = fake_table()
    splits = root / "data" / "splits"
    splits.mkdir(parents=True)
    for part, spks in (("train", TRAIN_SPK), ("val", VAL_SPK), ("test", TEST_SPK)):
        sel = table[table["speaker_id"].isin(spks)]
        pd.DataFrame(sorted(zip(sel["clip_id"], sel["speaker_id"])), columns=["clip_id", "speaker_id"]).to_csv(
            splits / f"{part}_crema_d.csv", index=False)
    pd.DataFrame({"clip_id": ["cremad:9999_s0_ANG"], "reason": ["fake"]}).to_csv(splits / "excluded.csv", index=False)
    (root / "data" / "processed").mkdir(parents=True)
    table.to_csv(root / "data" / "processed" / "metadata_labelled.csv", index=False)
    if stats:
        PopulationStats(NAMES90, mean=np.full(90, 0.1), std=np.full(90, 0.1), n_frames=10).save(
            root / "data" / "processed" / "pop_test.json")
    return root


def edits(**values: Any) -> Callable[[dict[str, Any]], None]:
    """file__a__b=value -> configs()[file][a][b] = value."""
    def apply(cfgs: dict[str, Any]) -> None:
        for k, v in values.items():
            set_key(cfgs, k.replace("__", "."), v)
    return apply


def run(root: Path, *args: str, deps: T.Deps | None = None) -> tuple[int, list[str], list[str]]:
    out: list[str] = []
    err: list[str] = []
    code = T.main(list(args), root=root, deps=deps or make_deps(), out=out.append, err=err.append)
    return code, out, err


def read_log(root: Path, name: str) -> dict[str, Any]:
    return json.loads((root / "logs" / f"{name}.json").read_text(encoding="utf-8"))


def seed_dir(root: Path, name: str, seed: int = 5) -> Path:
    return root / "models" / "checkpoints" / name / f"seed_{seed}"


def ckpt(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=True)


def same_state(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def epoch_numbers(log: dict[str, Any], seed: int = 5) -> list[dict[str, Any]]:
    """Per-epoch records without the wall-clock field."""
    return [{k: v for k, v in e.items() if k != "seconds"} for e in log["seeds"][str(seed)]["epochs"]]


# ============================================================================ end to end
def test_tiny_run_end_to_end(tmp_path: Path) -> None:
    root = fake_repo(tmp_path)
    code, out, err = run(root, "--tiny")
    assert code == 0, out + err
    assert "clips used: train 8, val 8 (the test split is not loaded)" in out
    assert "lexical adversary: OFF (no targets)" in out
    assert any(line.startswith("seed 5 finished: 1 epoch(s), best epoch") for line in out)
    assert out[-1].endswith("(tiny run: a smoke test, not a result)")
    log = read_log(root, "tiny")
    assert log["tiny"] is True and log["seeds"]["5"]["status"] == "finished"
    d = seed_dir(root, "tiny")
    assert sorted(p.name for p in d.iterdir()) == ["best.pt", "epoch_001.pt", "predictions_val.csv"]
    assert ckpt(d / "epoch_001.pt")["tiny"] is True
    # the run name "tiny" belongs to --tiny only, and --tiny refuses any other name
    assert run(root, "--run-name", "tiny")[0] == 2
    assert run(root, "--tiny", "--run-name", "other")[0] == 2


def test_loss_decreases_when_overfitting_one_batch(tmp_path: Path) -> None:
    root = fake_repo(tmp_path)
    deps = make_deps()
    st = T.setup(T.parse_args(["--run-name", "fit"]), root, deps)
    r = T.build_seed(st, 5, deps, lambda _: None)
    plan = next(p for p in r.pipe.plans("train", 0) if p.matched_text)
    batch = r.pipe.load(plan, 0)
    r.model.train()
    totals = [T.train_step(r, batch, 0.0).total for _ in range(60)]
    assert all(t is not None and math.isfinite(t) for t in totals)
    assert totals[-1] < 0.5 * totals[0], (totals[0], totals[-1])


# ============================================================================ data rules
@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every file path opened through Python's open (pandas, pathlib and torch.save use it)."""
    seen: list[str] = []
    real_open = builtins.open

    def spy(file: Any, *a: Any, **k: Any) -> Any:
        seen.append(str(file))
        return real_open(file, *a, **k)

    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(io, "open", spy)
    return seen


def test_test_split_files_are_never_opened(tmp_path: Path, opened: list[str]) -> None:
    root = fake_repo(tmp_path, edits(train__max_epochs=1))
    opened.clear()  # fake_repo wrote the test split file
    deps = make_deps()
    code, out, err = run(root, "--run-name", "r", deps=deps)
    assert code == 0, out + err
    names = [Path(p).name for p in opened]
    assert "train_crema_d.csv" in names and "val_crema_d.csv" in names  # the spy really sees the opens
    assert not [n for n in names if n.startswith("test_")], names
    test_clips = set(fake_table().loc[lambda t: t["speaker_id"].isin(TEST_SPK), "clip_id"])
    assert not set(deps.waveforms.clips) & test_clips  # type: ignore[union-attr]
    src = (SRC / "vaani" / "training" / "train.py").read_text(encoding="utf-8")
    assert 'plans("test"' not in src and 'batches("test"' not in src and 'positions("test"' not in src


def test_telephony_augmentation_on_train_batches_only(tmp_path: Path) -> None:
    root = fake_repo(tmp_path, edits(train__max_epochs=1))
    deps = make_deps()
    code, out, err = run(root, "--run-name", "r", deps=deps)
    assert code == 0, out + err
    calls = set(deps.augmenter.calls)  # type: ignore[union-attr]
    table = fake_table()
    train = set(table.loc[table["speaker_id"].isin(TRAIN_SPK), "clip_id"])
    val = set(table.loc[table["speaker_id"].isin(VAL_SPK), "clip_id"])
    assert calls and calls <= train
    assert not calls & val
    seen_val = {c for c in deps.waveforms.clips if c in val}  # type: ignore[union-attr]
    assert seen_val == val  # every val clip was loaded, none augmented


def test_class_weights_come_from_the_train_split(tmp_path: Path) -> None:
    root = fake_repo(tmp_path, edits(train__max_epochs=1))
    code, out, err = run(root, "--run-name", "r")
    assert code == 0, out + err
    table = fake_table()
    train = table[table["speaker_id"].isin(TRAIN_SPK)]
    counts = {s: int((train["state"] == s).sum()) for s in STATES}
    covered = [s for s in STATES if counts[s]]
    n = sum(counts.values())
    expected = {s: (n / (len(covered) * counts[s]) if counts[s] else 1.0) for s in STATES}
    got = read_log(root, "r")["seeds"]["5"]["class_weights"]
    assert got == pytest.approx(expected)
    val = table[table["speaker_id"].isin(VAL_SPK)]
    vcounts = {s: int((val["state"] == s).sum()) for s in STATES}
    assert vcounts != counts  # the fake data would expose weights computed from val
    assert got["distressed"] != pytest.approx(1.0) and got["angry"] != got["distressed"]


def test_unvoiced_and_too_short_windows_are_excluded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = fake_repo(tmp_path, edits(train__max_epochs=1))
    seen_voiced: list[torch.Tensor] = []
    real = T.training_objective

    def spy(model: Any, loss: Any, inputs: Any, labels: Any, **kw: Any) -> Any:
        seen_voiced.append(inputs[3].clone())
        return real(model, loss, inputs, labels, **kw)

    monkeypatch.setattr(T, "training_objective", spy)
    code, out, err = run(root, "--run-name", "r")
    assert code == 0, out + err
    assert seen_voiced and all(bool(v.all()) for v in seen_voiced)
    e = read_log(root, "r")["seeds"]["5"]["epochs"][0]
    # the test config draws 6 x 4 = all 24 no-state train clips every epoch, so these are always seen:
    # 1006_s0_HAP is silent (1 window), 1005_s0_DIS is 0.3 s (1 window, too short)
    assert e["train"]["excluded_unvoiced"] >= 1 and e["train"]["excluded_too_short"] >= 1
    assert e["train"]["windows_used"] == sum(int(v.numel()) for v in seen_voiced)
    # val: 20 clips, 10 x 1 + 10 x 3 windows = 40; 1007_s1_NEU is silent (3 windows)
    assert e["val"]["windows_used"] == 37 and e["val"]["excluded_unvoiced"] == 3
    pred = pd.read_csv(seed_dir(root, "r") / "predictions_val.csv", dtype=str, keep_default_na=False)
    assert len(pred) == 37 and "cremad:1007_s1_NEU" not in set(pred["clip_id"])


def test_predictions_val_has_the_documented_columns_and_no_test_clip(tmp_path: Path) -> None:
    root = fake_repo(tmp_path, edits(train__max_epochs=1))
    assert run(root, "--run-name", "r")[0] == 0
    pred = pd.read_csv(seed_dir(root, "r") / "predictions_val.csv", dtype=str, keep_default_na=False)
    assert list(pred.columns) == PRED_COLUMNS
    assert set(pred["speaker_id"]) <= set(VAL_SPK)
    assert not {c for c in pred["clip_id"] if c.split(":")[1].split("_")[0] in {"1009", "1010"}}
    assert set(pred["label_type_arousal"]) == {"derived"} and set(pred["label_type_distress"]) == {"proxy"}
    s1 = pred[pred["clip_id"] == "cremad:1008_s1_ANG"]
    assert list(s1["window"]) == ["0", "1", "2"]
    assert set(pred.loc[pred["state_available"] == "False", "true_state"]) == {""}


# ============================================================================ selection, checkpoints, resume
def _fake_eval(val_scores: list[float], other: float, calls: list[str]) -> Callable[..., T.EvalResult]:
    def fake(run_: T.SeedRun, plans: Any, num_workers: int) -> T.EvalResult:
        part = plans[0].partition
        calls.append(part)
        n_val = sum(1 for c in calls if c == "val")
        s = val_scores[min(n_val, len(val_scores)) - 1] if part == "val" else other
        m = {"ccc_arousal": s, "ccc_valence": s, "uar": s, "uar_states": [], "distress_target_far": 0.25,
             "distress_threshold": 0.5, "distress_recall_at_far": 0.0}
        m[T.MONITOR] = T.selection_score(m)
        return T.EvalResult(m, 1, 0, 0, [])
    return fake


def test_early_stopping_uses_validation_scores_and_restores_the_best(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    root = fake_repo(tmp_path, edits(train__max_epochs=6))
    calls: list[str] = []
    # validation: best at epoch 2, then two epochs without improvement (patience 2) -> stop after epoch 4.
    # Any other partition scores 0.9 rising, which would pick a different epoch.
    monkeypatch.setattr(T, "evaluate", _fake_eval([0.1, 0.5, 0.3, 0.2, 0.9, 0.9, 0.0], 0.9, calls))
    code, out, err = run(root, "--run-name", "r")
    assert code == 0, out + err
    assert set(calls) == {"val"}
    entry = read_log(root, "r")["seeds"]["5"]
    assert [e["val_selection_score"] for e in entry["epochs"]] == pytest.approx([0.1, 0.5, 0.3, 0.2])
    assert entry["best_epoch"] == 2 and entry["restored_epoch"] == 2 and entry["stopped_early"] is True
    d = seed_dir(root, "r")
    assert sorted(p.name for p in d.glob("epoch_*.pt")) == [f"epoch_00{i}.pt" for i in (1, 2, 3, 4)]
    best = ckpt(d / "best.pt")
    assert best["best_epoch"] == 2
    assert same_state(best["model"]["fusion"], ckpt(d / "epoch_002.pt")["model"]["fusion"])
    assert not same_state(best["model"]["fusion"], ckpt(d / "epoch_004.pt")["model"]["fusion"])


def test_checkpoint_every_epoch_and_resume_reproduces_the_uninterrupted_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # dropout > 0, so the random state matters: resuming must repeat it exactly (per-epoch reseeding)
    root = fake_repo(tmp_path, edits(train__max_epochs=3, train__early_stopping__patience=5,
                                     model__fusion__dropout=0.2))
    code, out, err = run(root, "--run-name", "full")
    assert code == 0, out + err
    d = seed_dir(root, "full")
    assert sorted(p.name for p in d.glob("epoch_*.pt")) == ["epoch_001.pt", "epoch_002.pt", "epoch_003.pt"]
    for i in (1, 2, 3):
        blob = ckpt(d / f"epoch_00{i}.pt")
        assert blob["epoch"] == i and blob["seed"] == 5 and blob["ablation"]["branches"] == "both"
        assert {"model", "optimizer", "scheduler", "scaler", "best_score", "config_hash"} <= set(blob)
    assert not list(d.glob("*.partial"))

    real_load = TrainingPipeline.load
    state = {"raised": False}

    def cut(self: TrainingPipeline, plan: Any, epoch: int = 0) -> Any:
        if plan.partition == "train" and epoch == 1 and not state["raised"]:  # Kaggle session cut in epoch 2
            state["raised"] = True
            raise KeyboardInterrupt
        return real_load(self, plan, epoch)

    monkeypatch.setattr(TrainingPipeline, "load", cut)
    code, out, err = run(root, "--run-name", "cut")
    assert code == T.INTERRUPTED and "--resume" in out[-1]
    dc = seed_dir(root, "cut")
    assert sorted(p.name for p in dc.glob("epoch_*.pt")) == ["epoch_001.pt"]
    assert read_log(root, "cut")["seeds"]["5"]["status"] == "interrupted"
    code, out, err = run(root, "--resume", "cut")
    assert code == 0, out + err
    assert "seed 5: resuming after epoch 1" in out
    assert epoch_numbers(read_log(root, "cut")) == epoch_numbers(read_log(root, "full"))
    for name in ("epoch_003.pt", "best.pt"):
        assert same_state(ckpt(dc / name)["model"]["fusion"], ckpt(d / name)["model"]["fusion"])
    assert pd.read_csv(dc / "predictions_val.csv").equals(pd.read_csv(d / "predictions_val.csv"))
    # a finished run resumes to nothing
    code, out, _ = run(root, "--resume", "cut")
    assert code == 0 and "seed 5: already finished" in out


def test_resume_mid_epoch_reproduces_the_uninterrupted_run_with_the_epoch_composition(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # cut in the middle of epoch 2, after state AND no-state batches of that epoch were trained;
    # 2 no-state batches = 8 of the 24 no-state clips, so each epoch draws different ones (rotation)
    root = fake_repo(tmp_path, edits(train__max_epochs=3, train__early_stopping__patience=5,
                                     model__fusion__dropout=0.2, train__epoch__no_state_batches_per_epoch=2))
    assert run(root, "--run-name", "full")[0] == 0
    real_load = TrainingPipeline.load
    loads = {"epoch1": 0}
    kinds: list[bool] = []

    def cut(self: TrainingPipeline, plan: Any, epoch: int = 0) -> Any:
        if plan.partition == "train" and epoch == 1:
            loads["epoch1"] += 1
            kinds.append(plan.matched_text)
            if loads["epoch1"] == 6:
                raise KeyboardInterrupt
        return real_load(self, plan, epoch)

    monkeypatch.setattr(TrainingPipeline, "load", cut)
    assert run(root, "--run-name", "cut")[0] == T.INTERRUPTED
    assert True in kinds[:5] and False in kinds[:5]  # both kinds were trained before the cut
    monkeypatch.setattr(TrainingPipeline, "load", real_load)
    code, out, err = run(root, "--resume", "cut")
    assert code == 0, out + err
    full, resumed = epoch_numbers(read_log(root, "full")), epoch_numbers(read_log(root, "cut"))
    assert resumed == full
    for e in full:
        assert (e["train"]["state_batches"], e["train"]["no_state_batches"], e["train"]["batches"]) == (5, 2, 7)
    d, dc = seed_dir(root, "full"), seed_dir(root, "cut")
    for name in ("epoch_003.pt", "best.pt"):
        assert same_state(ckpt(dc / name)["model"]["fusion"], ckpt(d / name)["model"]["fusion"])


def test_existing_run_folder_is_refused_without_resume(tmp_path: Path) -> None:
    root = fake_repo(tmp_path, edits(train__max_epochs=1))
    assert run(root, "--run-name", "r")[0] == 0
    before = ckpt(seed_dir(root, "r") / "best.pt")["model"]["fusion"]
    code, out, _ = run(root, "--run-name", "r")
    assert code == 2 and "--resume r" in out[-1]
    assert same_state(ckpt(seed_dir(root, "r") / "best.pt")["model"]["fusion"], before)
    assert run(root, "--tiny")[0] == 0
    code, out, _ = run(root, "--tiny")
    assert code == 2 and "tiny run folder already exists" in out[-1]
    code, out, _ = run(root, "--resume", "nothing_here")
    assert code == 2 and "nothing to resume" in out[-1]


def test_resume_refuses_changed_configs_and_tiny_mixing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = fake_repo(tmp_path, edits(train__max_epochs=2))
    real_load = TrainingPipeline.load

    def cut(self: TrainingPipeline, plan: Any, epoch: int = 0) -> Any:
        if plan.partition == "train" and epoch == 1:
            raise KeyboardInterrupt
        return real_load(self, plan, epoch)

    monkeypatch.setattr(TrainingPipeline, "load", cut)
    assert run(root, "--run-name", "r")[0] == T.INTERRUPTED
    monkeypatch.setattr(TrainingPipeline, "load", real_load)
    code, out, _ = run(root, "--resume", "r", "--no-contrastive")
    assert code == 2 and "ablation flags differ" in out[-1]
    cfg = yaml.safe_load((root / "configs" / "train.yaml").read_text(encoding="utf-8"))
    cfg["optim"]["lr"] = 0.02
    (root / "configs" / "train.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    code, out, _ = run(root, "--resume", "r")
    assert code == 2 and "configs changed" in out[-1]


# ============================================================================ seeds
def test_same_seed_same_losses_other_seed_different(tmp_path: Path) -> None:
    root = fake_repo(tmp_path, edits(train__max_epochs=1, train__seeds=[5, 6]))
    assert run(root, "--run-name", "a")[0] == 0
    assert run(root, "--run-name", "b")[0] == 0
    la, lb = read_log(root, "a"), read_log(root, "b")
    assert epoch_numbers(la, 5) == epoch_numbers(lb, 5)
    assert epoch_numbers(la, 6) == epoch_numbers(lb, 6)
    assert la["seeds"]["5"]["epochs"][0]["train"]["losses"] != la["seeds"]["6"]["epochs"][0]["train"]["losses"]
    assert same_state(ckpt(seed_dir(root, "a", 5) / "best.pt")["model"]["fusion"],
                      ckpt(seed_dir(root, "b", 5) / "best.pt")["model"]["fusion"])


# ============================================================================ ablations
def _counting(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {"contrastive": 0, "adversaries": 0, "branch_b": []}
    real_c, real_a, real_f = ContrastiveLoss.forward, Adversaries.forward, FusionModel.fuse_and_score

    def c(self: Any, *a: Any, **k: Any) -> Any:
        seen["contrastive"] += 1
        return real_c(self, *a, **k)

    def adv(self: Any, *a: Any, **k: Any) -> Any:
        seen["adversaries"] += 1
        return real_a(self, *a, **k)

    def f(self: Any, emb: torch.Tensor, z: torch.Tensor, missing: torch.Tensor, voiced: torch.Tensor) -> Any:
        seen["branch_b"].append((bool(missing.all()), bool((z == 0).all()), bool((emb == 0).all())))
        return real_f(self, emb, z, missing, voiced)

    monkeypatch.setattr(ContrastiveLoss, "forward", c)
    monkeypatch.setattr(Adversaries, "forward", adv)
    monkeypatch.setattr(FusionModel, "fuse_and_score", f)
    return seen


@pytest.mark.parametrize("flag", ["", "--no-adversaries", "--no-contrastive", "--no-baselining", "--branch=a",
                                  "--branch=b"])
def test_each_ablation_flag_turns_its_term_off_and_is_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                               flag: str) -> None:
    root = fake_repo(tmp_path, edits(train__max_epochs=1))
    seen = _counting(monkeypatch)
    code, out, err = run(root, "--run-name", "r", *([flag] if flag else []))
    assert code == 0, out + err
    log = read_log(root, "r")
    entry = log["seeds"]["5"]
    losses = entry["epochs"][0]["train"]["losses"]
    blob = ckpt(seed_dir(root, "r") / "epoch_001.pt")
    assert blob["ablation"] == log["ablation"]
    assert "lexical adversary: OFF (no targets)" in out and entry["terms"]["adv_lexical"] == "OFF (no targets)"
    adv_on = flag != "--no-adversaries"
    con_on = flag != "--no-contrastive"
    assert log["ablation"]["disable_adversaries"] is (not adv_on)
    assert log["ablation"]["disable_contrastive"] is (not con_on)
    assert log["ablation"]["disable_baselining"] is (flag == "--no-baselining")
    assert log["ablation"]["weights_renormalised"] is False
    assert (seen["adversaries"] > 0) is adv_on and (blob["model"]["adversaries"] is None) is (not adv_on)
    assert any(k.startswith("adv_") for k in losses) is adv_on
    assert all(entry["terms"][f"adv_{h}"] == ("ON" if adv_on else "OFF (ablation)")
               for h in ("speaker", "gender", "age", "codec"))
    assert (seen["contrastive"] > 0) is con_on and ("contrastive" in losses) is con_on
    assert entry["terms"]["contrastive"].startswith("ON" if con_on else "OFF (ablation)")
    if flag == "--no-baselining":
        assert entry["terms"]["baselining"].startswith("OFF (recorded for evaluation")
        assert any(line.startswith("baselining: OFF") for line in out)
    else:
        assert entry["terms"]["baselining"] == "ON"
    branch = {"--branch=a": "a_only", "--branch=b": "b_only"}.get(flag, "both")
    assert log["ablation"]["branches"] == branch and entry["terms"]["branches"] == branch
    calls = seen["branch_b"]
    assert calls
    assert all(m and z for m, z, _ in calls) is (branch == "a_only")  # Branch B all-missing, z = 0
    assert all(e for _, _, e in calls) is (branch == "b_only")  # Branch A all zeros
    assert (len(WAVLM_BUILDS) == 0) is (branch == "b_only")  # WavLM is never loaded for --branch b
    for k in ("arousal_ccc", "valence_ccc", "state_ce", "distress_bce"):
        assert k in losses and entry["terms"][k].startswith("ON")


def test_flags_only_turn_things_off(tmp_path: Path) -> None:
    root = fake_repo(tmp_path, edits(train__ablation__branches="a_only"))
    code, out, _ = run(root, "--run-name", "r", "--branch", "b")
    assert code == 2 and "only turns things OFF" in out[-1]
    code, out, _ = run(root, "--run-name", "r", "--branch", "both")
    assert code == 2


# ============================================================================ logs and printing
def _keys(v: Any) -> list[str]:
    if isinstance(v, dict):
        return [str(k) for k in v] + [x for val in v.values() for x in _keys(val)]
    if isinstance(v, list):
        return [x for val in v for x in _keys(val)]
    return []


def test_json_log_has_the_documented_fields_and_no_test_metric(tmp_path: Path) -> None:
    root = fake_repo(tmp_path, edits(train__max_epochs=2, train__early_stopping__patience=5))
    assert run(root, "--run-name", "r")[0] == 0
    path = root / "logs" / "r.json"
    assert not (root / "logs" / "metrics.json").exists() and path.is_file()
    log = json.loads(path.read_text(encoding="utf-8"))
    assert {"format", "run_name", "tiny", "config_hash", "ablation", "device", "precision", "monitor",
            "seeds"} <= set(log)
    assert log["tiny"] is False and log["monitor"] == "val_selection_score"
    entry = log["seeds"]["5"]
    assert entry["seed"] == 5 and entry["status"] == "finished"
    assert entry["label_types"] == {"arousal": ["derived"], "valence": ["derived"], "state": ["mapped"],
                                    "distress": ["proxy"]}
    assert entry["uncovered_states"] == ["evasive", "resigned", "cooperative"]
    assert set(entry["uar_states_from_train"]) == {"calm", "stressed", "angry", "distressed"}
    assert len(entry["epochs"]) == 2
    for e in entry["epochs"]:
        assert {"epoch", "train", "val", "val_selection_score", "improved", "best_score_so_far",
                "epochs_without_improvement", "learning_rates", "grl_lambda", "seconds"} <= set(e)
        assert {"losses", "excluded_unvoiced", "excluded_too_short", "windows_used", "amp_overflow_skips"} <= set(
            e["train"])
        assert {"arousal_ccc", "valence_ccc", "state_ce", "distress_bce", "contrastive", "total"} <= set(
            e["train"]["losses"])
        tr = e["train"]
        on = [k for k, v in entry["terms"].items() if k not in ("baselining", "branches") and v.startswith("ON")]
        assert list(tr["terms"]) == on  # every ON term, each with its mean and defined-step count
        for k, t in tr["terms"].items():
            assert set(t) == {"mean", "steps_defined"} and 0 <= t["steps_defined"] <= tr["optimizer_steps"]
            if t["steps_defined"]:
                assert t["mean"] == pytest.approx(tr["losses"][k])
        assert 0 < tr["terms"]["state_ce"]["steps_defined"] < tr["optimizer_steps"]  # n/a in no-state batches
        assert tr["state_windows"] > 0 and tr["no_state_windows"] > 0
        assert tr["state_windows"] + tr["no_state_windows"] == tr["windows_used"]
        assert (tr["state_batches"], tr["no_state_batches"], tr["batches"]) == (5, 6, 11)
        assert {"ccc_arousal", "ccc_valence", "uar", "distress_recall_at_far", "distress_threshold",
                "distress_target_far", "excluded_unvoiced"} <= set(e["val"])
        assert e["grl_lambda"]["first_step"] >= 0
        if e["val_selection_score"] is not None:
            v = e["val"]
            assert e["val_selection_score"] == pytest.approx((v["ccc_arousal"] + v["ccc_valence"] + v["uar"]) / 3)
    assert entry["epochs"][1]["learning_rates"][0] < entry["epochs"][0]["learning_rates"][0]  # cosine
    assert not [k for k in _keys(log) if "test" in k.lower()]


def test_progress_lines_have_no_paths_or_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(T, "PROGRESS_EVERY_STEPS", 2)
    root = fake_repo(tmp_path, edits(train__max_epochs=1))
    code, out, err = run(root, "--run-name", "r")
    assert code == 0, out + err
    progress = [ln for ln in err if re.match(r"^epoch 1/1 \| step \d+ \| loss ", ln)]
    assert len(progress) >= 2
    pat = r"^epoch 1/1 \| step \d+ \| loss -?[\d.]+ \| .+ \| grl lambda [\d.]+ \| elapsed \S+ \| ETA \S+$"
    assert all(re.match(pat, ln) for ln in progress), progress
    assert any(ln.startswith("epoch 1/1 done | val CCC arousal ") and "UAR" in ln and "best" in ln
               and "epochs without improvement" in ln for ln in err)
    text = "\n".join(out + err)
    for bad in (str(tmp_path), str(root), "\\", "data/", "models/", "logs/", "checkpoints", "cremad:", ".csv",
                ".pt", ".json", "1001", "1007", "seed_5"):
        assert bad not in text, bad
    for ln in err:  # stderr progress: no file names at all, and "/" only in counts such as "epoch 1/1"
        bare = re.sub(r"(?<= )n/a(?= |$)", "", ln)  # the "n/a" value of an undefined term is not a path
        assert ".yaml" not in ln and not re.search(r"[A-Za-z_]/|/[A-Za-z_]", bare), ln


_NUM = r"-?\d+\.\d{4}"


def test_state_terms_are_in_the_total_progress_and_json_whenever_the_batch_has_state_labels(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(T, "PROGRESS_EVERY_STEPS", 1)  # a progress line for every step
    root = fake_repo(tmp_path, edits(train__max_epochs=1))
    objs: list[Any] = []
    steps: list[tuple[Any, Any, T.StepResult]] = []
    real_obj, real_step = T.objective, T.train_step

    def obj_spy(run_: T.SeedRun, x: Any, lam: float) -> Any:
        o = real_obj(run_, x, lam)
        objs.append((o, x))
        return o

    def step_spy(run_: T.SeedRun, b: Any, lam: float) -> T.StepResult:
        n = len(objs)
        res = real_step(run_, b, lam)
        if res.total is not None:
            assert len(objs) == n + 1
            steps.append((run_, objs[-1], res))
        return res

    monkeypatch.setattr(T, "objective", obj_spy)
    monkeypatch.setattr(T, "train_step", step_spy)
    code, out, err = run(root, "--run-name", "r")
    assert code == 0, out + err
    progress = [ln for ln in err if re.match(r"^epoch 1/1 \| step \d+ \| loss ", ln)]
    assert len(progress) == len(steps) == 11  # 5 state + 6 no-state batches, every one has a usable window
    with_state = 0
    for ln, (run_, (o, x), res) in zip(progress, steps):
        has_state = bool(x.labels.available["state"].any())
        assert res.state_windows == int(x.labels.available["state"].sum())
        assert f"| state windows {res.state_windows}/{res.used} |" in ln
        # the total really contains the weighted state_ce and contrastive terms
        w = run_.main_loss.term_weights
        rebuilt = sum(w[k] * float(t.loss) for k, t in o.main.terms.items())
        rebuilt += run_.contrastive_weight * float(o.contrastive.loss) + float(o.adversary.total)
        assert res.total == pytest.approx(rebuilt, rel=1e-5, abs=1e-6)
        for term in ("state_ce", "contrastive"):  # always listed (ON), a value exactly when defined
            assert re.search(rf" {term} ({_NUM}|n/a) ", ln), ln
        if has_state:
            with_state += 1
            assert o.main.terms["state_ce"].defined and o.contrastive.defined
            assert res.terms["state_ce"] > 0 and res.terms["contrastive"] > 0
            assert re.search(rf" state_ce {_NUM} ", ln) and re.search(rf" contrastive {_NUM} ", ln), ln
            assert res.terms["state_ce"] == pytest.approx(float(o.main.terms["state_ce"].loss))
        else:
            assert " state_ce n/a " in ln and " contrastive n/a " in ln
    assert with_state == 5
    tr = read_log(root, "r")["seeds"]["5"]["epochs"][0]["train"]
    assert tr["terms"]["state_ce"]["steps_defined"] == tr["terms"]["contrastive"]["steps_defined"] == with_state
    for term in ("state_ce", "contrastive"):
        vals = [res.terms[term] for _, _, res in steps if term in res.terms]
        assert tr["terms"][term]["mean"] == pytest.approx(float(np.mean(vals)))
        assert tr["losses"][term] == pytest.approx(float(np.mean(vals)))
    assert tr["losses"]["total"] == pytest.approx(float(np.mean([res.total for _, _, res in steps])))
    on = [k for k, v in read_log(root, "r")["seeds"]["5"]["terms"].items()
          if k not in ("baselining", "branches") and v.startswith("ON")]
    for i, ln in enumerate(progress):  # running per-term defined counts on every line
        counts = " ".join(f"{k} {sum(k in r.terms for _, _, r in steps[:i + 1])}/{i + 1}" for k in on)
        assert f"| steps defined {counts} |" in ln, ln
    assert list(tr["terms"]) == on


@pytest.mark.parametrize("edit, name", [
    (lambda c: c["train"].pop("epoch"), "train.yaml epoch.state_batches_per_epoch"),
    (lambda c: c["train"].pop("epoch"), "train.yaml epoch.no_state_batches_per_epoch"),
    (lambda c: c["train"]["epoch"].pop("no_state_batches_per_epoch"), "train.yaml epoch.no_state_batches_per_epoch"),
    (lambda c: set_key(c, "train.epoch.state_batches_per_epoch", None), "train.yaml epoch.state_batches_per_epoch"),
    (lambda c: set_key(c, "train.epoch.no_state_batches_per_epoch", None),
     "train.yaml epoch.no_state_batches_per_epoch"),
])
def test_missing_or_null_epoch_key_exits_2_naming_it(tmp_path: Path, edit: Callable[[dict[str, Any]], Any],
                                                     name: str) -> None:
    root = fake_repo(tmp_path, edit)
    for args in (["--run-name", "r"], ["--tiny"]):
        code, out, _ = run(root, *args)
        assert code == 2 and name in out[-1] and "must be set" in out[-1], out
    assert not (root / "models").exists() and not (root / "logs").exists() and WAVLM_BUILDS == []


def test_an_epoch_the_data_cannot_fill_exits_2(tmp_path: Path) -> None:
    root = fake_repo(tmp_path, edits(train__epoch__no_state_batches_per_epoch=7))  # 28 clips > the 24 there are
    code, out, _ = run(root, "--run-name", "r")
    assert code == 2 and "no_state_batches_per_epoch is 7" in out[-1] and "at most 6" in out[-1]
    assert WAVLM_BUILDS == [] and not (root / "models").exists()
    code, out, err = run(root, "--tiny")  # --tiny falls back to plain batches, and says so
    assert code == 0, out + err
    assert any(ln.startswith("tiny: the configured epoch cannot be filled from 8 clips") for ln in out)
    for bad in (0, -1, 1.5, True):
        code, out, _ = run(fake_repo(tmp_path / f"v{bad}", edits(train__epoch__state_batches_per_epoch=bad)),
                           "--run-name", "r")
        assert code == 2 and "epoch.state_batches_per_epoch must be an integer >= 1" in out[-1]


def test_start_lines_and_adversary_class_check(tmp_path: Path) -> None:
    root = fake_repo(tmp_path, edits(train__max_epochs=1))
    code, out, _ = run(root, "--run-name", "r")
    assert code == 0
    assert "device cpu | precision float32 | data workers 0" in out
    assert "adversary classes (train split / model.yaml num_classes): speaker 6/6, gender 2/2, age 3/3, codec 2/2" in out
    assert any(re.match(r"^parameters: trainable [\d,]+, frozen [\d,]+$", ln) for ln in out)
    comp = [ln for ln in out if ln.startswith("epoch composition: ")]
    assert len(comp) == 1 and re.match(
        r"^epoch composition: 5 state \(matched-text\) batches \+ 6 no-state batches = 11 train batches per epoch "
        r"\| state clips per epoch 20 \(\d+ distinct\) \| optimizer steps planned \(at most\): 11 \| GRL ramp_steps "
        r"10$", comp[0]), out
    assert "note: the GRL lambda reaches grl_schedule.lambda_end within the planned steps" in out
    code, out, _ = run(fake_repo(tmp_path / "c", edits(train__max_epochs=1, train__grl_schedule__ramp_steps=12)),
                       "--run-name", "r")
    assert code == 0 and ("note: the GRL lambda will not reach grl_schedule.lambda_end in this run "
                          "(planned steps < ramp_steps)") in out
    WAVLM_BUILDS.clear()
    root2 = fake_repo(tmp_path / "b", edits(model__adversaries__codec__num_classes=3))
    code, out, _ = run(root2, "--run-name", "r")
    assert code == 2 and "model.yaml adversaries.codec.num_classes" in out[-1] and "codec 2 (train split)" in out[-1]
    assert WAVLM_BUILDS == []  # refused before this run loaded any model
    assert not (root2 / "models").exists()


# ============================================================================ refusals
@pytest.mark.parametrize("key,name", [
    ("train.optim.lr", "train.yaml optim.lr"),
    ("train.early_stopping.patience", "train.yaml early_stopping.patience"),
    ("train.early_stopping.min_delta", "train.yaml early_stopping.min_delta"),
    ("train.early_stopping.monitor", "train.yaml early_stopping.monitor"),
    ("train.max_epochs", "train.yaml max_epochs"),
    ("train.num_workers", "train.yaml num_workers"),
    ("train.optim.grad_clip_norm", "train.yaml optim.grad_clip_norm"),
    ("train.checkpoint.dir", "train.yaml checkpoint.dir"),
    ("train.logging.metrics_json", "train.yaml logging.metrics_json"),
    ("train.contrastive.temperature", "train.yaml contrastive.temperature"),
    ("train.ablation.branches", "train.yaml ablation.branches"),
    ("safety.operating_point.target_false_alarm_rate", "safety.yaml operating_point.target_false_alarm_rate"),
    ("model.heads.num_states", "model.yaml heads.num_states"),
    ("model.fusion.hidden_dim", "fusion.hidden_dim"),
    ("model.wavlm.freeze_encoder", "wavlm.freeze_encoder"),
    ("model.baselining.population_stats_path", "model.yaml baselining.population_stats_path"),
    ("train.grl_schedule.ramp_steps", "grl_schedule.ramp_steps"),
    ("model.adversaries.speaker.num_classes", "adversaries.speaker.num_classes"),
])
def test_null_config_key_exits_2_naming_it(tmp_path: Path, key: str, name: str) -> None:
    root = fake_repo(tmp_path, lambda c: set_key(c, key, None))
    code, out, _ = run(root, "--run-name", "r")
    assert code == 2 and name in out[-1] and "must be set" in out[-1], out
    assert not (root / "models").exists() and not (root / "logs").exists()


@pytest.mark.parametrize("key,value,match", [
    ("train.optim.optimizer", "sgd", "optim.optimizer must be one of ['adamw']"),
    ("train.optim.scheduler", "step", "optim.scheduler must be one of ['cosine']"),
    ("train.early_stopping.monitor", "val_loss", "early_stopping.monitor must be val_selection_score"),
    ("train.checkpoint.dir", "src/ckpt", "checkpoint.dir must be under models/"),
    ("train.logging.metrics_json", "docs/m.json", "metrics_json must be under logs/"),
    ("model.adversaries.lexical.enabled", True, "adversaries.lexical.enabled is true but no lexical targets"),
    ("train.device", "cuda", "CUDA is not available"),
])
def test_invalid_settings_exit_2(tmp_path: Path, key: str, value: Any, match: str) -> None:
    root = fake_repo(tmp_path, lambda c: set_key(c, key, value))
    code, out, _ = run(root, "--run-name", "r")
    assert code == 2 and match in out[-1], out
    assert not (root / "models").exists()


def test_missing_ffmpeg_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vaani.audio.telephony import TelephonyError
    from vaani.training import pipeline as P

    def no_ffmpeg(*a: Any, **k: Any) -> Any:
        raise TelephonyError("ffmpeg not found on PATH (system install; see requirements.txt)")

    monkeypatch.setattr(P, "telephony_augmenter", no_ffmpeg)
    root = fake_repo(tmp_path)
    code, out, _ = run(root, "--tiny", deps=make_deps(augmenter=None, codec_classes=None))  # real chain requested
    assert code == 2 and "ffmpeg not found" in out[-1]
    assert not (root / "models").exists()


def test_real_configs_load_for_training() -> None:
    """The human's configs pass the training-loop validation (configs only; no data, no model)."""
    cfgs = T.read_configs(ROOT / "configs")
    s = T.TrainSettings.from_configs(cfgs, tiny=True)
    assert s.seeds == tuple(cfgs["train"]["seeds"]) and s.max_epochs == cfgs["train"]["max_epochs"]
    assert s.patience == cfgs["train"]["early_stopping"]["patience"]
    assert s.target_far == cfgs["safety"]["operating_point"]["target_false_alarm_rate"]
    assert s.tiny_num_clips == cfgs["train"]["tiny"]["num_clips"]
    assert (s.state_batches_per_epoch, s.no_state_batches_per_epoch) == (
        cfgs["train"]["epoch"]["state_batches_per_epoch"], cfgs["train"]["epoch"]["no_state_batches_per_epoch"])
    ab =T.Ablation.from_config_and_flags(cfgs["train"], T.parse_args(["--tiny"]))
    assert ab.branches == cfgs["train"]["ablation"]["branches"]
    assert T.output_locations(ROOT, s, "tiny")[0].name == "tiny"
    assert T.config_hash(cfgs) == T.config_hash(copy.deepcopy(cfgs))


def test_real_configs_copy_names_a_nulled_key() -> None:
    cfgs = T.read_configs(ROOT / "configs")
    cfgs["train"]["early_stopping"]["min_delta"] = None
    with pytest.raises(T.Refused, match="train.yaml early_stopping.min_delta must be set"):
        T.TrainSettings.from_configs(cfgs, tiny=False)


def test_tiny_forces_cpu_even_when_the_config_says_cuda(tmp_path: Path) -> None:
    root = fake_repo(tmp_path, edits(train__device="cuda", train__num_workers=3, train__optim__mixed_precision=True))
    code, out, err = run(root, "--tiny", "--amp")
    assert code == 0, out + err
    assert any(ln.startswith("device cpu | precision float32 (mixed precision needs CUDA") and "workers 0" in ln
               for ln in out)


def test_missing_population_statistics_exit_2_naming_the_script(tmp_path: Path) -> None:
    root = fake_repo(tmp_path, stats=False)
    code, out, _ = run(root, "--run-name", "r")
    assert code == 2 and "scripts/compute_population_stats.py" in out[-1]
    assert not (root / "models").exists() and WAVLM_BUILDS == []


@pytest.mark.parametrize("what", ["loss", "gradient"])
def test_non_finite_stops_the_run_and_keeps_the_last_good_checkpoint(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str) -> None:
    root = fake_repo(tmp_path, edits(train__max_epochs=3, train__early_stopping__patience=5))
    epoch = {"now": 0}
    real_reseed, real_obj, real_norm = T._reseed, T.training_objective, T.grad_norm

    def reseed(seed: int, e: int) -> None:
        epoch["now"] = e
        real_reseed(seed, e)

    def obj(*a: Any, **k: Any) -> Any:
        if epoch["now"] == 2:
            raise FloatingPointError("training objective is not finite")
        return real_obj(*a, **k)

    def norm(params: Any, max_norm: float) -> float:
        value = real_norm(params, max_norm)
        return math.nan if epoch["now"] == 2 else value

    monkeypatch.setattr(T, "_reseed", reseed)
    monkeypatch.setattr(T, "training_objective" if what == "loss" else "grad_norm", obj if what == "loss" else norm)
    code, out, _ = run(root, "--run-name", "r")
    assert code == 1
    assert f"non-finite {what}" in out[-1] and "at epoch 2" in out[-1] and "last good checkpoint: epoch 1" in out[-1]
    d = seed_dir(root, "r")
    assert sorted(p.name for p in d.iterdir()) == ["epoch_001.pt"]
    assert ckpt(d / "epoch_001.pt")["epoch"] == 1
    entry = read_log(root, "r")["seeds"]["5"]
    assert entry["status"] == "failed" and len(entry["epochs"]) == 1


# ============================================================================ workers, payloads, isolation
def test_payload_round_trip(tmp_path: Path) -> None:
    root = fake_repo(tmp_path)
    deps = make_deps()
    st = T.setup(T.parse_args(["--run-name", "x"]), root, deps)
    r = T.build_seed(st, 5, deps, lambda _: None)
    b = r.pipe.load(r.pipe.plans("train", 0)[0], 0)
    import pickle

    back = T.from_payload(pickle.loads(pickle.dumps(T.to_payload(b))))
    assert back.clip_ids == b.clip_ids and back.label_types == b.label_types and back.augmented == b.augmented
    for k in b.inputs:
        assert torch.equal(back.inputs[k], b.inputs[k])
    for t in ("arousal", "state"):
        assert torch.equal(getattr(back.labels, t), getattr(b.labels, t))
        assert torch.equal(back.labels.available[t], b.labels.available[t])
    assert all(torch.equal(back.adversary.values[h], b.adversary.values[h]) for h in b.adversary.values)


def test_spawn_dataloader_workers_give_the_same_result(tmp_path: Path) -> None:
    """num_workers > 0 uses "spawn" worker processes (as on Windows); results equal num_workers 0.
    Telephony augmentation is OFF here because the fake augmenter's call record stays in the worker."""
    results = []
    for workers in (0, 2):
        root = fake_repo(tmp_path / f"w{workers}", edits(train__max_epochs=1, train__num_workers=workers,
                                                          telephony__apply__train_augmentation_prob=0.0))
        code, out, err = run(root, "--run-name", "r")
        assert code == 0, out + err
        assert f"data workers {workers}" in "\n".join(out)
        results.append(read_log(root, "r"))
    assert epoch_numbers(results[0]) == epoch_numbers(results[1])


def test_no_inference_module_imports_the_training_loop() -> None:
    code = r"""
import importlib, pkgutil, sys
sys.path.insert(0, sys.argv[1])
import vaani.safety, vaani.streaming, vaani.audio
mods = ["vaani.models.fusion", "vaani.models.heads", "vaani.models.wavlm_branch",
        "vaani.features.baseline", "vaani.features.egemaps"]
for pkg in (vaani.safety, vaani.streaming, vaani.audio):
    mods += [m.name for m in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + ".")]
for m in mods:
    importlib.import_module(m)
print("ENGINE", "vaani.streaming.engine" in sys.modules, "BAD", [m for m in sys.modules if m == "vaani.training.train"])
"""
    r = subprocess.run([sys.executable, "-c", code, str(SRC)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ENGINE True BAD []" in r.stdout
    for d in ("streaming", "safety", "audio", "features", "models", "eval"):
        for path in (SRC / "vaani" / d).glob("*.py"):
            text = path.read_text(encoding="utf-8")
            assert "training.train" not in text and "training import train" not in text, path.name


def test_script_is_a_thin_wrapper_with_a_main_guard() -> None:
    text = (ROOT / "scripts" / "train.py").read_text(encoding="utf-8")
    assert 'if __name__ == "__main__":' in text and "from vaani.training.train import main" in text
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), "--help"], capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0 and "--no-adversaries" in r.stdout and "--resume" in r.stdout
