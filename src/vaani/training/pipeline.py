"""Training data pipeline: frozen splits + labelled metadata -> training batches. TRAINING ONLY.

No inference module imports this file (fresh-process isolation test). It composes the
existing pieces and does not reimplement them:
- the split files written by scripts/make_splits.py (src/vaani/data/splits.py naming and age bands);
- the labelled table written by scripts/apply_labels.py (src/vaani/training/labels.py columns);
- the matched-text sampler (src/vaani/training/datasets.py) for TRAIN;
- ``Labels`` (src/vaani/models/losses.py) and ``LabelSpace`` / ``AdversaryLabels``
  (src/vaani/models/adversaries.py) for the targets;
- eGeMAPS window bounds (src/vaani/features/egemaps.py) and the telephony chain
  (src/vaani/audio/telephony.py) for windows and augmentation.

Settings (configs/*.yaml only):
- data.yaml: ``audio.sample_rate_hz``, ``subgroups.age_band_edges``, ``datasets.<key>.enabled``;
- model.yaml: ``window.length_s`` / ``window.hop_s`` (3 s / 1 s, spec);
- states_mapping.yaml: ``target_states`` (state index = position in this list);
- train.yaml: ``seeds`` (the run seed must be one of them), ``class_weighting``, ``batch_size``,
  ``contrastive.*`` (sampler group sizes), ``epoch.state_batches_per_epoch`` /
  ``epoch.no_state_batches_per_epoch`` (TRAIN epoch composition);
- telephony.yaml: ``apply.train_augmentation_prob`` (and the chain settings when it is > 0).
A needed key that is null raises :class:`PipelineConfigError` naming the key, when the part that
needs it is used (e.g. class weights need ``class_weighting``; val/test batches need ``batch_size``).

Refusals (:class:`PipelineError`): a split clip missing from the table, a clip in two partitions,
a speaker in two partitions, an excluded clip (excluded.csv) in any partition, a speaker id that
differs between a split file and the table, a dataset with both a crosscorpus file and train/val/test
files, a state not in target_states.

Labels per WINDOW (a clip's labels are repeated on each of its windows):
- state: int64 index into target_states; -1 (and available False) when the state is masked;
- arousal, valence: float; distress: float 0/1, NaN (and available False) when masked;
- availability from the table's ``*_available`` columns; ``non_real[t]`` = (label_type_t != "real");
- the label_type strings (mapped / derived / proxy) are carried in ``TrainingBatch.label_types``.

Class weights (:func:`class_weights`): TRAIN split only. ``class_weighting: inverse_frequency``:
w_s = N / (K * n_s) for each state with n_s > 0 training clips (N = training clips with a state,
K = number of such states, so the clip-weighted mean weight is 1); a state with no training
clip gets 1.0 and is listed as uncovered. Nothing is ever computed from val or test.

Windows (:func:`window_specs`): starts 0, hop, 2*hop, ... exactly as eGeMAPS windows
(features/egemaps.py ``window_bounds``); if samples remain after the last full window, ONE more
window starts at the next hop and is zero-padded to the window length; a clip shorter than one
window is one padded window. ``waveform_mask`` is True on real samples, so the end of a clip is
never dropped. The feature provider gets the same window specs (a window the eGeMAPS cache does
not have must come back with ``missing=True``). A provider with ``needs_audio = True`` (e.g.
src/vaani/training/feature_provider.py) is also given the framed window audio and mask, after
augmentation, so Branch B is computed from exactly the audio Branch A sees.

Batches:
- TRAIN (one epoch): exactly ``epoch.state_batches_per_epoch`` matched-text batches, from repeated
  passes of the matched-text sampler (pass k seeded by (run seed, epoch, k), so sentence groups,
  affects and clips are re-drawn each pass), truncated to that number; a pass with no batch is
  refused (:class:`EpochCompositionError`). Plus exactly ``epoch.no_state_batches_per_epoch``
  full batches of the training clips with no state label (``matched_text=False``, so their
  arousal/valence/distress losses count), drawn without replacement from one run permutation
  that rotates: each epoch takes the next clips after the previous epoch's. The no-state batches
  are interleaved evenly among the state batches (not appended). A clip may appear in more
  than one state batch of an epoch (different passes).
- VAL / TEST: clips in clip_id order, ``batch_size`` clips per batch, no sampler, no augmentation.
Telephony augmentation is applied to TRAIN clips only, with probability
``apply.train_augmentation_prob`` per (run seed, epoch, clip).

Adversary targets (speaker, gender, age band, codec) are returned in ``TrainingBatch.adversary``,
separate from ``TrainingBatch.inputs``. Class lists come from the TRAIN split only
(``LabelSpace.build``); unseen values are masked. codec is known only for augmented clips
(the codec used); other clips are masked. Lexical (word/phoneme-bag) targets are NOT built here:
``lexical_provider`` is the hook for a later prompt and raises if given.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterator, Mapping, Protocol, Sequence

import numpy as np
import pandas as pd
import torch
import yaml

from vaani.data.splits import EXCLUDED_NAME, MISSING, age_band
from vaani.features.egemaps import window_bounds
from vaani.models.adversaries import AdversaryLabels, LabelSpace, encode_classes
from vaani.models.losses import TARGETS, Labels
from vaani.training.datasets import MatchedTextBatchSampler, SamplerConfig, SamplerConfigError, encode_group_ids

PARTITIONS: tuple[str, ...] = ("train", "val", "test")
TRAIN = "train"
LABEL_TYPE_COLUMNS: dict[str, str] = {t: f"label_type_{t}" for t in TARGETS}
REQUIRED_COLUMNS: tuple[str, ...] = (
    "clip_id", "path", "dataset", "speaker_id", "gender", "age", "sentence_id",
    "state", "arousal", "valence", "distress", *LABEL_TYPE_COLUMNS.values(),
    *(f"{t}_available" for t in TARGETS),
)
CLASS_WEIGHTING = ("inverse_frequency",)
ADVERSARY_HEADS = ("speaker", "gender", "age", "codec")


class PipelineError(ValueError):
    """The splits and the table are inconsistent, or a batch is invalid. Nothing is trained."""


class PipelineConfigError(ValueError):
    """A needed config value is null or invalid (the message names the key)."""


class EpochCompositionError(PipelineConfigError):
    """The training data cannot fill the configured epoch (train.yaml ``epoch`` block)."""


# ============================================================================ settings
@dataclass(frozen=True)
class PipelineSettings:
    """Everything the pipeline reads from configs/*.yaml. Optional parts are None until set."""

    seed: int
    target_states: tuple[str, ...]
    sample_rate_hz: int
    window_s: float
    hop_s: float
    age_band_edges: tuple[int, ...]
    enabled: tuple[str, ...]
    class_weighting: str | None = None
    batch_size: int | None = None
    sampler: SamplerConfig | None = None
    train_augmentation_prob: float | None = None
    sampler_error: str | None = None
    state_batches_per_epoch: int | None = None
    no_state_batches_per_epoch: int | None = None

    @property
    def window_samples(self) -> int:
        return _exact_samples(self.window_s, self.sample_rate_hz, "window.length_s")

    @property
    def hop_samples(self) -> int:
        return _exact_samples(self.hop_s, self.sample_rate_hz, "window.hop_s")

    @classmethod
    def from_configs(cls, *, data: Mapping[str, Any], model: Mapping[str, Any], train: Mapping[str, Any],
                     states_mapping: Mapping[str, Any], telephony: Mapping[str, Any], seed: int) -> PipelineSettings:
        """Validate the always-needed keys; keep the part-specific ones (None when null)."""
        window = model.get("window") or {}
        needed = {
            "data.yaml audio.sample_rate_hz": (data.get("audio") or {}).get("sample_rate_hz"),
            "data.yaml subgroups.age_band_edges": (data.get("subgroups") or {}).get("age_band_edges"),
            "model.yaml window.length_s": window.get("length_s"),
            "model.yaml window.hop_s": window.get("hop_s"),
            "states_mapping.yaml target_states": states_mapping.get("target_states"),
            "train.yaml seeds": train.get("seeds"),
        }
        nulls = [k for k, v in needed.items() if v is None]
        if nulls:
            raise PipelineConfigError(f"{', '.join(nulls)} must be set (currently null)")
        seeds = train["seeds"]
        if not isinstance(seeds, list) or not seeds or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds):
            raise PipelineConfigError("train.yaml seeds must be a non-empty list of integers")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed not in seeds:
            raise PipelineConfigError(f"the run seed must be one of train.yaml seeds {seeds} (got {seed!r})")
        states = states_mapping["target_states"]
        if not isinstance(states, list) or not states or len(set(states)) != len(states):
            raise PipelineConfigError("states_mapping.yaml target_states must be a list of distinct names")
        sr = needed["data.yaml audio.sample_rate_hz"]
        if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
            raise PipelineConfigError("data.yaml audio.sample_rate_hz must be a positive integer")
        for key in ("model.yaml window.length_s", "model.yaml window.hop_s"):
            v = needed[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise PipelineConfigError(f"{key} must be a positive number")
        datasets = data.get("datasets") or {}
        enabled = tuple(sorted(k for k, b in datasets.items() if (b or {}).get("enabled") is True))
        if not enabled:
            raise PipelineConfigError("data.yaml: no dataset has enabled: true")
        cw = train.get("class_weighting")
        if cw is not None and cw not in CLASS_WEIGHTING:
            raise PipelineConfigError(f"train.yaml class_weighting must be one of {list(CLASS_WEIGHTING)} (got {cw!r})")
        bs = train.get("batch_size")
        if bs is not None and (isinstance(bs, bool) or not isinstance(bs, int) or bs < 1):
            raise PipelineConfigError("train.yaml batch_size must be a positive integer")
        sampler, sampler_error = None, None
        try:
            sampler = SamplerConfig.from_train_yaml(train)
        except SamplerConfigError as exc:
            sampler_error = str(exc)
        prob = (telephony.get("apply") or {}).get("train_augmentation_prob")
        if prob is not None and (isinstance(prob, bool) or not isinstance(prob, (int, float)) or not 0 <= prob <= 1):
            raise PipelineConfigError("telephony.yaml apply.train_augmentation_prob must be a number in [0, 1]")
        other = (train.get("augmentation") or {}).get("telephony_prob")
        if other is not None and prob is not None and other != prob:
            raise PipelineConfigError("train.yaml augmentation.telephony_prob and telephony.yaml "
                                      "apply.train_augmentation_prob disagree; set one value (telephony.yaml is used)")
        ep = train.get("epoch") or {}
        if not isinstance(ep, Mapping):
            raise PipelineConfigError("train.yaml epoch must be a mapping with state_batches_per_epoch and "
                                      "no_state_batches_per_epoch")
        n_state, n_none = ep.get("state_batches_per_epoch"), ep.get("no_state_batches_per_epoch")
        if n_state is not None and (isinstance(n_state, bool) or not isinstance(n_state, int) or n_state < 1):
            raise PipelineConfigError("train.yaml epoch.state_batches_per_epoch must be an integer >= 1")
        if n_none is not None and (isinstance(n_none, bool) or not isinstance(n_none, int) or n_none < 0):
            raise PipelineConfigError("train.yaml epoch.no_state_batches_per_epoch must be an integer >= 0")
        s = cls(seed, tuple(states), sr, float(needed["model.yaml window.length_s"]),
                float(needed["model.yaml window.hop_s"]), tuple(needed["data.yaml subgroups.age_band_edges"]),
                enabled, cw, bs, sampler, None if prob is None else float(prob), sampler_error, n_state, n_none)
        _ = s.window_samples, s.hop_samples  # validate exact sample counts now
        return s

    def need_batch_size(self) -> int:
        if self.batch_size is None:
            raise PipelineConfigError("train.yaml batch_size must be set (currently null)")
        return self.batch_size

    def need_sampler(self) -> SamplerConfig:
        if self.sampler is None:
            raise PipelineConfigError(self.sampler_error or "train.yaml contrastive.* must be set")
        return self.sampler

    def need_epoch_composition(self) -> tuple[int, int]:
        """(state batches, no-state batches) per training epoch (train.yaml ``epoch`` block)."""
        nulls = [f"train.yaml epoch.{k}" for k, v in (("state_batches_per_epoch", self.state_batches_per_epoch),
                                                      ("no_state_batches_per_epoch", self.no_state_batches_per_epoch))
                 if v is None]
        if nulls:
            raise PipelineConfigError(f"{', '.join(nulls)} must be set (currently null or missing)")
        return self.state_batches_per_epoch, self.no_state_batches_per_epoch  # type: ignore[return-value]

    def need_augmentation_prob(self) -> float:
        if self.train_augmentation_prob is None:
            raise PipelineConfigError("telephony.yaml apply.train_augmentation_prob must be set (currently null)")
        return self.train_augmentation_prob


def _exact_samples(seconds: float, sr: int, key: str) -> int:
    n = seconds * sr
    if abs(n - round(n)) > 1e-9:
        raise PipelineConfigError(f"{key} x audio.sample_rate_hz must be a whole number of samples")
    return int(round(n))


def read_configs(configs_dir: Path) -> dict[str, dict[str, Any]]:
    """The five YAML files the pipeline reads."""
    out = {}
    for name in ("data", "model", "train", "states_mapping", "telephony"):
        out[name] = yaml.safe_load((Path(configs_dir) / f"{name}.yaml").read_text(encoding="utf-8")) or {}
    return out


# ============================================================================ splits + table
def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip())


def _check_partitions(partitions: Sequence[str]) -> tuple[str, ...]:
    parts = tuple(partitions)
    if not parts or len(set(parts)) != len(parts) or not set(parts) <= set(PARTITIONS):
        raise ValueError(f"partitions must be distinct names from {PARTITIONS}")
    return tuple(p for p in PARTITIONS if p in parts)


def read_split_files(splits_dir: Path, enabled: Sequence[str],
                     partitions: Sequence[str] = PARTITIONS) -> tuple[pd.DataFrame, set[str], list[str]]:
    """(clip_id, speaker_id, partition) for the enabled datasets, the excluded clip ids, and
    the enabled datasets held out as cross-corpus (no train/val/test files).

    Only the split files of ``partitions`` are looked at and opened (training passes
    ("train", "val"), so the test split files are never opened)."""
    parts = _check_partitions(partitions)
    d = Path(splits_dir)
    excluded_path = d / EXCLUDED_NAME
    if not excluded_path.is_file():
        raise PipelineError(f"data/splits/{EXCLUDED_NAME} not found: run scripts/make_splits.py first")
    excluded = set(pd.read_csv(excluded_path, dtype=str, keep_default_na=False)["clip_id"])
    frames, held_out = [], []
    for dataset in enabled:
        names = [f"{p}_{dataset}.csv" for p in parts]
        present = [n for n in names if (d / n).is_file()]
        cross = (d / f"crosscorpus_{dataset}.csv").is_file()
        if cross and present:
            raise PipelineError(f"{dataset}: both a crosscorpus file and train/val/test files exist")
        if cross:
            held_out.append(dataset)
            continue
        if len(present) != len(names):
            raise PipelineError(f"{dataset}: missing split files {sorted(set(names) - set(present))}")
        for part, name in zip(parts, names):
            df = pd.read_csv(d / name, dtype=str, keep_default_na=False)
            if list(df.columns) != ["clip_id", "speaker_id"]:
                raise PipelineError(f"{name} must have exactly the columns clip_id, speaker_id")
            frames.append(df.assign(partition=part))
    rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["clip_id", "speaker_id",
                                                                                      "partition"])
    return rows, excluded, held_out


def check_split_rows(rows: pd.DataFrame, excluded: set[str], table: pd.DataFrame) -> None:
    """Every refusal rule for the split rows (raises PipelineError with ids, never paths)."""
    dup = sorted(set(rows["clip_id"][rows["clip_id"].duplicated()]))
    if dup:
        raise PipelineError(f"clips in more than one partition (or twice): {dup[:5]}")
    parts = rows.groupby("speaker_id")["partition"].nunique()
    if (parts > 1).any():
        raise PipelineError(f"speakers in more than one partition: {sorted(parts[parts > 1].index)[:5]}")
    leaked = sorted(set(rows["clip_id"]) & excluded)
    if leaked:
        raise PipelineError(f"excluded clips in a partition: {leaked[:5]}")
    known = dict(zip(table["clip_id"], table["speaker_id"]))
    missing = sorted(c for c in rows["clip_id"] if c not in known)
    if missing:
        raise PipelineError(f"split clips missing from the labelled table: {missing[:5]}")
    wrong = sorted(c for c, s in zip(rows["clip_id"], rows["speaker_id"]) if known[c] != s)
    if wrong:
        raise PipelineError(f"speaker_id differs between the split files and the table for clips {wrong[:5]}")


def assemble(table: pd.DataFrame, rows: pd.DataFrame, excluded: set[str], settings: PipelineSettings) -> pd.DataFrame:
    """The clips of the partitions, joined with the table on clip_id, sorted by clip_id.

    Adds ``split`` (the partition), ``speaker`` (= speaker_id) for the sampler, parsed label
    columns and the age band. The input table is not modified.
    """
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing_cols:
        raise PipelineError(f"labelled table lacks columns {missing_cols}")
    if table["clip_id"].duplicated().any():
        raise PipelineError("labelled table has duplicate clip ids")
    check_split_rows(rows, excluded, table)
    t = table.drop(columns=[c for c in ("split", "speaker") if c in table.columns])
    clips = rows[["clip_id", "partition"]].merge(t, on="clip_id", how="left", validate="one_to_one")
    clips = clips.rename(columns={"partition": "split"}).sort_values("clip_id", kind="mergesort").reset_index(drop=True)
    clips["speaker"] = clips["speaker_id"]
    for col in ("sentence_id", "state"):  # object dtype, so a missing value stays None (not NaN)
        clips[col] = pd.Series([None if _blank(v) else str(v) for v in clips[col]], index=clips.index, dtype=object)
    unknown = sorted({s for s in clips["state"] if s is not None and s not in settings.target_states})
    if unknown:
        raise PipelineError(f"states not in states_mapping.yaml target_states: {unknown}")
    for t_name in TARGETS:
        col = f"{t_name}_available"
        clips[col] = clips[col].map(lambda v: v if isinstance(v, bool) else str(v).strip() == "True")
    if (clips["state_available"] != clips["state"].notna()).any():
        raise PipelineError("state_available disagrees with the state column")
    for col in ("arousal", "valence", "distress"):
        clips[col] = clips[col].map(lambda v: math.nan if _blank(v) else float(v))
    bad_age = sorted({str(a) for a in clips["age"] if not _blank(a) and not str(a).strip().isdigit()})
    if bad_age:
        raise PipelineError(f"non-integer age values in the table: {bad_age[:5]}")
    clips["age_band"] = [age_band(None if _blank(a) else int(str(a)), settings.age_band_edges) for a in clips["age"]]
    return clips


# ============================================================================ labels
def state_indices(states: Sequence[str | None], target_states: Sequence[str]) -> torch.Tensor:
    """Position of each state in ``target_states`` (configs order); -1 where masked."""
    pos = {s: i for i, s in enumerate(target_states)}
    return torch.tensor([-1 if s is None else pos[s] for s in states], dtype=torch.long)


def make_labels(rows: pd.DataFrame, target_states: Sequence[str]) -> tuple[Labels, dict[str, tuple[str, ...]]]:
    """``Labels`` (losses.py) and the label_type strings for the given rows (one per sample)."""
    def f(col: str) -> torch.Tensor:
        return torch.tensor(rows[col].to_numpy(dtype=np.float64), dtype=torch.float32)

    available = {t: torch.tensor(rows[f"{t}_available"].to_numpy(dtype=bool)) for t in TARGETS}
    types = {t: tuple(str(v) for v in rows[col]) for t, col in LABEL_TYPE_COLUMNS.items()}
    non_real = {t: torch.tensor([v != "real" for v in types[t]], dtype=torch.bool) for t in TARGETS}
    labels = Labels(arousal=f("arousal"), valence=f("valence"), state=state_indices(list(rows["state"]), target_states),
                    distress=f("distress"), available=available, non_real=non_real)
    return labels, types


@dataclass(frozen=True)
class ClassWeights:
    weights: tuple[float, ...]  # one per target state, in target_states order
    train_counts: Mapping[str, int]
    uncovered: tuple[str, ...]


def class_weights(clips: pd.DataFrame, settings: PipelineSettings) -> ClassWeights:
    """State-CE class weights from the TRAIN split only (see the module docstring)."""
    if settings.class_weighting is None:
        raise PipelineConfigError("train.yaml class_weighting must be set (currently null)")
    train = clips[clips["split"] == TRAIN]
    counts = {s: int((train["state"] == s).sum()) for s in settings.target_states}
    n_total = sum(counts.values())
    covered = [s for s in settings.target_states if counts[s] > 0]
    if not covered:
        raise PipelineError("the train split has no clip with a state label")
    weights = tuple(n_total / (len(covered) * counts[s]) if counts[s] > 0 else 1.0 for s in settings.target_states)
    uncovered = tuple(s for s in settings.target_states if counts[s] == 0)
    return ClassWeights(weights, MappingProxyType(counts), uncovered)


# ============================================================================ windows, providers
@dataclass(frozen=True)
class WindowSpec:
    """Samples [start, end) of one window; ``padded`` = shorter than the window (zero-padded)."""

    index: int
    start: int
    end: int
    padded: bool


def window_specs(n_samples: int, window: int, hop: int, sample_rate: int) -> list[WindowSpec]:
    """eGeMAPS-aligned windows plus one padded tail window when samples remain (module docstring)."""
    if n_samples <= 0:
        raise PipelineError("a clip has no samples")
    bounds = window_bounds(n_samples, sample_rate, window / sample_rate, hop / sample_rate)
    specs = [WindowSpec(i, s, e, e - s < window) for i, (s, e, _partial) in enumerate(bounds)]
    last_end = specs[-1].end
    if last_end < n_samples:
        start = specs[-1].start + hop
        specs.append(WindowSpec(len(specs), start, n_samples, True))
    return specs


def frame(audio: np.ndarray, specs: Sequence[WindowSpec], window: int) -> tuple[np.ndarray, np.ndarray]:
    """(W, window) float32 windows and the (W, window) bool mask of real samples."""
    out = np.zeros((len(specs), window), dtype=np.float32)
    mask = np.zeros((len(specs), window), dtype=bool)
    for r, w in enumerate(specs):
        n = w.end - w.start
        out[r, :n] = audio[w.start:w.end]
        mask[r, :n] = True
    return out, mask


@dataclass(frozen=True)
class BranchB:
    """Branch B inputs for one clip's windows (fusion.py): z (W, F), missing (W, F), voiced (W,)."""

    z: np.ndarray
    missing: np.ndarray
    voiced: np.ndarray


class FeatureProvider(Protocol):
    """Branch B features for a clip's windows (e.g. a reader of the eGeMAPS cache + baselining)."""

    def __call__(self, clip: Mapping[str, Any], windows: Sequence[WindowSpec]) -> BranchB: ...


class AudioFeatureProvider(Protocol):
    """Branch B computed from the window audio the model sees (after any telephony augmentation).

    A provider with ``needs_audio = True`` is also given the framed windows: ``audio`` (W, window)
    float32, zero-padded, and ``mask`` (W, window) bool, True on real samples (see :func:`frame`).
    """

    needs_audio: bool

    def __call__(self, clip: Mapping[str, Any], windows: Sequence[WindowSpec], *,
                 audio: np.ndarray, mask: np.ndarray) -> BranchB: ...


class WaveformProvider(Protocol):
    """Mono float audio at ``audio.sample_rate_hz`` for one clip row."""

    def __call__(self, clip: Mapping[str, Any]) -> np.ndarray: ...


class Augmenter(Protocol):
    """Telephony augmentation: (audio, sample_rate, clip_id) -> (audio at the same rate, codec used)."""

    def __call__(self, audio: np.ndarray, sample_rate: int, clip_id: str) -> tuple[np.ndarray, str]: ...


class RawAudioProvider:
    """Reads the clip from the raw dataset folder and resamples in memory (loaders.load_mono_resampled).

    The labelled table has no processed-16-kHz-audio column, so this default reads
    ``paths.raw_dir / datasets.<key>.root / path`` (needs human confirmation; see the report).
    """

    def __init__(self, data_cfg: Mapping[str, Any], sample_rate: int) -> None:
        raw = (data_cfg.get("paths") or {}).get("raw_dir")
        if raw is None:
            raise PipelineConfigError("data.yaml paths.raw_dir must be set (currently null)")
        self.roots = {k: Path(raw) / b["root"] for k, b in (data_cfg.get("datasets") or {}).items()
                      if (b or {}).get("enabled") is True and (b or {}).get("root") is not None}
        self.sample_rate = sample_rate

    def __call__(self, clip: Mapping[str, Any]) -> np.ndarray:
        from vaani.data.loaders import load_mono_resampled

        return load_mono_resampled(self.roots[clip["dataset"]], clip["path"], self.sample_rate)


class TelephonyAugmenter:
    """Augmenter around ``TelephonySimulator``; a class (not a closure) so it pickles into
    "spawn" DataLoader workers."""

    def __init__(self, simulator: Any) -> None:
        self.simulator = simulator

    def __call__(self, audio: np.ndarray, sr: int, clip_id: str) -> tuple[np.ndarray, str]:
        res = self.simulator.simulate(audio, sr, clip_id)
        return res.audio.astype(np.float32), res.codec_used


def telephony_augmenter(telephony_cfg: Mapping[str, Any], sample_rate: int) -> tuple[Augmenter, tuple[str, ...]]:
    """An augmenter from configs/telephony.yaml (needs ffmpeg) and its codec class list."""
    from vaani.audio.telephony import TelephonyConfig, TelephonyConfigError, TelephonySimulator

    try:
        cfg = TelephonyConfig.from_dict(telephony_cfg)
    except TelephonyConfigError as exc:
        raise PipelineConfigError(f"telephony.yaml: {exc}") from exc
    if cfg.output_hz != sample_rate or cfg.input_hz != sample_rate:
        raise PipelineConfigError("telephony.yaml sample_rates.input_hz/output_hz must equal data.yaml "
                                  "audio.sample_rate_hz")
    return TelephonyAugmenter(TelephonySimulator(cfg)), tuple(sorted(set(cfg.codec_choices) | {cfg.fallback}))


# ============================================================================ batches
@dataclass(frozen=True)
class BatchPlan:
    """Clip positions (rows of ``TrainingPipeline.clips``) of one batch."""

    partition: str
    positions: tuple[int, ...]
    matched_text: bool


@dataclass(frozen=True)
class TrainingBatch:
    """One batch of WINDOWS. ``inputs`` holds model inputs only; adversary targets are separate."""

    partition: str
    inputs: Mapping[str, torch.Tensor]  # waveform, waveform_mask, z, missing, voiced
    labels: Labels
    label_types: Mapping[str, tuple[str, ...]]  # per window: mapped / derived / proxy
    adversary: AdversaryLabels  # TRAINING ONLY: speaker, gender, age band, codec
    sentence_id: torch.Tensor  # batch-local codes for the contrastive loss
    speaker_id: torch.Tensor
    clip_ids: tuple[str, ...]  # per window
    window_clip: torch.Tensor  # (W,) index of the window's clip in ``clips``
    clips: tuple[str, ...]
    augmented: tuple[bool, ...]  # per clip
    matched_text: bool


def _crc(s: str) -> int:
    return zlib.crc32(s.encode("utf-8"))


def pass_seed(seed: int, epoch: int, k: int) -> int:
    """Sampler seed of pass ``k`` of ``epoch`` (derived from the run seed)."""
    return int(np.random.SeedSequence([seed, epoch, k]).generate_state(1)[0])


def interleave(state: Sequence[BatchPlan], no_state: Sequence[BatchPlan]) -> list[BatchPlan]:
    """Spread ``no_state`` evenly among ``state``: batch i of n sits at (i + 1/2) / n of the epoch
    (exact integer comparison; a state batch goes first on a tie). Order within each list is kept."""
    s, m = len(state), len(no_state)
    keys = [((2 * i + 1) * m, 0, i) for i in range(s)] + [((2 * j + 1) * s, 1, j) for j in range(m)]
    return [state[i] if kind == 0 else no_state[i] for _, kind, i in sorted(keys)]


class TrainingPipeline:
    """Splits + labelled table -> deterministic batches (see the module docstring)."""

    def __init__(self, table: pd.DataFrame, splits_dir: Path, settings: PipelineSettings, *,
                 features: FeatureProvider | AudioFeatureProvider, waveforms: WaveformProvider,
                 augmenter: Augmenter | None = None,
                 codec_classes: Sequence[str] | None = None, lexical_provider: Any = None,
                 partitions: Sequence[str] = PARTITIONS) -> None:
        """``partitions``: the split files to read (default all three); a partition not read has
        no clips. Training passes ("train", "val") so the test split files are never opened."""
        if lexical_provider is not None:
            raise NotImplementedError("lexical (word/phoneme-bag) adversary targets are built in a later prompt")
        self.settings = settings
        self.partitions = _check_partitions(partitions)
        rows, excluded, self.held_out = read_split_files(splits_dir, settings.enabled, self.partitions)
        self.clips = assemble(table, rows, excluded, settings)
        self.features = features
        self.waveforms = waveforms
        self.augmenter = augmenter
        train = self.clips[self.clips["split"] == TRAIN]
        self.label_space = LabelSpace.build(
            split=TRAIN,
            speaker=list(train["speaker_id"]),
            gender=[None if _blank(g) else g for g in train["gender"]],
            age=[None if b == MISSING else b for b in train["age_band"]],
            codec=list(codec_classes) if codec_classes else None,
        )

    @classmethod
    def from_root(cls, root: Path, seed: int, *, features: FeatureProvider | AudioFeatureProvider,
                  waveforms: WaveformProvider | None = None,
                  augmenter: Augmenter | None = None, codec_classes: Sequence[str] | None = None,
                  configs_dir: Path | None = None, partitions: Sequence[str] = PARTITIONS) -> TrainingPipeline:
        """Read configs/, data/processed/metadata_labelled.csv and data/splits/ under ``root``
        (only the split files of ``partitions``)."""
        cfgs = read_configs(configs_dir or Path(root) / "configs")
        settings = PipelineSettings.from_configs(seed=seed, **cfgs)
        source = Path(root) / "data" / "processed" / "metadata_labelled.csv"
        if not source.is_file():
            raise PipelineError("data/processed/metadata_labelled.csv not found: run scripts/apply_labels.py first")
        table = pd.read_csv(source, dtype=str, keep_default_na=False)
        if augmenter is None and (settings.train_augmentation_prob or 0) > 0:
            augmenter, codec_classes = telephony_augmenter(cfgs["telephony"], settings.sample_rate_hz)
        return cls(table, Path(root) / "data" / "splits", settings, features=features,
                   waveforms=waveforms or RawAudioProvider(cfgs["data"], settings.sample_rate_hz),
                   augmenter=augmenter, codec_classes=codec_classes, partitions=partitions)

    # -------------------------------------------------------------- plans
    def positions(self, partition: str) -> list[int]:
        if partition not in PARTITIONS:
            raise ValueError(f"partition must be one of {PARTITIONS}")
        return [int(i) for i in np.flatnonzero((self.clips["split"] == partition).to_numpy())]

    def plans(self, partition: str, epoch: int = 0) -> list[BatchPlan]:
        """Batch plans (clip positions only; nothing is read)."""
        if partition != TRAIN:
            size = self.settings.need_batch_size()
            pos = self.positions(partition)  # clips are sorted by clip_id
            return [BatchPlan(partition, tuple(pos[i:i + size]), False) for i in range(0, len(pos), size)]
        n_state, n_none = self.settings.need_epoch_composition()
        return interleave(self.state_plans(epoch, n_state), self.no_state_plans(epoch, n_none))

    def state_plans(self, epoch: int, count: int) -> list[BatchPlan]:
        """``count`` matched-text batches for ``epoch``: repeated passes of the matched-text sampler,
        pass k seeded by (run seed, epoch, k), truncated to exactly ``count``."""
        cfg = self.settings.need_sampler()
        out: list[BatchPlan] = []
        k = 0
        while len(out) < count:
            sampler = MatchedTextBatchSampler(self.clips, cfg, pass_seed(self.settings.seed, epoch, k))
            batches = sampler.epoch_batches(epoch)
            if not batches:
                raise EpochCompositionError(
                    f"the matched-text sampler yielded no batch (epoch {epoch}, pass {k}): the training split has "
                    "too few state-labelled clips for one batch with the train.yaml contrastive settings")
            out += [BatchPlan(TRAIN, b.indices, b.matched_text) for b in batches]
            k += 1
        return out[:count]

    def no_state_clips(self) -> list[int]:
        """Positions of the TRAIN clips with no state label, in clip_id order."""
        return [p for p in self.positions(TRAIN) if self.clips.at[p, "state"] is None]

    def no_state_plans(self, epoch: int, count: int) -> list[BatchPlan]:
        """``count`` full batches of TRAIN clips with no state label, drawn without replacement.

        One permutation of those clips per run (run seed); epoch e takes the next ``count *
        batch_size`` clips of it, wrapping around, starting where epoch e-1 stopped, so successive
        epochs cover different clips. The chosen clips are shuffled per (run seed, epoch)."""
        if count == 0:
            return []
        size = self.settings.need_batch_size()
        pool = self.no_state_clips()
        need = count * size
        if len(pool) < need:
            raise EpochCompositionError(
                f"train.yaml epoch.no_state_batches_per_epoch is {count} (x batch_size {size} = {need} clips) but "
                f"the training split has {len(pool)} clips with no state label; at most {len(pool) // size} "
                "batch(es) can be drawn without replacement")
        perm = np.random.default_rng([self.settings.seed, 1]).permutation(len(pool))
        start = (epoch * need) % len(pool)
        take = [pool[perm[(start + i) % len(pool)]] for i in range(need)]
        take = [take[i] for i in np.random.default_rng([self.settings.seed, epoch, 1]).permutation(need)]
        return [BatchPlan(TRAIN, tuple(take[i:i + size]), False) for i in range(0, need, size)]

    # -------------------------------------------------------------- loading
    def _augment(self, clip_id: str, epoch: int) -> bool:
        prob = self.settings.need_augmentation_prob()
        if prob == 0:
            return False
        if self.augmenter is None:
            raise PipelineConfigError("telephony augmentation is enabled but no augmenter is available")
        rng = np.random.default_rng([self.settings.seed, epoch, _crc(clip_id)])
        return bool(rng.random() < prob)

    def load(self, plan: BatchPlan, epoch: int = 0) -> TrainingBatch:
        """Read audio, augment (TRAIN only), frame into windows and attach labels and targets."""
        s = self.settings
        win, hop = s.window_samples, s.hop_samples
        waves, masks, zs, miss, voiced, owner, augmented, codecs = [], [], [], [], [], [], [], []
        for k, p in enumerate(plan.positions):
            row = self.clips.iloc[p].to_dict()
            audio = np.asarray(self.waveforms(row), dtype=np.float32)
            if audio.ndim != 1 or not np.isfinite(audio).all():
                raise PipelineError(f"waveform of clip {row['clip_id']!r} must be finite mono audio")
            codec = None
            aug = plan.partition == TRAIN and self._augment(row["clip_id"], epoch)
            if aug:
                audio, codec = self.augmenter(audio, s.sample_rate_hz, row["clip_id"])  # type: ignore[misc]
                audio = np.asarray(audio, dtype=np.float32)
            augmented.append(aug)
            specs = window_specs(audio.shape[0], win, hop, s.sample_rate_hz)
            w, m = frame(audio, specs, win)
            if getattr(self.features, "needs_audio", False) is True:  # on-the-fly provider: same audio as the model
                feats = self.features(row, specs, audio=w, mask=m)
            else:
                feats = self.features(row, specs)
            n = len(specs)
            if feats.z.shape[0] != n or feats.missing.shape != feats.z.shape or feats.voiced.shape != (n,):
                raise PipelineError(f"feature provider returned wrong shapes for clip {row['clip_id']!r}")
            waves.append(w)
            masks.append(m)
            zs.append(np.asarray(feats.z, dtype=np.float32))
            miss.append(np.asarray(feats.missing, dtype=bool))
            voiced.append(np.asarray(feats.voiced, dtype=bool))
            owner += [k] * n
            codecs += [codec] * n
        if len({z.shape[1] for z in zs}) > 1:
            raise PipelineError("feature provider returned different feature counts within a batch")
        rows = self.clips.iloc[[plan.positions[k] for k in owner]].reset_index(drop=True)
        labels, types = make_labels(rows, s.target_states)
        inputs = {
            "waveform": torch.from_numpy(np.concatenate(waves)),
            "waveform_mask": torch.from_numpy(np.concatenate(masks)),
            "z": torch.from_numpy(np.concatenate(zs)),
            "missing": torch.from_numpy(np.concatenate(miss)),
            "voiced": torch.from_numpy(np.concatenate(voiced)),
        }
        return TrainingBatch(
            partition=plan.partition, inputs=MappingProxyType(inputs), labels=labels,
            label_types=MappingProxyType(types), adversary=self._adversary(rows, codecs),
            sentence_id=encode_group_ids(list(rows["sentence_id"])), speaker_id=encode_group_ids(list(rows["speaker"])),
            clip_ids=tuple(rows["clip_id"]), window_clip=torch.tensor(owner, dtype=torch.long),
            clips=tuple(self.clips.at[p, "clip_id"] for p in plan.positions), augmented=tuple(augmented),
            matched_text=plan.matched_text,
        )

    def _adversary(self, rows: pd.DataFrame, codecs: Sequence[str | None]) -> AdversaryLabels:
        classes = self.label_space.classes
        source = {
            "speaker": list(rows["speaker_id"]),
            "gender": [None if _blank(g) else g for g in rows["gender"]],
            "age": [None if b == MISSING else b for b in rows["age_band"]],
            "codec": list(codecs),
        }
        values, available = {}, {}
        for head in ADVERSARY_HEADS:
            if head in classes:
                values[head], available[head] = encode_classes(source[head], classes[head])
        return AdversaryLabels(values=values, available=available)

    def batches(self, partition: str, epoch: int = 0) -> Iterator[TrainingBatch]:
        for plan in self.plans(partition, epoch):
            yield self.load(plan, epoch)

    # -------------------------------------------------------------- summary
    def summary_lines(self) -> list[str]:
        """Clips per partition and state, distress counts, class weights, uncovered states. No paths."""
        lines = []
        for part in PARTITIONS:
            c = self.clips[self.clips["split"] == part]
            st = c["state"].map(lambda v: "no state" if v is None else v).value_counts()
            states = ", ".join(f"{s} {int(st.get(s, 0))}" for s in (*self.settings.target_states, "no state"))
            d = c["distress"]
            lines.append(f"{part}: clips {len(c)}, speakers {c['speaker_id'].nunique()}")
            lines.append(f"  clips per state: {states}")
            lines.append(f"  distress (proxy): positive {int((d == 1).sum())}, negative {int((d == 0).sum())}, "
                         f"masked {int(d.isna().sum())}")
        for h in self.held_out:
            lines.append(f"{h}: cross-corpus hold-out (not used for training)")
        try:
            cw = class_weights(self.clips, self.settings)
        except PipelineConfigError as exc:
            lines.append(f"class weights: not computed ({exc})")
            lines.append("uncovered states: " + ", ".join(
                s for s in self.settings.target_states if not (self.clips[self.clips["split"] == TRAIN]["state"] == s).any()))
        else:
            lines.append("class weights (train only): " + ", ".join(
                f"{s} {w:.4f}" for s, w in zip(self.settings.target_states, cw.weights)))
            lines.append("uncovered states (weight 1.0): " + (", ".join(cw.uncovered) or "none"))
        return lines
