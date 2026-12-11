"""Matched-text batch sampler (TRAINING ONLY). Yields row indices; never reads audio.

Input: a metadata table (pandas DataFrame) with columns
    clip_id, speaker, sentence_id, state, split
one row per clip. ``state`` / ``sentence_id`` may be missing (None/NaN).

Only rows with ``split == "train"`` AND a state label are ever sampled; the sampler refuses
to be built for any other split. Indices are POSITIONS (0..len-1) in the table.

Matched-text mode (some training row has a sentence id). Each epoch:
    1. Eligible sentences: those with at least ``affects_per_sentence`` distinct states.
    2. They are shuffled (seeded by (seed, epoch)) and taken ``sentences_per_batch`` at a time;
       an incomplete last group is dropped, so EVERY batch has the full group structure.
    3. Per sentence, ``affects_per_sentence`` of its states are chosen at random.
    4. Per (sentence, state) cell, up to ``clips_per_affect`` clips: shuffled, then distinct
       speakers first, so a cell has more than one speaker where the data allows.
    Rows without a sentence id are not used in this mode.
Fallback mode (no training row has a sentence id, e.g. free speech): ordinary seeded
shuffling of the eligible rows into batches of
``sentences_per_batch * affects_per_sentence * clips_per_affect``; each batch reports
``matched_text=False``.

Deterministic for a given (seed, epoch). Group sizes come from configs/train.yaml
(``contrastive``), null until a human sets them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Hashable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

REQUIRED_COLUMNS = ("clip_id", "speaker", "sentence_id", "state", "split")
TRAIN_SPLIT = "train"


class SamplerConfigError(ValueError):
    """Sampler settings missing/invalid, or a non-training split was requested."""


@dataclass(frozen=True)
class SamplerConfig:
    """Group sizes (configs/train.yaml -> contrastive)."""

    sentences_per_batch: int
    affects_per_sentence: int
    clips_per_affect: int

    def __post_init__(self) -> None:
        for name in ("sentences_per_batch", "affects_per_sentence", "clips_per_affect"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise SamplerConfigError(f"contrastive.{name} must be a positive integer (got {v!r})")
        if self.affects_per_sentence < 2:
            raise SamplerConfigError("contrastive.affects_per_sentence must be >= 2 (same-sentence negatives)")

    @property
    def batch_size(self) -> int:
        """Maximum clips per batch."""
        return self.sentences_per_batch * self.affects_per_sentence * self.clips_per_affect

    @classmethod
    def from_train_yaml(cls, cfg: Mapping[str, Any]) -> SamplerConfig:
        c = cfg.get("contrastive") or {}
        keys = ("sentences_per_batch", "affects_per_sentence", "clips_per_affect")
        missing = [f"contrastive.{k}" for k in keys if c.get(k) is None]
        if missing:
            raise SamplerConfigError(f"train.yaml: {', '.join(missing)} must be set (currently null)")
        return cls(**{k: c[k] for k in keys})


@dataclass(frozen=True)
class SampledBatch:
    """Row positions for one batch. ``groups`` = ((sentence_id, state, positions), ...);
    empty in fallback mode."""

    indices: tuple[int, ...]
    matched_text: bool
    groups: tuple[tuple[Hashable, Hashable, tuple[int, ...]], ...] = ()


def _missing(v: Any) -> bool:
    """None, NaN, pd.NA or NaT."""
    if v is None:
        return True
    try:
        return bool(pd.api.types.is_scalar(v) and pd.isna(v))
    except (TypeError, ValueError):
        return False


class MatchedTextBatchSampler:
    """Seeded matched-text batches over the TRAINING rows of a metadata table."""

    def __init__(self, metadata: pd.DataFrame, config: SamplerConfig, seed: int, split: str = TRAIN_SPLIT) -> None:
        if split != TRAIN_SPLIT:
            raise SamplerConfigError(f"the matched-text sampler uses the '{TRAIN_SPLIT}' split only (got {split!r})")
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in metadata.columns]
        if missing_cols:
            raise SamplerConfigError(f"metadata is missing columns {missing_cols}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise SamplerConfigError("seed must be an integer")
        self.config = config
        self.seed = seed
        rows = [
            (pos, r.speaker, r.sentence_id, r.state)
            for pos, r in enumerate(metadata[list(REQUIRED_COLUMNS)].itertuples(index=False))
            if r.split == TRAIN_SPLIT and not _missing(r.state)
        ]
        self._eligible = tuple(pos for pos, *_ in rows)
        # sentence -> state -> [(position, speaker)], keys sorted for determinism
        cells: dict[Hashable, dict[Hashable, list[tuple[int, Hashable]]]] = {}
        for pos, spk, sent, state in rows:
            if not _missing(sent):
                cells.setdefault(sent, {}).setdefault(state, []).append((pos, spk))
        self.matched_text = bool(cells)
        self._cells = {
            s: {st: cells[s][st] for st in sorted(cells[s], key=str)}
            for s in sorted(cells, key=str)
            if len(cells[s]) >= config.affects_per_sentence
        }

    def epoch_batches(self, epoch: int) -> list[SampledBatch]:
        """All batches for ``epoch`` (same (seed, epoch) -> same batches)."""
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be an integer >= 0")
        rng = np.random.default_rng([self.seed, epoch])
        if not self.matched_text:
            return self._fallback(rng)
        c = self.config
        sentences = list(self._cells)
        order = [sentences[i] for i in rng.permutation(len(sentences))]
        batches: list[SampledBatch] = []
        for start in range(0, len(order) - c.sentences_per_batch + 1, c.sentences_per_batch):
            groups = []
            for sent in order[start:start + c.sentences_per_batch]:
                states = list(self._cells[sent])
                for k in sorted(rng.choice(len(states), size=c.affects_per_sentence, replace=False)):
                    st = states[k]
                    groups.append((sent, st, self._pick_clips(self._cells[sent][st], rng)))
            idx = tuple(p for _, _, ps in groups for p in ps)
            batches.append(SampledBatch(indices=idx, matched_text=True, groups=tuple(groups)))
        return batches

    def _pick_clips(self, clips: Sequence[tuple[int, Hashable]], rng: np.random.Generator) -> tuple[int, ...]:
        """Up to clips_per_affect clips: one per distinct speaker first, then the rest."""
        shuffled = [clips[i] for i in rng.permutation(len(clips))]
        first, rest, seen = [], [], set()
        for pos, spk in shuffled:
            key = None if _missing(spk) else spk
            if key is not None and key not in seen:
                seen.add(key)
                first.append(pos)
            else:
                rest.append(pos)
        return tuple((first + rest)[: self.config.clips_per_affect])

    def _fallback(self, rng: np.random.Generator) -> list[SampledBatch]:
        order = [self._eligible[i] for i in rng.permutation(len(self._eligible))]
        size = self.config.batch_size
        return [SampledBatch(indices=tuple(order[i:i + size]), matched_text=False)
                for i in range(0, len(order), size)]


def encode_group_ids(values: Sequence[Hashable]) -> torch.Tensor:
    """Batch-local int64 codes for sentence or speaker ids; missing -> -1 (unknown)."""
    codes: dict[Hashable, int] = {}
    out = [(-1 if _missing(v) else codes.setdefault(v, len(codes))) for v in values]
    return torch.tensor(out, dtype=torch.long)


def contrastive_ids(metadata: pd.DataFrame, indices: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """(sentence_id, speaker_id) int64 codes for the rows of a batch, for the contrastive loss."""
    rows = metadata.iloc[list(indices)]
    return encode_group_ids(rows["sentence_id"].tolist()), encode_group_ids(rows["speaker"].tolist())
