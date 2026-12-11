"""Post-hoc leakage probes on FROZEN features (OFFLINE evaluation; never used at inference).

Question answered: after training, how much gender / speaker / word information can a
fresh, small classifier still read from the model's representation?

Protocol (:func:`leakage_probe`):
    1. Features are frozen: tensors are detached and copied to NumPy, so no gradient can
       reach the model.
    2. Standardise with mean/std of the TRAIN indices only.
    3. Fit a fresh logistic regression (scikit-learn; seed, C, max_iter from
       configs/eval.yaml ``probes``) on the TRAIN indices only. The evaluation labels are not
       read until the classifier is fitted, and nothing is tuned on the evaluation data.
    4. Score on the held-out indices with UAR (balanced accuracy), reported next to chance
       (1 / number of classes present in the evaluation labels) and the sample counts.
       A leakage claim is "score vs chance", never plain accuracy.

Speaker identity: a classifier cannot name a speaker it never saw, so a speaker-INDEPENDENT
split would trivially score 0. The speaker probe therefore uses a WITHIN-speaker split of
utterances (:func:`within_speaker_split`): every speaker in the evaluation part also has
utterances in the training part, and the probe asks whether held-out utterances of known
speakers can be attributed to the right speaker. Speakers with a single utterance are used
for training only. This must be stated wherever the speaker probe is reported.

Word information (:func:`multilabel_leakage_probe`): one binary probe per vocabulary token
(present / absent), averaged; chance is the mean per-token chance (0.5 when the token
varies in the evaluation rows).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Hashable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression

from vaani.eval.metrics import uar


class ProbeConfigError(ValueError):
    """configs/eval.yaml ``probes`` block is incomplete or invalid."""


@dataclass(frozen=True)
class ProbeConfig:
    """Probe settings (configs/eval.yaml -> probes)."""

    seed: int
    C: float
    max_iter: int
    speaker_eval_fraction: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ProbeConfigError("probes.seed must be an integer")
        if isinstance(self.C, bool) or not isinstance(self.C, (int, float)) or not math.isfinite(self.C) or self.C <= 0:
            raise ProbeConfigError("probes.C must be a finite number > 0")
        if isinstance(self.max_iter, bool) or not isinstance(self.max_iter, int) or self.max_iter < 1:
            raise ProbeConfigError("probes.max_iter must be a positive integer")
        f = self.speaker_eval_fraction
        if f is not None and (isinstance(f, bool) or not isinstance(f, (int, float)) or not 0 < f < 1):
            raise ProbeConfigError("probes.speaker_eval_fraction must be in (0, 1)")

    @classmethod
    def from_eval_yaml(cls, cfg: Mapping[str, Any]) -> ProbeConfig:
        p = cfg.get("probes") or {}
        missing = [f"probes.{k}" for k in ("seed", "C", "max_iter") if p.get(k) is None]
        if missing:
            raise ProbeConfigError(f"eval.yaml: {', '.join(missing)} must be set (currently null)")
        return cls(seed=p["seed"], C=p["C"], max_iter=p["max_iter"],
                   speaker_eval_fraction=p.get("speaker_eval_fraction"))


@dataclass(frozen=True)
class ProbeResult:
    """Score of one probe, to be read against ``chance``."""

    label_name: str
    score_uar: float
    chance: float
    n_train: int
    n_eval: int
    n_classes_eval: int
    eval_predictions: NDArray[Any]

    @property
    def above_chance(self) -> float:
        return self.score_uar - self.chance


def _frozen(features: Any) -> NDArray[np.float64]:
    """(N, D) float64 copy with no link to any autograd graph."""
    if hasattr(features, "detach"):  # torch.Tensor
        features = features.detach().cpu().numpy()
    x = np.array(features, dtype=np.float64, copy=True)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError("features must be a 2-D array (N >= 2 samples, D >= 1)")
    if not np.isfinite(x).all():
        raise ValueError("features contain NaN or inf")
    return x


def _indices(idx: Any, n: int, name: str) -> NDArray[np.int64]:
    a = np.asarray(idx)
    if a.ndim != 1 or a.size == 0 or not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"{name} must be a non-empty 1-D integer array")
    if a.min() < 0 or a.max() >= n or np.unique(a).size != a.size:
        raise ValueError(f"{name} must hold unique indices in [0, {n})")
    return a.astype(np.int64)


def leakage_probe(
    features: Any,
    labels: Sequence[Hashable] | NDArray[Any],
    train_idx: Any,
    eval_idx: Any,
    config: ProbeConfig,
    label_name: str = "",
) -> ProbeResult:
    """Fit on ``train_idx`` only, score UAR on ``eval_idx`` (see module docstring)."""
    x = _frozen(features)
    y = np.asarray(labels)
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError("labels must be 1-D with one label per feature row")
    tr = _indices(train_idx, x.shape[0], "train_idx")
    ev = _indices(eval_idx, x.shape[0], "eval_idx")
    if np.intersect1d(tr, ev).size:
        raise ValueError("train_idx and eval_idx overlap")

    # ---- fit: only TRAIN rows (features and labels) are read here
    y_tr = y[tr]
    if np.unique(y_tr).size < 2:
        raise ValueError("training labels need at least 2 classes")
    mean = x[tr].mean(axis=0)
    std = x[tr].std(axis=0)
    std = np.where(std > 0, std, 1.0)
    clf = LogisticRegression(C=float(config.C), max_iter=config.max_iter, random_state=config.seed)
    clf.fit((x[tr] - mean) / std, y_tr)

    # ---- evaluate: evaluation labels are read only now
    pred = clf.predict((x[ev] - mean) / std)
    y_ev = y[ev]
    k = int(np.unique(y_ev).size)
    return ProbeResult(
        label_name=label_name,
        score_uar=uar(y_ev, pred),
        chance=1.0 / k,
        n_train=int(tr.size),
        n_eval=int(ev.size),
        n_classes_eval=k,
        eval_predictions=pred,
    )


def within_speaker_split(
    speaker_ids: Sequence[Hashable], eval_fraction: float, seed: int
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Split utterances so every evaluation speaker also appears in training.

    Per speaker with n >= 2 utterances: max(1, floor(n * eval_fraction)) utterances, capped at
    n - 1, go to evaluation (chosen with ``seed``); the rest to training. Speakers with one
    utterance go to training only.
    """
    if not 0 < eval_fraction < 1:
        raise ValueError("eval_fraction must be in (0, 1)")
    ids = np.asarray([str(s) for s in speaker_ids])
    rng = np.random.default_rng(seed)
    train: list[int] = []
    held: list[int] = []
    for spk in sorted(set(ids.tolist())):
        rows = np.flatnonzero(ids == spk)
        if rows.size < 2:
            train.extend(rows.tolist())
            continue
        n_eval = min(rows.size - 1, max(1, math.floor(rows.size * eval_fraction)))
        perm = rng.permutation(rows)
        held.extend(perm[:n_eval].tolist())
        train.extend(perm[n_eval:].tolist())
    if not held:
        raise ValueError("no speaker has >= 2 utterances; a within-speaker probe is impossible")
    return np.sort(np.array(train, dtype=np.int64)), np.sort(np.array(held, dtype=np.int64))


def speaker_leakage_probe(features: Any, speaker_ids: Sequence[Hashable], config: ProbeConfig) -> ProbeResult:
    """Speaker-identity probe on a WITHIN-speaker utterance split (see module docstring)."""
    if config.speaker_eval_fraction is None:
        raise ProbeConfigError("probes.speaker_eval_fraction must be set for the speaker probe")
    tr, ev = within_speaker_split(speaker_ids, config.speaker_eval_fraction, config.seed)
    return leakage_probe(features, np.asarray([str(s) for s in speaker_ids]), tr, ev, config,
                         label_name="speaker (within-speaker split)")


@dataclass(frozen=True)
class MultilabelProbeResult:
    """Mean per-token UAR over the tokens that could be probed, and the mean per-token chance
    (0.5 per token, or 1.0 for a token that is constant in the evaluation rows)."""

    score_uar: float
    chance: float
    n_tokens_probed: int
    n_tokens_skipped: int
    n_train: int
    n_eval: int


def multilabel_leakage_probe(
    features: Any, multi_hot: Any, train_idx: Any, eval_idx: Any, config: ProbeConfig
) -> MultilabelProbeResult:
    """One binary :func:`leakage_probe` per token column, averaged.

    A token is skipped when it is constant in the training rows (nothing to fit); the count
    of skipped tokens is reported.
    """
    y = np.asarray(multi_hot)
    if y.ndim != 2:
        raise ValueError("multi_hot must be (N, V)")
    tr = np.asarray(train_idx)
    scores: list[float] = []
    chances: list[float] = []
    skipped = 0
    for j in range(y.shape[1]):
        if np.unique(y[tr, j]).size < 2:
            skipped += 1
            continue
        r = leakage_probe(features, y[:, j], train_idx, eval_idx, config)
        scores.append(r.score_uar)
        chances.append(r.chance)  # 0.5, or 1.0 if the token is constant in the evaluation rows
    if not scores:
        raise ValueError("no token varies in the training rows; nothing to probe")
    return MultilabelProbeResult(
        score_uar=float(np.mean(scores)), chance=float(np.mean(chances)), n_tokens_probed=len(scores),
        n_tokens_skipped=skipped, n_train=int(np.asarray(train_idx).size), n_eval=int(np.asarray(eval_idx).size),
    )
