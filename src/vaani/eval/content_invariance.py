"""Content-invariance check (task A5-lite). Offline analysis; no audio, no model, no embedding probe.

Used by scripts/content_invariance.py. Two parts, both on the main model's CLEAN TEST clips as
cached by ``scripts/evaluate.py --partition test --final`` (outputs/a2/predictions_test.csv.gz):

(a) Text-only baseline. The ONLY input is the sentence id (one-hot; CREMA-D sentence ids and
    RAVDESS statement ids are separate values, as in data/processed/metadata_labelled.csv). A
    logistic regression predicting the 4 trained states is fitted on the TRAIN split labels and
    evaluated on the SAME clips as the main model. It knows what is said and nothing about how,
    so its UAR shows how much of the state the words alone give away on these corpora.
(b) From the cached TEST predictions only: the main model's UAR per CREMA-D sentence, and the
    matched-pair check: within one speaker and one sentence, pairs of clips with DIFFERENT true
    states, and the fraction of those pairs whose predicted states also differ.

CIs: the speaker-level bootstrap of :func:`vaani.eval.evaluation.speaker_bootstrap` (same method,
resamples and seed as the evaluation report). Nothing is tuned: the baseline's settings are fixed
here. This module imports nothing training-only and no ASR; it reads the split and metadata CSVs
with pandas directly.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from vaani.eval import evaluation as E
from vaani.eval import fairness as F

MAIN_MODEL = F.MAIN_MODEL
CONDITION = "clean"
FORMAT = "vaani-content-invariance-v1"
CHANCE_UAR = 0.25
LR_C = 1.0  # fixed, not tuned
LR_MAX_ITER = 5000
CORPORA: tuple[str, ...] = ("crema_d", "ravdess")


class ContentError(E.EvalError):
    """Refused: missing inputs, or clips without a sentence id."""


# ============================================================================ inputs
def read_metadata(path: str | Path) -> "pd.DataFrame":
    """clip_id, dataset, sentence_id and state (empty = no trained state) from the labelled metadata."""
    import pandas as pd

    p = Path(path)
    if not p.is_file():
        raise ContentError(f"metadata not found: {p.name}")
    df = pd.read_csv(p, dtype=str, keep_default_na=False, usecols=["clip_id", "dataset", "sentence_id", "state"])
    if (df["sentence_id"] == "").any():
        raise ContentError("some clips have no sentence_id")
    return df


def train_rows(splits_dir: str | Path, metadata: "pd.DataFrame") -> "pd.DataFrame":
    """TRAIN clips (train_<corpus>.csv minus excluded.csv) with a trained-state label: sentence_id, state."""
    import pandas as pd

    d = Path(splits_dir)
    parts = []
    for corpus in CORPORA:
        p = d / f"train_{corpus}.csv"
        if not p.is_file():
            raise ContentError(f"split file not found: {p.name}")
        parts.append(pd.read_csv(p, dtype=str, keep_default_na=False))
    train = pd.concat(parts, ignore_index=True)
    ex = d / "excluded.csv"
    if ex.is_file():
        train = train[~train["clip_id"].isin(set(pd.read_csv(ex, dtype=str)["clip_id"]))]
    rows = train[["clip_id"]].merge(metadata, on="clip_id", how="left")
    if rows["sentence_id"].isna().any():
        raise ContentError("a TRAIN clip is missing from the metadata")
    return rows[rows["state"].isin(E.STATES4)].reset_index(drop=True)


# ============================================================================ (a) text-only baseline
def one_hot(sentences: Sequence[str], vocab: Sequence[str]) -> np.ndarray:
    """(n, len(vocab)) indicator matrix; a sentence not in ``vocab`` is an all-zero row."""
    pos = {s: i for i, s in enumerate(vocab)}
    x = np.zeros((len(sentences), len(vocab)))
    for r, s in enumerate(sentences):
        if s in pos:
            x[r, pos[s]] = 1.0
    return x


def fit_text_baseline(sentences: Sequence[str], states: Sequence[str]) -> tuple[Any, tuple[str, ...]]:
    """Multinomial logistic regression on the one-hot sentence id only (class_weight balanced, C fixed)."""
    from sklearn.linear_model import LogisticRegression

    vocab = tuple(sorted(set(map(str, sentences))))
    y = np.array([E.STATES4.index(s) for s in states])
    clf = LogisticRegression(C=LR_C, class_weight="balanced", max_iter=LR_MAX_ITER)
    clf.fit(one_hot(list(sentences), vocab), y)
    return clf, vocab


def predict_text(clf: Any, vocab: Sequence[str], sentences: Sequence[str]) -> np.ndarray:
    """Predicted trained-state index 0..3 per clip."""
    return clf.classes_[np.argmax(clf.predict_proba(one_hot(list(sentences), vocab)), axis=1)].astype(np.int64)


def uar_stat(true4: np.ndarray, pred4: np.ndarray) -> Any:
    def stat(idx: np.ndarray) -> dict[str, float]:
        return {"uar": E.uar(E.confusion(true4[idx], pred4[idx], 4, 5))}
    return stat


# ============================================================================ (b) per sentence, matched pairs
def per_sentence_uar(true4: np.ndarray, pred4: np.ndarray, sentences: np.ndarray, keep: Sequence[str]
                     ) -> dict[str, float]:
    """UAR of the clips of each sentence in ``keep`` (NaN when a class is missing)."""
    out = {}
    for s in keep:
        m = sentences == s
        out[s] = E.uar(E.confusion(true4[m], pred4[m], 4, 5)) if m.any() else math.nan
    return out


def matched_pairs(speakers: np.ndarray, sentences: np.ndarray, true4: np.ndarray, pred: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray, int]:
    """Pairs of clips with the same speaker and sentence and DIFFERENT true states.

    Returns (pair speaker, pair predictions differ, number of speaker-sentence groups used). ``pred``
    is any per-clip prediction label (compared for equality only)."""
    groups: dict[tuple[str, str], list[int]] = {}
    for i, key in enumerate(zip(map(str, speakers), map(str, sentences))):
        groups.setdefault(key, []).append(i)
    spk, diff, used = [], [], 0
    for (s, _), idx in sorted(groups.items()):
        if len({int(true4[i]) for i in idx}) < 2:
            continue
        used += 1
        for i, j in itertools.combinations(idx, 2):
            if true4[i] != true4[j]:
                spk.append(s)
                diff.append(bool(pred[i] != pred[j]))
    return np.array(spk, dtype=object), np.array(diff, dtype=bool), used


def fraction_stat(diff: np.ndarray) -> Any:
    def stat(idx: np.ndarray) -> dict[str, float]:
        return {"fraction": float(diff[idx].mean()) if len(idx) else math.nan}
    return stat


# ============================================================================ report
def interval(iv: E.Interval) -> dict[str, float | None]:
    return F.interval_dict(iv)


def content_report(cache: "pd.DataFrame", metadata: "pd.DataFrame", splits_dir: str | Path, *,
                   n_boot: int = E.N_BOOT, seed: int = E.BOOT_SEED) -> dict[str, Any]:
    """Both parts on the main model's CLEAN TEST clips with a trained-state label. No speaker or clip ids."""
    F.check_test_cache(cache)
    items, rows = E.items_from_cache(cache, model=MAIN_MODEL, condition=CONDITION, level="clip")
    sent_of = dict(zip(metadata["clip_id"], metadata["sentence_id"]))
    corpus_of = dict(zip(metadata["clip_id"], metadata["dataset"]))
    missing = [c for c in rows["clip_id"] if c not in sent_of]
    if missing:
        raise ContentError(f"{len(missing)} TEST clips are missing from the metadata")
    mask, true4, pred4 = E.state_targets(items)
    keep = np.flatnonzero(mask)
    spk = items.speaker[keep]
    clip_ids = rows["clip_id"].to_numpy()[keep]
    sents = np.array([sent_of[c] for c in clip_ids], dtype=object)
    corp = np.array([corpus_of[c] for c in clip_ids], dtype=object)
    t4, p4 = true4[keep], pred4[keep]

    # (a) text-only baseline, fitted on TRAIN labels only
    tr = train_rows(splits_dir, metadata)
    clf, vocab = fit_text_baseline(tr["sentence_id"].tolist(), tr["state"].tolist())
    text_pred = predict_text(clf, vocab, sents.tolist())
    text = E.speaker_bootstrap(uar_stat(t4, text_pred), spk, n_boot=n_boot, seed=seed)["uar"]
    main = E.speaker_bootstrap(uar_stat(t4, p4), spk, n_boot=n_boot, seed=seed)["uar"]
    counts = {s: {st: int(((sents == s) & (t4 == k)).sum()) for k, st in enumerate(E.STATES4)}
              for s in sorted(set(sents.tolist()))}

    # (b) per CREMA-D sentence, and matched pairs (main model; the text baseline for reference)
    crema = sorted({s for s, c in zip(sents, corp) if c == "crema_d"})
    per = per_sentence_uar(t4, p4, sents, crema)
    vals = np.array([v for v in per.values() if math.isfinite(v)])
    names7 = np.array(list(items.state_names), dtype=object)
    pred_names = names7[np.argmax(items.state_prob[keep], axis=1)]
    pspk, pdiff, n_groups = matched_pairs(spk, sents, t4, pred_names)
    _, tdiff, _ = matched_pairs(spk, sents, t4, text_pred)
    pairs: dict[str, Any] = {"speaker_sentence_groups": n_groups, "pairs": int(len(pdiff)),
                             "speakers": len(set(map(str, pspk)))}
    if len(pdiff):
        pairs["main_fraction_differ"] = interval(E.speaker_bootstrap(fraction_stat(pdiff), pspk, n_boot=n_boot,
                                                                      seed=seed)["fraction"])
        pairs["text_fraction_differ"] = float(tdiff.mean())
    return {
        "format": FORMAT, "model": MAIN_MODEL, "condition": CONDITION, "partition": "test", "n_boot": n_boot,
        "seed": seed, "clips": int(len(keep)), "speakers": len(set(map(str, spk))),
        "text_baseline": {"input": "one-hot sentence id only", "vocab_size": len(vocab), "train_clips": int(len(tr)),
                          "settings": {"C": LR_C, "class_weight": "balanced", "max_iter": LR_MAX_ITER},
                          "uar": interval(text)},
        "main_model_uar": interval(main), "chance_uar": CHANCE_UAR,
        "sentence_state_counts": counts,
        "per_sentence_uar_crema_d": {"values": {s: (v if math.isfinite(v) else None) for s, v in per.items()},
                                     "min": float(vals.min()) if vals.size else None,
                                     "max": float(vals.max()) if vals.size else None,
                                     "std_ddof0": float(vals.std()) if vals.size else None},
        "matched_pairs": pairs,
    }


def markdown_lines(r: Mapping[str, Any], source: str) -> list[str]:
    f = F.fmt_interval
    L = [f"PROVISIONAL: acted speech, few speakers, clip level. Source: `{source}` (TEST predictions cached by "
         "scripts/evaluate.py, run once) and the TRAIN split labels; no audio, no model, no embedding probe. "
         f"Clips: the main model's {r['condition']} TEST clips with a trained-state label ({r['clips']} clips, "
         f"{r['speakers']} speakers). 95% speaker-bootstrap CIs ({r['n_boot']} resamples, seed {r['seed']}).",
         "",
         "(a) Text-only baseline: the sentence id is the only input (one-hot, "
         f"{r['text_baseline']['vocab_size']} values; CREMA-D and RAVDESS kept separate); logistic regression, "
         f"C {r['text_baseline']['settings']['C']:g} fixed, class_weight balanced; fitted on "
         f"{r['text_baseline']['train_clips']} TRAIN clips.",
         "",
         "| Model (same TEST clips) | UAR (4 trained states) [95% CI] |",
         "|---|---|",
         f"| text-only baseline (sentence id) | {f(r['text_baseline']['uar'])} |",
         f"| main model (run1b, voice) | {f(r['main_model_uar'])} |",
         f"| chance | {r['chance_uar']:.3f} |",
         "",
         "TEST clips by sentence and true state:",
         "",
         "| Sentence | " + " | ".join(E.STATES4) + " | total |",
         "|---|" + "---|" * (len(E.STATES4) + 1)]
    for s, c in r["sentence_state_counts"].items():
        L.append(f"| {s} | " + " | ".join(str(c[k]) for k in E.STATES4) + f" | {sum(c.values())} |")
    ps = r["per_sentence_uar_crema_d"]
    fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    L += ["",
          "(b) Main model UAR per CREMA-D sentence (TEST, clean):",
          "",
          "| Sentence | UAR |",
          "|---|---|"]
    L += [f"| {s} | {fmt(v)} |" for s, v in ps["values"].items()]
    L += ["",
          f"Across CREMA-D sentences: min {fmt(ps['min'])}, max {fmt(ps['max'])}, standard deviation "
          f"{fmt(ps['std_ddof0'])} (population, ddof 0).",
          ""]
    mp = r["matched_pairs"]
    L += ["Matched pairs: same speaker, same sentence, different true states.",
          "",
          "| Groups (speaker x sentence) | Pairs | Speakers | Main model: fraction of pairs with different predicted "
          "states [95% CI] | Text-only baseline: same fraction |",
          "|---|---|---|---|---|",
          f"| {mp['speaker_sentence_groups']} | {mp['pairs']} | {mp['speakers']} | "
          f"{f(mp.get('main_fraction_differ'))} | "
          f"{'n/a' if mp.get('text_fraction_differ') is None else format(mp['text_fraction_differ'], '.3f')} |"]
    return L


__all__: list[str] = [
    "ContentError", "content_report", "fit_text_baseline", "markdown_lines", "matched_pairs", "one_hot",
    "per_sentence_uar", "predict_text", "read_metadata", "train_rows",
]
