"""Held-out evaluation at CLIP level (P8.1, tasks A2/A2b): main model, ablations, baselines B0, B1, B1b.

Phase 1 (VALIDATION only; the test split files are never opened):
    .venv\\Scripts\\python scripts\\evaluate.py
Phase 2 (TEST, once; refused without --final, recorded in outputs/test_used.json, a repeat is
refused unless --allow-repeat):
    .venv\\Scripts\\python scripts\\evaluate.py --partition test --final

What it does
- Windows come from the TRAINING pipeline's own batch loader (TrainingPipeline.load): isolated
  clips, zero-padded tail window, Branch B from a fresh baseline per window (population input).
  Telephony is the training chain (configs/telephony.yaml, TelephonySimulator) applied in memory
  to the whole clip through the pipeline's waveform hook, seeded by clip id, as in training.
- Models: checkpoints trained with both branches are loaded with the shared inference loader
  (vaani.streaming.checkpoint.load_checkpoint). That loader refuses branch-only checkpoints, so
  those are loaded HERE with the same format checks, exactly as training ran them
  (train.TrainModel): Branch B only = zero Branch A embedding; Branch A only = zero Branch B
  input with every feature flagged missing. A listed run without a checkpoint is a "pending" row.
- Parity: each model's clean VALIDATION window outputs are compared with that training run's
  predictions_val.csv (written by training for the same best checkpoint).
- Baselines: B0 majority TRAIN class. B1: eGeMAPS deviations (population = TRAIN statistics, the
  fresh-baseline z the model sees) + logistic regression on clean TRAIN windows. B1b: the same on
  TRAIN windows with the training telephony augmentation (the pipeline's own per-clip draw,
  probability apply.train_augmentation_prob, run seed, epoch 0). C for each chosen ONCE on clean
  VALIDATION clip UAR from a fixed grid.
- Distress: ONE threshold per model from CLEAN validation, applied to both conditions; a
  telephony-validation threshold is shown only as a secondary "not deployable" row.
- Telephony coverage: each condition on its own usable clips, plus a paired comparison on the
  clips usable in both.
- Metrics, definitions and the report: src/vaani/eval/evaluation.py.

Writes only inside outputs/ (git-ignored): the report; outputs/a2/predictions_<partition>.csv.gz
(per-clip and per-window predictions with labels, speaker, corpus, gender, age band and
condition, for the fairness breakdown and later analyses: a --final run writes the TEST file so
nothing has to score TEST again); outputs/a2/cache/ (validation window predictions and baseline
training features, reused only with --reuse); outputs/test_used.json for a test run.
Never writes configs/, docs/ or src/vaani/safety/. The printed report holds no speaker or clip ids.
Evaluation script: it may use training-side helpers (pipeline, feature provider); no inference
module imports this file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from vaani.eval import evaluation as E  # noqa: E402

PARTITIONS = ("val", "test")
CONDITIONS = ("clean", "telephony")
CORPORA = (("pooled", None), ("CREMA-D", "crema_d"), ("RAVDESS", "ravdess"))
MODELS: tuple[tuple[str, str], ...] = (("main (run1b)", "run1b"), ("ablation: no adversaries", "abl_no_adv"),
                                       ("ablation: Branch B only", "abl_b_only"),
                                       ("ablation: no contrastive loss", "abl_no_contrastive"),
                                       ("ablation: Branch A (WavLM) only", "abl_a_only"))
B0_NAME = "B0 majority class"
B1_NAME = "B1 eGeMAPS + LR (clean training)"
B1B_NAME = "B1b eGeMAPS + LR (telephony-augmented training)"
SEED_FOLDER = "seed_42"
PIPELINE_SEED = 42
AUG_EPOCH = 0
EMA_ALPHA = 0.3
B1_C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
B1_MAX_ITER = 5000
DEFAULT_CACHE = Path("outputs/a2/cache")
PRED_DIR = Path("outputs/a2")
PHASE2_COMMAND = r".venv\Scripts\python scripts\evaluate.py --partition test --final"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--partition", choices=PARTITIONS, default="val")
    ap.add_argument("--final", action="store_true", help="required to score the TEST split (phase 2, once)")
    ap.add_argument("--allow-repeat", action="store_true", help="allow a second TEST run (prints a warning)")
    ap.add_argument("--out", type=Path, default=None, help="report file inside outputs/ (default outputs/a2/eval_<partition>.txt)")
    ap.add_argument("--checkpoints", type=Path, default=Path("models/checkpoints"))
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--reuse", action="store_true",
                    help="reuse cached VALIDATION window predictions / baseline features when their keys match")
    ap.add_argument("--n-boot", type=int, default=E.N_BOOT)
    ap.add_argument("--seed", type=int, default=E.BOOT_SEED, help="bootstrap seed")
    return ap.parse_args(argv)


# ============================================================================ configs
def read_all_configs(root: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for name in ("data", "model", "train", "states_mapping", "telephony", "streaming", "safety"):
        out[name] = yaml.safe_load((root / "configs" / f"{name}.yaml").read_text(encoding="utf-8")) or {}
    return out


# ============================================================================ models
@dataclass
class Scorer:
    label: str
    run: str
    branches: str  # both | b_only | a_only
    wavlm: Any  # None for Branch B only
    fusion: Any
    ident: str

    def score(self, wav: Any, mask: Any, z: Any, missing: Any, voiced: Any) -> dict[str, np.ndarray]:
        """As training ran the model (train.TrainModel.embed / branch_b), in float32 on CPU."""
        import torch

        with torch.inference_mode():
            if self.branches == "b_only":
                emb = torch.zeros(wav.shape[0], self.fusion.config.input_dim_a)
            else:
                emb = self.wavlm(wav, mask).float()
            z, missing = z.float(), missing.bool()
            if self.branches == "a_only":
                z, missing = torch.zeros_like(z), torch.ones_like(missing)
            out = self.fusion(emb, z, missing, voiced.bool())
        return {"logits": out.state_logits.float().numpy().astype(np.float64),
                "arousal": out.arousal.float().numpy().astype(np.float64),
                "valence": out.valence.float().numpy().astype(np.float64),
                "distress_logit": out.distress_logit.float().numpy().astype(np.float64)}


def checkpoint_present(ckpt_root: Path, run: str) -> bool:
    return (ckpt_root / run / SEED_FOLDER / "best.pt").is_file()


def load_scorer(ckpt_root: Path, label: str, run: str, model_cfg: Mapping[str, Any], states: Sequence[str]) -> Scorer:
    import torch

    from vaani.models.fusion import FusionConfig, FusionModel
    from vaani.streaming.checkpoint import BEST_FILE, CHECKPOINT_FORMAT, CheckpointError, load_checkpoint, sha256_12

    d = ckpt_root / run / SEED_FOLDER
    best = d / BEST_FILE
    if not best.is_file():
        raise E.EvalError(f"{run}/{SEED_FOLDER} has no {BEST_FILE}")
    blob = torch.load(best, map_location="cpu", weights_only=True)
    if not isinstance(blob, dict) or blob.get("format") != CHECKPOINT_FORMAT or blob.get("finished") is not True:
        raise E.EvalError(f"{run}: not a finished {CHECKPOINT_FORMAT} checkpoint")
    branches = (blob.get("ablation") or {}).get("branches")
    if branches == "both":
        try:
            lc = load_checkpoint(d, model_cfg, states)  # the shared inference loader
        except CheckpointError as exc:
            raise E.EvalError(f"{run}: {exc}") from exc
        return Scorer(label, run, branches, lc.model.wavlm, lc.model.fusion, lc.checkpoint_id)
    if branches not in ("b_only", "a_only"):
        raise E.EvalError(f"{run}: ablation branches {branches!r} is not supported here")
    weights = blob.get("model") or {}
    fusion = FusionModel(FusionConfig.from_model_yaml(model_cfg))
    fusion.load_state_dict(weights["fusion"], strict=True)
    if fusion.config.num_states != len(states):
        raise E.EvalError(f"{run}: state heads do not match states_mapping.yaml")
    wavlm = None
    if branches == "a_only":
        wavlm = load_wavlm_branch(weights, model_cfg, run)
    ident = f"{run}/{SEED_FOLDER} best epoch {blob.get('best_epoch')} sha256:{sha256_12(best)}"
    return Scorer(label, run, branches, wavlm, fusion.eval(), ident)


def load_wavlm_branch(weights: Mapping[str, Any], model_cfg: Mapping[str, Any], run: str) -> Any:
    """WavLM branch with the checks of vaani.streaming.checkpoint (offline, local cache only)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from vaani.models.wavlm_branch import WavLMBranch, WavLMBranchConfig

    wcfg = WavLMBranchConfig.from_model_yaml(model_cfg)
    try:
        branch = WavLMBranch.from_pretrained(wcfg, local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        raise E.EvalError(f"{run}: WavLM weights are not in the local cache ({type(exc).__name__})") from exc
    missing, unexpected = branch.load_state_dict(weights.get("wavlm") or {}, strict=False)
    if unexpected or "layer_logits" in missing or (not wcfg.freeze_encoder and missing):
        raise E.EvalError(f"{run}: the checkpoint's WavLM weights do not match configs/model.yaml wavlm.*")
    return branch.eval()


# ============================================================================ windows
class TelephonyWaveforms:
    """Pipeline waveform hook: raw clip -> the training telephony chain (seeded by clip id)."""

    def __init__(self, raw: Any, augmenter: Any, sample_rate: int) -> None:
        self.raw, self.augmenter, self.sr = raw, augmenter, sample_rate
        self.codecs: dict[str, str] = {}

    def __call__(self, row: Mapping[str, Any]) -> np.ndarray:
        audio = np.asarray(self.raw(row), dtype=np.float32)
        out, codec = self.augmenter(audio, self.sr, row["clip_id"])
        self.codecs[str(row["clip_id"])] = codec
        return np.asarray(out, dtype=np.float32)


def window_index(owner: Sequence[int]) -> list[int]:
    """Index of each window within its clip (a clip's windows are contiguous and in order)."""
    seen: dict[int, int] = {}
    out = []
    for c in owner:
        out.append(seen.get(c, 0))
        seen[c] = seen.get(c, 0) + 1
    return out


@dataclass
class Scored:
    """Window table of one partition and condition: labels, B1 features and every model's outputs."""

    table: pd.DataFrame  # clip_id, window, speaker, corpus, true_state, true_arousal, true_valence, true_distress
    feats: np.ndarray  # (n, F) z with missing values set to 0 (B1 input)
    outputs: dict[str, dict[str, np.ndarray]]  # run -> logits / arousal / valence / distress_logit
    windows_total: int = 0
    unvoiced: int = 0
    short: int = 0
    clips_total: int = 0
    codecs: dict[str, int] = field(default_factory=dict)


def score_partition(pipe: Any, partition: str, scorers: Sequence[Scorer], min_samples: int,
                    log: Any, codec_source: TelephonyWaveforms | None = None) -> Scored:
    """Run every model on the usable windows of ``partition`` (TrainingPipeline.load batches)."""
    import torch

    rows: list[dict[str, Any]] = []
    feats: list[np.ndarray] = []
    outs: dict[str, dict[str, list[np.ndarray]]] = {s.run: {} for s in scorers}
    total = unvoiced = short = 0
    plans = pipe.plans(partition)
    t0 = time.time()
    for k, plan in enumerate(plans):
        b = pipe.load(plan)
        inp = b.inputs
        voiced = inp["voiced"].bool()
        real = inp["waveform_mask"].sum(dim=1)
        sh = voiced & (real < min_samples)
        keep = (voiced & ~sh).numpy()
        total += len(keep)
        unvoiced += int((~voiced).sum())
        short += int(sh.sum())
        widx = window_index(b.window_clip.tolist())
        idx = np.flatnonzero(keep)
        if len(idx) == 0:
            continue
        lab = b.labels
        for i in idx:
            cid = b.clip_ids[i]
            av = {t: bool(lab.available[t][i]) for t in ("state", "arousal", "valence", "distress")}
            rows.append({"clip_id": cid, "window": widx[i], "speaker": pipe.speaker_of[cid], "corpus": pipe.corpus_of[cid],
                         "true_state": int(lab.state[i]) if av["state"] else -1,
                         "true_arousal": float(lab.arousal[i]) if av["arousal"] else math.nan,
                         "true_valence": float(lab.valence[i]) if av["valence"] else math.nan,
                         "true_distress": float(lab.distress[i]) if av["distress"] else math.nan})
        tidx = torch.from_numpy(idx)
        z = inp["z"][tidx]
        miss = inp["missing"][tidx]
        feats.append(np.where(miss.numpy(), 0.0, z.numpy().astype(np.float64)))
        sel = [inp[n][tidx] for n in ("waveform", "waveform_mask", "z", "missing", "voiced")]
        for s in scorers:
            for key, v in s.score(*sel).items():
                outs[s.run].setdefault(key, []).append(v)
        if (k + 1) % 10 == 0 or k + 1 == len(plans):
            log(f"  {partition}: batch {k + 1}/{len(plans)} ({time.time() - t0:.0f} s)")
    table = pd.DataFrame(rows)
    codecs: dict[str, int] = {}
    if codec_source is not None:
        for c in codec_source.codecs.values():
            codecs[c] = codecs.get(c, 0) + 1
    return Scored(table, np.concatenate(feats) if feats else np.zeros((0, 0)),
                  {r: {k: np.concatenate(v) for k, v in d.items()} for r, d in outs.items()},
                  total, unvoiced, short, len(pipe.positions(partition)), codecs)


# ============================================================================ cache (validation only)
def cache_key(parts: Sequence[str]) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def save_scored(path: Path, sc: Scored, key: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"feats": sc.feats}
    for run, d in sc.outputs.items():
        arrays.update({f"{run}__{k}": v for k, v in d.items()})
    meta = {"key": key, "windows_total": sc.windows_total, "unvoiced": sc.unvoiced, "short": sc.short,
            "clips_total": sc.clips_total, "codecs": sc.codecs, "table": sc.table.to_dict(orient="list")}
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)


def load_scored(path: Path, key: str, runs: Sequence[str]) -> Scored | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("key") != key:
            return None
        outs = {r: {k.split("__", 1)[1]: z[k] for k in z.files if k.startswith(f"{r}__")} for r in runs}
        feats = z["feats"]
    return Scored(pd.DataFrame(meta["table"]), feats, outs, meta["windows_total"], meta["unvoiced"], meta["short"],
                  meta["clips_total"], meta["codecs"])


# ============================================================================ B0 / B1 / B1b
STATE_COLS = E.STATES4


def b1_train_features(pipe: Any, min_samples: int, log: Any, *, augment: bool) -> tuple[np.ndarray, np.ndarray, int, int]:
    """TRAIN windows of clips with one of the four trained states -> (X, y index 0..3, clips, augmented clips).

    ``augment``: apply the training telephony augmentation with the pipeline's OWN per-clip draw
    (TrainingPipeline._augment: probability apply.train_augmentation_prob, run seed, epoch 0) and
    its augmenter (the same chain), exactly as training's batch loader does for a TRAIN clip.
    """
    from vaani.training.pipeline import frame, window_specs

    s = pipe.settings
    win, hop = s.window_samples, s.hop_samples
    pos = [p for p in pipe.positions("train") if pipe.clips.at[p, "state"] in STATE_COLS]
    xs, ys = [], []
    n_aug = 0
    t0 = time.time()
    for k, p in enumerate(pos):
        row = pipe.clips.iloc[p].to_dict()
        audio = np.asarray(pipe.waveforms(row), dtype=np.float32)
        if augment and pipe._augment(row["clip_id"], AUG_EPOCH):
            audio = np.asarray(pipe.augmenter(audio, s.sample_rate_hz, row["clip_id"])[0], dtype=np.float32)
            n_aug += 1
        specs = window_specs(audio.shape[0], win, hop, s.sample_rate_hz)
        w, m = frame(audio, specs, win)
        f = pipe.features(row, specs, audio=w, mask=m)
        keep = np.asarray(f.voiced, dtype=bool) & (m.sum(axis=1) >= min_samples)
        if keep.any():
            xs.append(np.where(f.missing[keep], 0.0, f.z[keep]))
            ys += [STATE_COLS.index(row["state"])] * int(keep.sum())
        if (k + 1) % 500 == 0 or k + 1 == len(pos):
            log(f"  {'B1b' if augment else 'B1'} train features: {k + 1}/{len(pos)} clips ({time.time() - t0:.0f} s)")
    return np.concatenate(xs), np.asarray(ys, dtype=np.int64), len(pos), n_aug


def padded_probs(p4: np.ndarray, state_names: Sequence[str]) -> np.ndarray:
    """Probabilities over the four trained states placed in the model's state-head columns."""
    out = np.zeros((p4.shape[0], len(state_names)))
    for k, s in enumerate(STATE_COLS):
        out[:, list(state_names).index(s)] = p4[:, k]
    return out


def majority_class(pipe: Any) -> tuple[str, dict[str, int]]:
    """Most frequent trained state among TRAIN clips (a tie goes to the earlier state in STATES4)."""
    states = pipe.clips.loc[pipe.clips["split"] == "train", "state"]
    counts = {s: int((states == s).sum()) for s in STATE_COLS}
    best = max(STATE_COLS, key=lambda s: (counts[s], -STATE_COLS.index(s)))
    return best, counts


@dataclass
class LinearBaseline:
    name: str
    clf: Any
    c: float
    grid: list[tuple[float, float]]
    n_windows: int
    n_clips: int
    n_aug: int


def train_features(root: Path, args: argparse.Namespace, pipe: Any, key: str, name: str, min_samples: int,
                   augment: bool) -> tuple[np.ndarray, np.ndarray, int, int]:
    path = root / args.cache_dir / f"{name}_train_features.npz"
    if args.reuse and path.is_file():
        with np.load(path, allow_pickle=False) as z:
            if str(z["key"]) == key:
                log(f"reused cached {name} training features")
                return z["X"], z["y"], int(z["n_clips"]), int(z["n_aug"])
    log(f"computing {name} training features ({'telephony-augmented' if augment else 'clean'} TRAIN windows) ...")
    X, y, n, n_aug = b1_train_features(pipe, min_samples, log, augment=augment)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X, y=y, n_clips=np.array(n), n_aug=np.array(n_aug), key=np.array(key))
    return X, y, n, n_aug


def fit_baseline(name: str, X: np.ndarray, y: np.ndarray, n_clips: int, n_aug: int, val_clean: Scored,
                 states: Sequence[str]) -> LinearBaseline:
    """Logistic regression; C chosen ONCE on clean VALIDATION clip UAR (a tie goes to the smaller C)."""
    from sklearn.linear_model import LogisticRegression

    grid, fitted = [], {}
    for c in B1_C_GRID:
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=B1_MAX_ITER).fit(X, y)
        fitted[c] = clf
        w = window_items(val_clean, padded_probs(clf.predict_proba(val_clean.feats), states), states, None)
        grid.append((c, E.uar(E.state_confusion(clip_items(val_clean, w, None)[0]))))
    best = max(grid, key=lambda t: (t[1], -t[0]))[0]
    return LinearBaseline(name, fitted[best], best, grid, len(y), n_clips, n_aug)


# ============================================================================ items
def softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def ema_smoother(hop_s: float) -> Any:
    from vaani.eval.calibration import smooth_clip
    from vaani.streaming.aggregation import SmoothingConfig

    cfg = SmoothingConfig("ema", ema_alpha=EMA_ALPHA)
    return lambda d: smooth_clip([i * hop_s for i in range(len(d))], d, cfg)


def window_items(sc: Scored, probs: np.ndarray, state_names: Sequence[str], out: Mapping[str, np.ndarray] | None) -> E.Items:
    t = sc.table
    n = len(t)
    nan = np.full(n, np.nan)
    d = sigmoid(out["distress_logit"]) if out is not None else nan
    return E.Items(t["speaker"].to_numpy(dtype=object), t["corpus"].to_numpy(dtype=object), probs, tuple(state_names),
                   t["true_state"].to_numpy(dtype=np.int64),
                   out["arousal"] if out is not None else nan, out["valence"] if out is not None else nan,
                   t["true_arousal"].to_numpy(dtype=np.float64), t["true_valence"].to_numpy(dtype=np.float64),
                   d, d, t["true_distress"].to_numpy(dtype=np.float64))


def clip_items(sc: Scored, w: E.Items, smooth: Any) -> tuple[E.Items, np.ndarray]:
    t = sc.table
    return E.aggregate_clips(t["clip_id"].to_numpy(dtype=object), t["window"].to_numpy(), w.speaker, w.corpus,
                             w.state_prob, w.state_names, w.true_state, w.arousal, w.valence, w.true_arousal,
                             w.true_valence, w.distress, w.true_distress, smooth=smooth)


def by_corpus(items: E.Items, code: str | None) -> E.Items:
    return items if code is None else items.subset(np.flatnonzero(items.corpus == code))


@dataclass
class ModelItems:
    windows: E.Items
    clips: E.Items
    clip_ids: np.ndarray


# ============================================================================ parity with training
def parity_lines(sc: Scored, run: str, csv: Path, states: Sequence[str]) -> list[str]:
    if not csv.is_file():
        return [f"parity {run}: no predictions_val.csv next to the checkpoint (not checked)"]
    ref = pd.read_csv(csv)
    o = sc.outputs[run]
    ours = sc.table[["clip_id", "window"]].copy()
    for j, s in enumerate(states):
        ours[f"logit_{s}"] = o["logits"][:, j]
    ours["arousal"], ours["valence"], ours["distress_logit"] = o["arousal"], o["valence"], o["distress_logit"]
    m = ref.merge(ours, on=["clip_id", "window"], suffixes=("_train", "_eval"))
    cols = [f"logit_{s}" for s in states] + ["arousal", "valence", "distress_logit"]
    diff = max(float(np.max(np.abs(m[f"{c}_train"] - m[f"{c}_eval"]))) for c in cols) if len(m) else math.nan
    lt = m[[f"logit_{s}_train" for s in states]].to_numpy()
    le = m[[f"logit_{s}_eval" for s in states]].to_numpy()
    agree = float(np.mean(lt.argmax(1) == le.argmax(1))) if len(m) else math.nan
    dp = float(np.max(np.abs(sigmoid(m["distress_logit_train"].to_numpy()) - sigmoid(m["distress_logit_eval"].to_numpy())))) if len(m) else math.nan
    return [f"parity {run} (clean VALIDATION windows vs training predictions_val.csv): training rows {len(ref)},"
            f" evaluated rows {len(ours)}, matched {len(m)}; max |difference| over state logits, arousal, valence,"
            f" distress logit {diff:.2e}; max |distress probability difference| {dp:.2e}; state argmax agreement"
            f" {agree:.4f} (training ran WavLM in fp16 autocast on GPU; this runs float32 on CPU)"]


# ============================================================================ prediction files
def prediction_frames(part: str, items: Mapping[str, Mapping[str, ModelItems]], scored: Mapping[str, Scored],
                      gender_of: Mapping[str, str], age_of: Mapping[str, str]) -> pd.DataFrame:
    """Per-window and per-clip rows of every model and condition of one partition."""
    frames = []
    for cond, per_model in items.items():
        t = scored[cond].table
        for model, mi in per_model.items():
            wid = t["clip_id"].to_numpy(dtype=object)
            frames.append(E.prediction_frame(mi.windows, partition=part, condition=cond, level="window", model=model,
                                             clip_id=wid, window=t["window"].to_numpy(),
                                             gender=np.array([gender_of[c] for c in wid], dtype=object),
                                             age_band=np.array([age_of[c] for c in wid], dtype=object)))
            frames.append(E.prediction_frame(mi.clips, partition=part, condition=cond, level="clip", model=model,
                                             clip_id=mi.clip_ids, window=None,
                                             gender=np.array([gender_of[c] for c in mi.clip_ids], dtype=object),
                                             age_band=np.array([age_of[c] for c in mi.clip_ids], dtype=object)))
    return pd.concat(frames, ignore_index=True)


# ============================================================================ main
def main(argv: Sequence[str] | None = None, *, root: Path = ROOT) -> int:
    args = parse_args(argv)
    root = Path(root)
    final_run = args.partition == "test"
    try:
        out_path = E.check_output_path(args.out or Path(f"outputs/a2/eval_{args.partition}.txt"), root)
        E.check_output_path(args.cache_dir / "x", root)
        E.check_output_path(PRED_DIR / "x", root)
        warning = E.check_test_lock(root, partition=args.partition, final=args.final, allow_repeat=args.allow_repeat)
        if final_run and args.reuse:
            raise E.EvalError("--reuse is for validation only; a TEST run always computes fresh predictions")
    except E.EvalError as exc:
        print(f"evaluate: {exc}", file=sys.stderr)
        return 2
    if final_run:
        E.record_test_use(root, {"partition": "test", "models": [r for _, r in MODELS], "allow_repeat": args.allow_repeat})
    try:
        report = run(args, root, warning)
    except E.EvalError as exc:
        print(f"evaluate: {exc}", file=sys.stderr)
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"written: {out_path.relative_to(root.resolve()).as_posix() if out_path.is_relative_to(root.resolve()) else out_path.name}")
    return 0


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def run(args: argparse.Namespace, root: Path, warning: str | None) -> str:
    from vaani.training.feature_provider import BranchBProvider
    from vaani.training.pipeline import RawAudioProvider, TrainingPipeline, telephony_augmenter

    cfgs = read_all_configs(root)
    states = tuple(cfgs["states_mapping"]["target_states"])
    hop_s = float(cfgs["model"]["window"]["hop_s"])
    sr = int(cfgs["data"]["audio"]["sample_rate_hz"])
    parts = ("train", "val") if args.partition == "val" else ("train", "val", "test")
    provider = BranchBProvider.from_configs(model=cfgs["model"], data=cfgs["data"], streaming=cfgs["streaming"], root=root)
    raw = RawAudioProvider(cfgs["data"], sr)
    augmenter, _codecs = telephony_augmenter(cfgs["telephony"], sr)
    pipes = {}
    tel_sources = {}
    for cond in CONDITIONS:
        wf: Any = raw
        if cond == "telephony":
            wf = TelephonyWaveforms(raw, augmenter, sr)
            tel_sources[cond] = wf
        p = TrainingPipeline.from_root(root, PIPELINE_SEED, features=provider, waveforms=wf, augmenter=augmenter,
                                       partitions=parts)
        p.speaker_of = dict(zip(p.clips["clip_id"], p.clips["speaker_id"]))  # type: ignore[attr-defined]
        p.corpus_of = dict(zip(p.clips["clip_id"], p.clips["dataset"]))  # type: ignore[attr-defined]
        pipes[cond] = p
    clean_pipe = pipes["clean"]
    if args.partition == "val" and len(clean_pipe.positions("test")) != 0:
        raise E.EvalError("internal: test clips were loaded in phase 1")
    gender_of = {c: ("" if g is None else str(g)) for c, g in zip(clean_pipe.clips["clip_id"], clean_pipe.clips["gender"])}
    age_of = dict(zip(clean_pipe.clips["clip_id"], clean_pipe.clips["age_band"].astype(str)))

    ckpt = root / args.checkpoints
    pending = [(label, r) for label, r in MODELS if not checkpoint_present(ckpt, r)]
    scorers = [load_scorer(ckpt, label, r, cfgs["model"], states) for label, r in MODELS if checkpoint_present(ckpt, r)]
    min_samples = max(int(s.wavlm.min_samples()) for s in scorers if s.wavlm is not None)
    runs = [s.run for s in scorers]
    pop_sha = hashlib.sha256((root / cfgs["model"]["baselining"]["population_stats_path"]).read_bytes()).hexdigest()[:16]
    cfg_text = "".join((root / "configs" / f"{n}.yaml").read_text(encoding="utf-8")
                       for n in ("data", "model", "streaming", "telephony", "states_mapping"))
    base_key = [s.ident for s in scorers] + [pop_sha, hashlib.sha256(cfg_text.encode()).hexdigest()[:16], str(min_samples)]

    # ---- window predictions: validation always (thresholds, baseline C), test only in phase 2
    scored: dict[tuple[str, str], Scored] = {}
    for part in (("val",) if args.partition == "val" else ("val", "test")):
        for cond in CONDITIONS:
            key = cache_key(base_key + [part, cond])
            path = root / args.cache_dir / f"windows_{part}_{cond}.npz"
            sc = load_scored(path, key, runs) if (args.reuse and part == "val") else None
            if sc is None:
                log(f"scoring {part} / {cond} ...")
                src = tel_sources.get(cond)
                if src is not None:
                    src.codecs.clear()
                sc = score_partition(pipes[cond], part, scorers, min_samples, log, src)
                if part == "val":
                    save_scored(path, sc, key)
            else:
                log(f"reused cached {part} / {cond} predictions")
            scored[(part, cond)] = sc

    # ---- baselines (TRAIN only; C chosen on clean VALIDATION)
    majority, train_counts = majority_class(clean_pipe)
    n_train = str(len(clean_pipe.positions("train")))
    val_clean = scored[("val", "clean")]
    linear = []
    for name, nick, aug in ((B1_NAME, "b1", False), (B1B_NAME, "b1b", True)):
        key = cache_key(base_key + [f"{nick}-train", n_train, json.dumps(cfgs["telephony"], sort_keys=True)])
        X, y, n_clips, n_aug = train_features(root, args, clean_pipe, key, nick, min_samples, aug)
        linear.append(fit_baseline(name, X, y, n_clips, n_aug, val_clean, states))
    n_features = int(val_clean.feats.shape[1])

    smooth = ema_smoother(hop_s)

    def all_items(sc: Scored) -> dict[str, ModelItems]:
        res = {}
        for s in scorers:
            o = sc.outputs[s.run]
            w = window_items(sc, softmax(o["logits"]), states, o)
            res[s.label] = ModelItems(w, *clip_items(sc, w, smooth))
        w0 = window_items(sc, padded_probs(np.tile(np.eye(4)[STATE_COLS.index(majority)], (len(sc.table), 1)), states),
                          states, None)
        res[B0_NAME] = ModelItems(w0, *clip_items(sc, w0, None))
        for lb in linear:
            w1 = window_items(sc, padded_probs(lb.clf.predict_proba(sc.feats), states), states, None)
            res[lb.name] = ModelItems(w1, *clip_items(sc, w1, None))
        return res

    names = [B0_NAME] + [lb.name for lb in linear] + [s.label for s in scorers][::-1]  # main model last
    neural = {s.label for s in scorers}
    val_items = {cond: all_items(scored[("val", cond)]) for cond in CONDITIONS}
    ev_items = val_items if args.partition == "val" else {cond: all_items(scored[("test", cond)]) for cond in CONDITIONS}

    # ---- distress thresholds: ONE per model from CLEAN validation (deployable); telephony-validation secondary
    thresholds: dict[str, dict[str, float | None]] = {}
    recal: dict[str, float | None] = {}
    for name in neural:
        vc = val_items["clean"][name].clips
        thresholds[name] = {"raw": E.distress_threshold(vc.distress, vc.true_distress),
                            "ema0.3": E.distress_threshold(vc.distress_smoothed, vc.true_distress)}
        vt = val_items["telephony"][name].clips
        recal[name] = E.distress_threshold(vt.distress, vt.true_distress)

    # ---- blocks per condition on its own usable clips
    clip_blocks: dict[tuple[str, str, str], E.Block] = {}
    win_blocks: dict[tuple[str, str], E.Block] = {}
    recal_blocks: dict[str, dict[str, E.Interval]] = {}
    for cond in CONDITIONS:
        for name in names:
            mi = ev_items[cond][name]
            is_nn = name in neural
            for cname, code in CORPORA:
                sub = by_corpus(mi.clips, code)
                if len(sub.speaker) == 0:
                    continue
                clip_blocks[(name, cond, cname)] = E.evaluate_block(
                    sub, thresholds.get(name, {}), has_av=is_nn, has_distress=is_nn, n_boot=args.n_boot, seed=args.seed)
            win_blocks[(name, cond)] = E.evaluate_block(mi.windows, {"raw": None} if is_nn else {}, has_av=is_nn,
                                                        has_distress=is_nn, n_boot=args.n_boot, seed=args.seed)
            if is_nn and cond == "telephony":
                c = mi.clips
                recal_blocks[name] = E.speaker_bootstrap(E.distress_stat(c.distress, c.true_distress, recal[name]),
                                                         c.speaker, n_boot=args.n_boot, seed=args.seed)
        log(f"metrics done: {cond}")

    # ---- paired: clips usable in BOTH conditions
    paired: dict[str, dict[str, E.Interval]] = {}
    paired_n: tuple[int, int] = (0, 0)
    for name in names:
        c_mi, t_mi = ev_items["clean"][name], ev_items["telephony"][name]
        ci, ti = E.pair_indices(c_mi.clip_ids, t_mi.clip_ids)
        pc, pt = c_mi.clips.subset(ci), t_mi.clips.subset(ti)
        is_nn = name in neural
        stat = E.paired_stat(pc, pt, thresholds.get(name, {}).get("raw"), has_av=is_nn, has_distress=is_nn)
        paired[name] = E.speaker_bootstrap(stat, pc.speaker, n_boot=args.n_boot, seed=args.seed)
        paired_n = (len(ci), len(set(map(str, pc.speaker))))
    log("paired comparison done")

    # ---- prediction files (fairness breakdown and later analyses reuse them)
    pred_parts = ("val",) if args.partition == "val" else ("val", "test")
    pred_files = []
    for part in pred_parts:
        its = val_items if part == "val" else ev_items
        df = prediction_frames(part, its, {c: scored[(part, c)] for c in CONDITIONS}, gender_of, age_of)
        p = E.check_output_path(PRED_DIR / f"predictions_{part}.csv.gz", root)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)
        pred_files.append(p.relative_to(root.resolve()).as_posix() if p.is_relative_to(root.resolve()) else p.name)

    return build_report(args, cfgs, hop_s, warning, scorers, pending, linear, majority, train_counts, n_features,
                        scored, names, neural, ev_items, thresholds, recal, clip_blocks, win_blocks, recal_blocks,
                        paired, paired_n, pred_files, root)


# ============================================================================ report
def build_report(args, cfgs, hop_s, warning, scorers, pending, linear, majority, train_counts, n_features, scored,
                 names, neural, ev_items, thresholds, recal, clip_blocks, win_blocks, recal_blocks, paired, paired_n,
                 pred_files, root) -> str:  # noqa: ANN001 - report assembly only
    part = args.partition
    L: list[str] = [E.HEADER]
    if part == "test":
        L.append(E.TEST_HEADER + " (distress thresholds and baseline C come from VALIDATION; nothing was tuned on TEST)")
    if warning:
        L.append(warning)
    L.append(f"partition evaluated: {'VALIDATION (phase 1); the test split files were not opened' if part == 'val' else 'TEST'}")
    L.append("")
    L += E.definitions_lines(hop_s)
    L.append("")
    L.append("MODELS AND PIPELINE")
    for s in scorers:
        how = ("shared inference loader" if s.branches == "both" else
               "loaded in the script with the loader's checks; " + ("zero Branch A embedding" if s.branches == "b_only"
                                                                   else "zero Branch B input, all features flagged missing"))
        L.append(f"- {s.label}: {s.ident} | branches {s.branches} | {how}")
    for label, r in pending:
        L.append(f"- {label}: PENDING (no {r}/{SEED_FOLDER}/best.pt when the tool ran)")
    for s in scorers:
        L += parity_lines(scored[("val", "clean")], s.run, root / args.checkpoints / s.run / SEED_FOLDER / "predictions_val.csv", cfgs["states_mapping"]["target_states"])
    L.append(f"- {B0_NAME}: always the most frequent trained state among TRAIN clips: {majority} (TRAIN clip counts: "
             + ", ".join(f"{k} {v}" for k, v in train_counts.items()) + "; a tie goes to the earlier state in calm,"
             " stressed, angry, distressed)")
    for lb in linear:
        aug = (f"{lb.n_aug} of {lb.n_clips} clips telephony-augmented by the pipeline's own draw (probability"
               f" {cfgs['telephony']['apply']['train_augmentation_prob']}, run seed {PIPELINE_SEED}, epoch {AUG_EPOCH})"
               if lb.n_aug else f"clean audio, {lb.n_clips} clips")
        L.append(f"- {lb.name}: {n_features} eGeMAPS deviations from TRAIN population statistics (fresh baseline per"
                 f" window, missing -> 0); {lb.n_windows} TRAIN windows, {aug}; multinomial logistic regression,"
                 f" class_weight balanced, lbfgs, max_iter {B1_MAX_ITER}. C chosen ONCE on clean VALIDATION clip UAR from"
                 f" {list(B1_C_GRID)}: " + ", ".join(f"C={c:g} UAR {u:.3f}" for c, u in lb.grid) + f" -> C = {lb.c:g}")
    L.append("")
    L.append("COVERAGE (evaluated partition; each condition is scored on its OWN usable clips)")
    for cond in CONDITIONS:
        sc = scored[(part, cond)]
        t = sc.table
        line = [f"- {cond}: clips in split {sc.clips_total}, usable {t['clip_id'].nunique()}, dropped"
                f" {sc.clips_total - t['clip_id'].nunique()} (no voiced window); windows {sc.windows_total}, used {len(t)},"
                f" dropped unvoiced {sc.unvoiced}, too short {sc.short}"]
        if sc.codecs:
            line.append("; codecs (clips): " + ", ".join(f"{k} {v}" for k, v in sorted(sc.codecs.items())))
        L.append("".join(line))
        for cname, code in CORPORA[1:]:
            n_usable = t.loc[t["corpus"] == code, "clip_id"].nunique()
            L.append(f"    {cname}: usable clips {n_usable}")
    L.append(f"- paired subset (usable in BOTH conditions): {paired_n[0]} clips, {paired_n[1]} speakers")
    tel = cfgs["telephony"]
    L.append(f"- telephony chain (configs/telephony.yaml, as in training): {tel['sample_rates']['telephony_hz']} Hz,"
             f" band-pass {tel['bandpass']['low_hz']}-{tel['bandpass']['high_hz']} Hz, codec drawn per clip from"
             f" {tel['codec']['choices']}, {tel['noise']['source']} noise at SNR {tel['noise']['snr_db_min']}-"
             f"{tel['noise']['snr_db_max']} dB drawn per clip, seed {tel['seed']} + clip id; applied in memory")
    main_label = scorers[0].label
    for cname, _ in CORPORA:
        b = clip_blocks[(main_label, "clean", cname)]
        L.append(f"- {cname}, clean (clip level): clips {b.n_items}, speakers {b.n_speakers}, trained-state label"
                 f" {b.n_state}, arousal rows {b.n_arousal}, valence rows {b.n_valence}, distress defined {b.n_distress},"
                 f" distress MASKED (excluded) {b.n_distress_masked}")
    L.append("- arousal/valence labels are DERIVED from the acted categories; distress labels are a PROXY")
    sm = (cfgs["safety"].get("smoothing") or {})
    L.append(f"- smoothed variant: EMA alpha {EMA_ALPHA:g} (configs/safety.yaml smoothing: method {sm.get('method')},"
             f" ema_alpha {sm.get('ema_alpha')})")
    L.append("")

    pend = [label for label, _ in pending]
    L.append("TABLE 1. STATE, PER CLIP, each condition on its own usable clips (UAR, macro-F1, per-class recall; [95% CI]; chance UAR 0.25)")
    L.append("model | condition | corpus | clips (speakers) | UAR | macro-F1 | recall calm | recall stressed | recall angry | recall distressed")
    for cond in CONDITIONS:
        for name in names:
            for cname, _ in CORPORA:
                b = clip_blocks.get((name, cond, cname))
                if b is None:
                    continue
                st = b.state
                L.append(f"{name} | {cond} | {cname} | {b.n_state} ({b.n_speakers}) | {st['uar'].fmt()} | {st['macro_f1'].fmt()} | "
                         + " | ".join(st[f"recall_{s}"].fmt() for s in STATE_COLS))
    L += [f"{p} | pending" for p in pend]
    L.append("")
    L.append("TABLE 2. AROUSAL / VALENCE CCC, PER CLIP (clip value = mean over windows; labels DERIVED) [95% CI]")
    L.append("model | condition | corpus | arousal rows | CCC arousal | valence rows | CCC valence")
    for cond in CONDITIONS:
        for name in names:
            if name not in neural:
                continue
            for cname, _ in CORPORA:
                b = clip_blocks[(name, cond, cname)]
                L.append(f"{name} | {cond} | {cname} | {b.n_arousal} | {b.av['ccc_arousal'].fmt()} | {b.n_valence} | {b.av['ccc_valence'].fmt()}")
    L.append("baselines B0, B1, B1b: state only (no arousal, valence or distress output)")
    L += [f"{p} | pending" for p in pend]
    L.append("")
    L.append("TABLE 3. DISTRESS (PROXY), PER CLIP: ONE threshold per model chosen on CLEAN VALIDATION clips at 5% FA,"
             " applied unchanged to clean AND telephony; masked rows excluded [95% CI]")
    if part == "val":
        L.append("NOTE: in phase 1 the clean threshold is chosen AND evaluated on clean validation, so the clean pooled FA"
                 " is ~5% by construction; the telephony FA is what that threshold achieves on telephony.")
    L.append("model | condition | corpus | clip score | threshold (clean val) | distress 1 / 0 clips | recall | FA achieved | AUROC")
    for cond in CONDITIONS:
        for name in names:
            if name not in neural:
                continue
            for key in ("raw", "ema0.3"):
                for cname, code in CORPORA:
                    b = clip_blocks[(name, cond, cname)]
                    td = by_corpus(ev_items[cond][name].clips, code).true_distress
                    d = b.distress[key]
                    L.append(f"{name} | {cond} | {cname} | {'max raw' if key == 'raw' else 'max EMA 0.3'} | "
                             f"{E.fmt_threshold(thresholds[name][key])} | {int((td == 1).sum())} / {int((td == 0).sum())} | "
                             f"{d['recall'].fmt()} | {d['fa'].fmt()} | {d['auroc'].fmt()}")
    L.append("SECONDARY (re-calibrated per condition, not deployable): threshold re-chosen on TELEPHONY validation, max raw, pooled")
    for name in names:
        if name in neural:
            d = recal_blocks[name]
            L.append(f"{name} | telephony | pooled | max raw | {E.fmt_threshold(recal[name])} (telephony val) | "
                     f"{d['recall'].fmt()} | {d['fa'].fmt()} | re-calibrated per condition, not deployable")
    L += [f"{p} | pending" for p in pend]
    L.append("")
    L.append(f"TABLE 4. PAIRED, PER CLIP: the {paired_n[0]} clips ({paired_n[1]} speakers) usable in BOTH conditions;"
             " difference = telephony - clean, speaker-bootstrap 95% CI (same resampled speakers for both conditions);"
             " distress at the ONE clean-validation threshold (max raw)")
    L.append("model | metric | clean | telephony | difference")
    for name in names:
        p = paired[name]
        for k in E.PAIRED_METRICS:
            if f"{k}_clean" in p:
                L.append(f"{name} | {k} | {p[k + '_clean'].fmt()} | {p[k + '_telephony'].fmt()} | {p[k + '_diff'].fmt()}")
    L += [f"{p} | pending" for p in pend]
    L.append("")
    L.append("TABLE 5. PER WINDOW (pooled corpora, own usable windows): state UAR and macro-F1, CCC, distress AUROC [95% CI]")
    L.append("model | condition | windows (speakers) | UAR | macro-F1 | CCC arousal | CCC valence | distress AUROC")
    for cond in CONDITIONS:
        for name in names:
            b = win_blocks[(name, cond)]
            nn = name in neural
            L.append(f"{name} | {cond} | {b.n_state} ({b.n_speakers}) | {b.state['uar'].fmt()} | {b.state['macro_f1'].fmt()} | "
                     f"{b.av['ccc_arousal'].fmt() if nn else 'n/a'} | {b.av['ccc_valence'].fmt() if nn else 'n/a'} | "
                     f"{b.distress['raw']['auroc'].fmt() if nn else 'n/a'}")
    L.append("")
    L.append("TABLE 6. CONFUSION MATRICES, PER CLIP, pooled corpora (rows true, columns predicted)")
    for cond in CONDITIONS:
        for name in names:
            L.append(f"{name} | {cond}")
            L += ["  " + x for x in E.confusion_lines(clip_blocks[(name, cond, 'pooled')].confusion)]
    L.append("")
    L.append("NOT ATTEMPTED / PENDING")
    L += [f"{p} | pending (no checkpoint yet)" for p in pend]
    L += [f"{row} | not attempted" for row in E.NOT_ATTEMPTED]
    L.append("")
    L.append("PREDICTION FILES (git-ignored; per window and per clip, labels, speaker, corpus, gender, age band, condition): "
             + ", ".join(pred_files))
    L.append("")
    L.append("MARKDOWN (paste into docs/RESULTS_TABLE.md by hand; this tool does not write docs/)")
    L += markdown(names, neural, clip_blocks, part, pend)
    L.append("")
    L += E.what_not_shown_lines()
    if part == "val":
        L.append("")
        L.append(f"phase 2 (only when a human says so): {PHASE2_COMMAND}")
    text = "\n".join(L) + "\n"
    sys.stdout.write(text)
    return text


def markdown(names: Sequence[str], neural: set[str], blocks: Mapping[tuple[str, str, str], E.Block], partition: str,
             pending: Sequence[str]) -> list[str]:
    part = "validation" if partition == "val" else "TEST (run once)"
    out = [f"PROVISIONAL: acted speech, few speakers, clip level. Partition: {part}. Pooled CREMA-D + RAVDESS,"
           " per clip, each condition on its own usable clips, 95% speaker-bootstrap CIs. Distress: proxy labels,"
           " ONE threshold per model from clean validation at 5% FA, no smoothing.",
           "",
           "| Model | Condition | UAR (4 states) | Macro-F1 | CCC arousal | CCC valence | Distress recall | FA achieved | Distress AUROC |",
           "|---|---|---|---|---|---|---|---|---|"]
    for cond in CONDITIONS:
        for name in names:
            b = blocks[(name, cond, "pooled")]
            nn = name in neural
            cells = [b.state["uar"].fmt(), b.state["macro_f1"].fmt(),
                     b.av["ccc_arousal"].fmt() if nn else "n/a", b.av["ccc_valence"].fmt() if nn else "n/a",
                     b.distress["raw"]["recall"].fmt() if nn else "n/a", b.distress["raw"]["fa"].fmt() if nn else "n/a",
                     b.distress["raw"]["auroc"].fmt() if nn else "n/a"]
            out.append(f"| {name} | {cond} | " + " | ".join(cells) + " |")
    for p in pending:
        out.append(f"| {p} | - | pending | | | | | | |")
    for row in E.NOT_ATTEMPTED:
        out.append(f"| {row} | - | not attempted | | | | | | |")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
