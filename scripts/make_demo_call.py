"""Build the matched-text demo calls from public CREMA-D clips of ONE VALIDATION-split speaker (D4-D4e).

D4e: demo clips are chosen on VALIDATION data only (the TEST split is never used for the demo).
The speaker is given as an anonymous number (--val-speaker-number N: the N-th validation speaker
in id order among those in no train split, the same numbering as scripts/diagnose_demo_calls.py's
V01..V14 labels); only that number is printed, never the dataset's speaker id.

Each call = a neutral lead-in (the within-call baseline's warm-up), then a target section of 4
sentences, with 0.5 s gaps between sentences:

    call A: target section neutral (CREMA-D NEU)
    call B: target section fear    (CREMA-D FEA; states_mapping.yaml maps it to "stressed")
    call C: target section sad     (CREMA-D SAD; states_mapping.yaml maps it to "distressed")

Lead-in, two rules:
- default (D4b): neutral sentences, all different from the target sentences, are added in a seeded
  order until the lead-in holds at least --min-lead-voiced-s seconds of voiced windows (default 12,
  above model.yaml baselining.warmup_voiced_s = 10). "Voiced window" uses the engine's own rule: a
  3 s window (1 s hop) ending inside the lead-in whose energy-VAD mask (streaming.yaml vad) covers
  at least vad.min_voiced_fraction; each counts as one hop of voiced speech, as in the baseline.
- --lead-sentences N (D4 used 4): the first N sentences of the same seeded order.
If a speaker has too few neutral sentences the build is refused (nothing is repeated). NOTE: the
engine freezes the baseline at CAUTION and above, so the warm-up completes in a call only if the
lead-in stays NORMAL (docs/ASSUMPTIONS.md A27).

Seeding (D4c): every random choice for a speaker (target sentences, lead-in order, neutral orders)
comes from a generator seeded by (--seed, the speaker id), and the gap noise from --seed alone. So
a speaker's calls are the same whichever speakers are built before it: this script and the
offline diagnostic (scripts/diagnose_demo_calls.py) build identical calls for the same speaker
(tested). The speaker itself is drawn with --seed when --speaker is not given.

The three calls share the SAME speaker, the SAME lead-in clips and EXACTLY the same 4 target
sentences; only the target section's emotion differs. Only clips of the VALIDATION split are used,
and the speaker is checked to appear in no train split. Clips are used as recorded
(no editing, no resampling: CREMA-D is 16 kHz); only "Unspecified" intensity clips are used.

The 0.5 s gaps are synthetic comfort noise at about -80 dBFS (seeded), not exact digital zeros:
a run of exact zeros longer than audio_quality.dropout_max_s would be refused as a dropout. The
gap noise is the same in every call, so the lead-in (clips and gaps) is bit-identical (checked).

Writes demo/calls/call_{a_neutral,b_fear,c_sad}.wav (git-ignored) and, unless --no-scenes,
demo/scenes.local.json (git-ignored; demo/scenes.json is never touched) with one engine scene
per call. Prints the anonymous speaker number, sentence codes and emotions; never a file path or
a speaker id.

    .venv\\Scripts\\python scripts\\make_demo_call.py --val-speaker-number N [--seed 1234]
        [--lead-sentences N | --min-lead-voiced-s S] [--overwrite] [--no-scenes]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import soundfile
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vaani.audio.vad import EnergyVad, EnergyVadConfig  # noqa: E402

SR = 16000
GAP_S = 0.5
GAP_RMS = 1e-4  # about -80 dBFS comfort noise
N_TARGET = 4
MIN_LEAD_VOICED_S = 12.0
INTENSITY = "Unspecified"
CALLS = (("a", "neutral", "cremad:NEU"), ("b", "fear", "cremad:FEA"), ("c", "sad", "cremad:SAD"))
LEAD_LABEL = "cremad:NEU"
SCENES_FORMAT = "vaani-demo-scenes-v1"
SPLIT_FILES = {"train": ("train_crema_d.csv", "train_ravdess.csv"), "val": ("val_crema_d.csv", "val_ravdess.csv"),
               "test": ("test_crema_d.csv", "test_ravdess.csv")}


class BuildError(Exception):
    """Inputs missing or no speaker meets the rule (exit code 2)."""


def read_csv(path: Path, root: Path = ROOT) -> list[dict[str, str]]:
    if not path.is_file():
        rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name
        raise BuildError(f"{rel} not found")
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def split_speakers(splits_dir: Path, names: Sequence[str]) -> set[str]:
    out: set[str] = set()
    for n in names:
        p = splits_dir / n
        if p.is_file():
            out |= {r["speaker_id"] for r in read_csv(p, p.parent)}
    return out


def eligible(clips: list[dict[str, str]]) -> dict[str, dict[str, dict[str, str]]]:
    """{sentence_id: {source_label: clip row}} for clean, Unspecified-intensity clips."""
    by: dict[str, dict[str, dict[str, str]]] = {}
    for r in clips:
        if r["intensity"] != INTENSITY or (r.get("flags") or "").strip():
            continue
        by.setdefault(r["sentence_id"], {})[r["source_label"]] = r
    return by


@dataclass(frozen=True)
class WindowRule:
    """The engine's window / voiced rule (model.yaml window, streaming.yaml vad)."""

    window_samples: int
    hop_samples: int
    hop_s: float
    min_voiced_fraction: float
    vad: Callable[[np.ndarray, int], np.ndarray]


def window_rule(root: Path = ROOT) -> WindowRule:
    model = yaml.safe_load((root / "configs" / "model.yaml").read_text(encoding="utf-8"))
    streaming = yaml.safe_load((root / "configs" / "streaming.yaml").read_text(encoding="utf-8"))
    w, h = float(model["window"]["length_s"]), float(model["window"]["hop_s"])
    return WindowRule(int(round(w * SR)), int(round(h * SR)), h, float(streaming["vad"]["min_voiced_fraction"]),
                      EnergyVad(EnergyVadConfig.from_streaming_yaml(streaming)))


def voiced_windows(audio: np.ndarray, rule: WindowRule) -> int:
    """Number of full windows (ends at W, W+H, ... <= len) that the engine's VAD rule calls voiced."""
    n = 0
    for end in range(rule.window_samples, audio.size + 1, rule.hop_samples):
        mask = np.asarray(rule.vad(audio[end - rule.window_samples:end].copy(), SR))
        n += int(mask.mean() >= rule.min_voiced_fraction)
    return n


def join(parts: list[np.ndarray], rng: np.random.Generator, *, trailing_gap: bool = False) -> np.ndarray:
    out: list[np.ndarray] = []
    for i, p in enumerate(parts):
        if i:
            out.append((rng.standard_normal(int(GAP_S * SR)) * GAP_RMS).astype(np.float32))
        out.append(p)
    if trailing_gap:
        out.append((rng.standard_normal(int(GAP_S * SR)) * GAP_RMS).astype(np.float32))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def gap_rng(seed: int) -> np.random.Generator:
    """A fresh generator per call: the same gap noise in every call."""
    return np.random.default_rng([seed, 1])


def speaker_rng(seed: int, speaker: str, purpose: str = "calls") -> np.random.Generator:
    """The generator of one speaker's choices: depends only on (seed, speaker, purpose)."""
    h = int.from_bytes(hashlib.sha256(f"{speaker}|{purpose}".encode()).digest()[:8], "little")
    return np.random.default_rng([seed, h])


def choose_targets(by: dict[str, dict[str, dict[str, str]]], rng: np.random.Generator) -> list[str] | None:
    labels = [c[2] for c in CALLS]
    ok = sorted(s for s, d in by.items() if all(lab in d for lab in labels))
    if len(ok) < N_TARGET:
        return None
    return sorted(rng.choice(ok, N_TARGET, replace=False).tolist())


def choose_lead(candidates: Sequence[str], load_clip: Callable[[str], np.ndarray], rng: np.random.Generator,
                seed: int, rule: WindowRule, min_voiced_s: float,
                n_sentences: int | None = None) -> tuple[list[str], np.ndarray, int] | None:
    """Add candidate sentences in a seeded order until the lead-in (clips + gaps, with the gap
    that follows it) has ``min_voiced_s`` seconds of voiced windows, or (``n_sentences``) take
    the first ``n_sentences`` of that order. None if they run out."""
    order = [candidates[i] for i in rng.permutation(len(candidates))]
    if n_sentences is not None:
        if n_sentences < 1 or len(order) < n_sentences:
            return None
        chosen = order[:n_sentences]
        lead = join([load_clip(s) for s in chosen], gap_rng(seed), trailing_gap=True)
        return chosen, lead, voiced_windows(lead, rule)
    chosen: list[str] = []
    clips: list[np.ndarray] = []
    for s in order:
        chosen.append(s)
        clips.append(load_clip(s))
        lead = join(clips, gap_rng(seed), trailing_gap=True)
        nv = voiced_windows(lead, rule)
        if nv * rule.hop_s >= min_voiced_s:
            return chosen, lead, nv
    return None


@dataclass
class Built:
    speaker: str
    lead: list[str]
    targets: list[str]
    calls: dict[str, np.ndarray]
    lead_samples: int
    lead_voiced_windows: int
    lead_vad_voiced_s: float
    neutral_clips: dict[str, np.ndarray] = field(repr=False, default_factory=dict)  # lead + target sentences, NEU


def load(raw_root: Path, rel: str) -> np.ndarray:
    x, sr = soundfile.read(str(raw_root / rel), dtype="float32", always_2d=True)
    if sr != SR:
        raise BuildError(f"a clip is {sr} Hz, expected {SR} Hz (no resampling here)")
    if x.shape[1] != 1:
        raise BuildError("a clip is not mono")
    return x[:, 0]


def build_calls(spk: str, by: dict[str, dict[str, dict[str, str]]], raw_root: Path, seed: int, rule: WindowRule,
                min_voiced_s: float = MIN_LEAD_VOICED_S, lead_sentences: int | None = None) -> Built | None:
    """The three calls of one speaker (seeded by ``seed`` and the speaker only), or None if the
    speaker lacks the clips."""
    rng = speaker_rng(seed, spk)
    targets = choose_targets(by, rng)
    if targets is None:
        return None
    cands = sorted(s for s, d in by.items() if LEAD_LABEL in d and s not in targets)
    got = choose_lead(cands, lambda s: load(raw_root, by[s][LEAD_LABEL]["path"]), rng, seed, rule, min_voiced_s,
                      lead_sentences)
    if got is None:
        return None
    lead, lead_audio, nv = got
    calls: dict[str, np.ndarray] = {}
    for c, _, label in CALLS:
        g = gap_rng(seed)
        lead_part = join([load(raw_root, by[s][LEAD_LABEL]["path"]) for s in lead], g, trailing_gap=True)
        calls[c] = np.concatenate([lead_part, join([load(raw_root, by[s][label]["path"]) for s in targets], g)])
    n = lead_audio.size
    if not all(np.array_equal(lead_audio, x[:n]) for x in calls.values()):
        raise BuildError("internal: the lead-in differs between calls")
    vad_s = float(np.asarray(rule.vad(lead_audio.copy(), SR)).sum()) / SR
    neutral = {s: load(raw_root, by[s][LEAD_LABEL]["path"]) for s in [*lead, *targets]}
    return Built(spk, lead, targets, calls, n, nv, vad_s, neutral)


def neutral_orders(built: Built, seed: int, n: int = 3) -> list[list[str]]:
    """``n`` different orders of the speaker's neutral sentences (lead-in + target sentences, all
    NEU). The first is the order of call A; the others are seeded shuffles, all distinct."""
    base = [*built.lead, *built.targets]
    orders = [base]
    rng = speaker_rng(seed, built.speaker, "neutral_orders")
    for _ in range(1000):
        if len(orders) == n:
            break
        o = [base[i] for i in rng.permutation(len(base))]
        if o not in orders:
            orders.append(o)
    if len(orders) < n:
        raise BuildError("cannot make enough different neutral orders")
    return orders


def neutral_call(built: Built, order: Sequence[str], seed: int) -> np.ndarray:
    return join([built.neutral_clips[s] for s in order], gap_rng(seed))


@dataclass
class Inputs:
    raw_root: Path
    meta: list[dict[str, str]]          # metadata rows of the split's clips
    speakers: list[str]                 # sorted speakers of the split
    gender: dict[str, str]
    seen_elsewhere: set[str]            # speakers in the other splits that must stay apart


def read_inputs(split: str, root: Path = ROOT) -> Inputs:
    """CREMA-D clips of one split; ``seen_elsewhere`` = speakers of train (and val, for test)."""
    data_cfg = yaml.safe_load((root / "configs" / "data.yaml").read_text(encoding="utf-8"))
    paths = data_cfg["paths"]
    splits_dir = root / paths["splits_dir"]
    raw_root = root / paths["raw_dir"] / data_cfg["datasets"]["crema_d"]["root"]
    rows = read_csv(splits_dir / SPLIT_FILES[split][0], root)
    ids = {r["clip_id"] for r in rows}
    others = ("train",) if split == "val" else ("train", "val")
    seen = split_speakers(splits_dir, [f for o in others for f in SPLIT_FILES[o]])
    meta = [r for r in read_csv(root / paths["metadata_csv"], root) if r["clip_id"] in ids]
    return Inputs(raw_root, meta, sorted({r["speaker_id"] for r in rows}),
                  {r["speaker_id"]: r["gender"] for r in meta}, seen)


def speaker_clips(inp: Inputs, spk: str) -> dict[str, dict[str, dict[str, str]]]:
    return eligible([r for r in inp.meta if r["speaker_id"] == spk])


def speaker_pool(inp: Inputs) -> list[str]:
    """The split's speakers that appear in no other split that must stay apart, in id order.
    Speaker number N (1-based) is pool[N - 1] here and in scripts/diagnose_demo_calls.py."""
    return [s for s in inp.speakers if s not in inp.seen_elsewhere]


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    who = ap.add_mutually_exclusive_group()
    who.add_argument("--val-speaker-number", type=int,
                     help="the N-th VALIDATION speaker (1-based, id order; the V01.. numbering of the diagnostic)")
    who.add_argument("--speaker", help="a VALIDATION-split CREMA-D speaker id (default: chosen with --seed)")
    ap.add_argument("--seed", type=int, default=1234)
    lead = ap.add_mutually_exclusive_group()
    lead.add_argument("--min-lead-voiced-s", type=float, default=MIN_LEAD_VOICED_S,
                      help="voiced seconds (voiced windows x hop) the neutral lead-in must hold (default 12)")
    lead.add_argument("--lead-sentences", type=int, help="a lead-in of exactly N neutral sentences (D4: 4)")
    ap.add_argument("--overwrite", action="store_true", help="replace existing calls / scenes.local.json")
    ap.add_argument("--no-scenes", action="store_true", help="do not write demo/scenes.local.json")
    args = ap.parse_args(argv)
    try:
        inp = read_inputs("val", root)
        rule = window_rule(root)
        pool = speaker_pool(inp)
        if args.val_speaker_number is not None:
            if not 1 <= args.val_speaker_number <= len(pool):
                raise BuildError(f"--val-speaker-number must be 1..{len(pool)}")
            order = [pool[args.val_speaker_number - 1]]
        elif args.speaker:
            if args.speaker not in inp.speakers:
                raise BuildError("that speaker is not a VALIDATION-split speaker")
            if args.speaker in inp.seen_elsewhere:
                raise BuildError("that speaker also appears in a train split; refusing")
            order = [args.speaker]
        else:
            order = [pool[i] for i in np.random.default_rng(args.seed).permutation(len(pool))]
        built = None
        for spk in order:
            built = build_calls(spk, speaker_clips(inp, spk), inp.raw_root, args.seed, rule,
                                args.min_lead_voiced_s, args.lead_sentences)
            if built is not None:
                break
        if built is None:
            want = (f"{args.lead_sentences} lead-in sentences" if args.lead_sentences is not None
                    else f"a neutral lead-in of {args.min_lead_voiced_s:g} voiced seconds")
            raise BuildError(f"no chosen VALIDATION speaker has {N_TARGET} clean sentences in NEU, FEA and SAD "
                             f"plus {want}")

        out_dir = root / "demo" / "calls"
        out_dir.mkdir(parents=True, exist_ok=True)
        names = {c: f"call_{c}_{emo}.wav" for c, emo, _ in CALLS}
        scenes_path = root / "demo" / "scenes.local.json"
        exist = [n for n in names.values() if (out_dir / n).exists()]
        if not args.overwrite and (exist or (not args.no_scenes and scenes_path.exists())):
            raise BuildError("demo calls or demo/scenes.local.json already exist; rerun with --overwrite")

        lead_s = built.lead_samples / SR
        print(f"speaker: V{pool.index(built.speaker) + 1:02d} (validation speaker {pool.index(built.speaker) + 1} "
              f"of {len(pool)}, id order; VALIDATION split only, in no train split)")
        print(f"lead-in (all calls, {len(built.lead)} sentences, {lead_s:.1f} s): "
              f"{', '.join(s.split(':')[1] for s in built.lead)} [neutral]")
        print(f"lead-in voiced: {built.lead_voiced_windows} voiced windows = "
              f"{built.lead_voiced_windows * rule.hop_s:.0f} s for the baseline; VAD voiced frames "
              f"{built.lead_vad_voiced_s:.1f} s")
        print(f"target sentences (all calls, same order): {', '.join(s.split(':')[1] for s in built.targets)}")
        for c, emo, label in CALLS:
            soundfile.write(str(out_dir / names[c]), built.calls[c], SR, subtype="PCM_16")
            print(f"call {c.upper()}: lead-in neutral, target {emo} ({label}) -> {names[c]}, "
                  f"{built.calls[c].size / SR:.1f} s, target section starts at {lead_s:.1f} s")
        print("check: the lead-in (clips and gaps) is bit-identical in all three calls")
        if not args.no_scenes:
            doc: dict[str, Any] = {"format": SCENES_FORMAT, "audio_root": str(out_dir.resolve()), "scenes": [
                {"id": f"call-{c}", "title": f"Call {c.upper()}: neutral lead-in, {emo} target section (same "
                                            f"speaker, same sentences)", "source": "engine", "pair": False,
                 "audio": [names[c]]} for c, emo, _ in CALLS]}
            scenes_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
            print("wrote demo/scenes.local.json (3 engine scenes; demo/scenes.json unchanged)")
    except BuildError as exc:
        print(f"make_demo_call: refused: {exc}", file=sys.stderr)
        return 2
    except (KeyError, OSError) as exc:  # the message may hold a path: print the kind only
        print(f"make_demo_call: cannot read an input ({type(exc).__name__}); check data/ and configs/data.yaml",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
