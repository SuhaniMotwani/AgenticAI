"""Pilot evaluation on a small self-recorded, consented, acted set (task PILOT-EVAL).

    .venv\\Scripts\\python scripts\\pilot_eval.py --audio-dir <folder> --labels <labels.csv> --dry-run
    .venv\\Scripts\\python scripts\\pilot_eval.py --audio-dir <folder> --labels <labels.csv>

The audio and the labels live OUTSIDE the repository. The labels CSV has the columns
``file,speaker_id,self_label,rater_label``; ``file`` is a bare file name inside ``--audio-dir``
that contains "self_recorded"; ``speaker_id`` is an anonymised id (S001, S002, ...); both labels
are one of calm, stressed, angry, distressed.

``--dry-run`` only checks the labels CSV and the file names, prints a summary and exits. It
imports no model code and loads no checkpoint and no WavLM.

Normal mode scores every clip with the SAME inference path as the demo's WAV upload
(``vaani.demo.browser_input.read_wav`` + ``borrower_channel_of``, then a new engine per clip from
``vaani.demo.adapter.new_engine`` run by ``adapter.run_engine_clip``), with the demo's default model
input (TRAIN population statistics) and configs/safety.yaml. The checkpoint goes through the
shared inference loader, which loads WavLM from the local cache only. Nothing training-only and
no ASR is imported. Audio is held in memory only. No threshold, model or config is changed, and
the TEST split is never read.

Clip prediction: the argmax of the mean state probability over the clip's voiced (scored)
windows, over the four trained states only. A clip with no such window is "unscored".

Writes ``pilot_selfrec.md`` and ``pilot_selfrec.json`` to ``--out-dir`` (default results/reports).
They hold speaker ids, labels, predictions and summary numbers only: no audio, no file name, no
path and no backslash (checked before writing).

Exit codes: 0 done; 2 an input is missing or invalid (one-line message).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TRAINED_STATES: tuple[str, ...] = ("calm", "stressed", "angry", "distressed")
COLUMNS: tuple[str, ...] = ("file", "speaker_id", "self_label", "rater_label")
NAME_MARK = "self_recorded"
SPEAKER_ID = re.compile(r"^S\d{3,}$")
DEFAULT_OUT = Path("results/reports")
DEFAULT_CHECKPOINT = Path("models/release/best.pt")
OUT_ROOTS: tuple[str, ...] = ("results", "outputs")  # the only top-level folders the reports may go to
JSON_NAME = "pilot_selfrec.json"
MD_NAME = "pilot_selfrec.md"
HEADER = ("Pilot, acted speech, Indian-English speakers, n={speakers} speakers, {clips} clips. "
          "Not tuned on; not a test-set result; intervals are not meaningful at this size.")
METHOD = ("Prediction: argmax of the mean state probability over the clip's voiced windows, over the four "
          "trained states (calm, stressed, angry, distressed); model input on TRAIN population statistics "
          "(the demo default); same inference path as the demo's WAV upload. Accuracy and UAR are against "
          "self_label, over scored clips. Agreement and Krippendorff's alpha (nominal) compare self_label "
          "with rater_label over all clips.")

Updates = list[dict[str, Any]]
Scorer = Callable[[bytes], Updates]


class PilotError(Exception):
    """An input is missing or invalid (exit code 2, one-line message)."""


@dataclass(frozen=True)
class Row:
    """One labelled clip."""

    file: str
    speaker_id: str
    self_label: str
    rater_label: str


# ============================================================================ agreement
def krippendorff_alpha_nominal(units):
    coinc = Counter()
    for u in units:
        vals = [v for v in u if v is not None]
        m = len(vals)
        if m < 2:
            continue
        for a, b in permutations(range(m), 2):
            coinc[(vals[a], vals[b])] += 1.0 / (m - 1)
    n_c = Counter()
    for (c, k), w in coinc.items():
        n_c[c] += w
    n = sum(n_c.values())
    if n <= 1:
        return None
    do = sum(w for (c, k), w in coinc.items() if c != k)
    de = sum(n_c[c] * n_c[k] for c in n_c for k in n_c if c != k) / (n - 1)
    return None if de == 0 else 1.0 - do / de


# ============================================================================ validation
def check_name(name: str) -> None:
    """Refuse a file name that does not mark the clip as self-recorded."""
    if NAME_MARK not in name:
        raise PilotError(f"refused: a file name must contain '{NAME_MARK}'")


def read_labels(path: Path) -> list[Row]:
    """The labels CSV -> rows; refuses a missing column, a label outside the four trained states,
    a missing rater label, a speaker id that is not anonymised, a path in ``file`` and duplicates."""
    p = Path(path)
    if not p.is_file():
        raise PilotError("labels file not found")
    with p.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = [h.strip() for h in (reader.fieldnames or [])]
        missing = [c for c in COLUMNS if c not in header]
        if missing:
            raise PilotError(f"labels CSV is missing column(s): {', '.join(missing)}")
        raw = [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in reader]
    if not raw:
        raise PilotError("labels CSV has no rows")
    rows: list[Row] = []
    seen: set[str] = set()
    for i, r in enumerate(raw, start=1):
        name = r["file"]
        if not name:
            raise PilotError(f"row {i}: empty file name")
        if Path(name).name != name or "/" in name or "\\" in name:
            raise PilotError(f"row {i}: file must be a bare file name, not a path")
        check_name(name)
        if name.lower() in seen:
            raise PilotError(f"row {i}: duplicate file")
        seen.add(name.lower())
        if not SPEAKER_ID.match(r["speaker_id"]):
            raise PilotError(f"row {i}: speaker_id must be an anonymised id such as S001")
        for col in ("self_label", "rater_label"):
            if not r[col]:
                raise PilotError(f"row {i}: {col} is missing (two raters are needed)")
            if r[col] not in TRAINED_STATES:
                raise PilotError(f"row {i}: {col} must be one of {', '.join(TRAINED_STATES)}")
        rows.append(Row(name, r["speaker_id"], r["self_label"], r["rater_label"]))
    return rows


def validate(labels: Path, audio_dir: Path) -> list[Row]:
    """Labels plus file checks: every listed file exists in ``audio_dir``."""
    d = Path(audio_dir)
    if not d.is_dir():
        raise PilotError("audio folder not found")
    rows = read_labels(labels)
    absent = [i for i, r in enumerate(rows, start=1) if not (d / r.file).is_file()]
    if absent:
        raise PilotError(f"{len(absent)} listed file(s) not found in the audio folder (rows {', '.join(map(str, absent))})")
    return rows


def summary_lines(rows: Sequence[Row]) -> list[str]:
    """Dry-run summary (no names, no paths)."""
    speakers = sorted({r.speaker_id for r in rows})
    out = [f"labels OK: {len(rows)} clips, {len(speakers)} speakers ({', '.join(speakers)})"]
    for col in ("self_label", "rater_label"):
        c = Counter(getattr(r, col) for r in rows)
        out.append(f"{col}: " + ", ".join(f"{s} {c.get(s, 0)}" for s in TRAINED_STATES))
    out.append("dry run: no model, checkpoint or WavLM loaded; nothing written")
    return out


# ============================================================================ scoring
def clip_prediction(updates: Sequence[Mapping[str, Any]]) -> str | None:
    """Argmax of the mean state probability over voiced, scored windows, over the four trained
    states; None (unscored) when there is no such window."""
    probs: list[list[float]] = []
    names: list[str] | None = None
    for u in updates:
        if u.get("voiced") is True and u.get("state_probs") is not None:
            names = list(u["state_names"])
            probs.append([float(x) for x in u["state_probs"]])
    if not probs or names is None:
        return None
    idx = [names.index(s) for s in TRAINED_STATES]
    mean = [sum(p[i] for p in probs) / len(probs) for i in idx]
    best = max(range(len(TRAINED_STATES)), key=lambda k: (mean[k], -k))  # ties: first trained state
    return TRAINED_STATES[best]


def checkpoint_dir(path: Path) -> Path:
    """``best.pt`` or the folder holding it -> the folder the shared loader expects."""
    p = Path(path)
    return p.parent if p.name == "best.pt" else p


def load_scorer(checkpoint: Path, root: Path) -> tuple[Scorer, str]:
    """The demo's WAV-upload inference path -> (score(wav bytes) -> update dicts, checkpoint sha256_12).

    Imported here so ``--dry-run`` never imports model code."""
    from vaani.demo import adapter as A
    from vaani.demo.browser_input import BrowserInputError, borrower_channel_of, read_wav

    try:
        cfgs = A.read_configs(root / "configs")
        names, covered, uncovered = A.state_coverage(cfgs["states_mapping"])
        A.preflight_engine(cfgs, root)  # a null config stops here, before the model is loaded
        ckpt = checkpoint_dir(checkpoint)
        if not (ckpt / "best.pt").is_file():
            raise PilotError("checkpoint not found (a best.pt file or the folder holding it)")
        loaded = A.load_checkpoint_model(ckpt, cfgs)
    except A.DemoError as exc:
        raise PilotError(str(exc)) from exc
    sr = int(cfgs["data"]["audio"]["sample_rate_hz"])
    bch = (cfgs["streaming"].get("channels") or {}).get("borrower_channel")
    ctx = A.ClipContext("a", A.SOURCE_ENGINE, loaded.checkpoint_id, names, covered, uncovered,
                        float(cfgs["model"]["window"]["length_s"]), None)

    def score(data: bytes) -> Updates:
        try:
            frames, rate = read_wav(data)
            audio = borrower_channel_of(frames, rate, sr, bch)
        except BrowserInputError as exc:
            raise PilotError(str(exc)) from exc
        del frames
        engine = A.new_engine(cfgs, loaded.model, root, diagnostics=False, model_input=A.MODEL_INPUT_POPULATION)
        out: Updates = []
        A.run_engine_clip(engine, A.file_source(audio, None, sr), ctx, out.append, realtime=False)
        return out

    return score, loaded.sha256_12


# ============================================================================ report
def _rate(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def build_report(rows: Sequence[Row], preds: Sequence[str | None], checkpoint_sha256_12: str | None) -> dict[str, Any]:
    """Counts, accuracy, UAR, confusion, per-clip table, agreement and alpha. Speaker ids only."""
    speakers = sorted({r.speaker_id for r in rows})
    scored = [(r, p) for r, p in zip(rows, preds) if p is not None]
    conf = [[0] * len(TRAINED_STATES) for _ in TRAINED_STATES]
    for r, p in scored:
        conf[TRAINED_STATES.index(r.self_label)][TRAINED_STATES.index(p)] += 1
    recalls = [conf[i][i] / sum(conf[i]) for i in range(len(TRAINED_STATES)) if sum(conf[i])]
    agree = sum(r.self_label == r.rater_label for r in rows)
    return {
        "header": HEADER.format(speakers=len(speakers), clips=len(rows)),
        "method": METHOD,
        "n_clips": len(rows),
        "n_speakers": len(speakers),
        "speakers": speakers,
        "n_scored": len(scored),
        "n_unscored": len(rows) - len(scored),
        "unscored": [{"clip": i, "speaker_id": r.speaker_id}
                     for i, (r, p) in enumerate(zip(rows, preds), start=1) if p is None],
        "accuracy_vs_self_label": _rate(sum(r.self_label == p for r, p in scored), len(scored)),
        "uar_vs_self_label": (sum(recalls) / len(recalls)) if recalls else None,
        "uar_states_present": [s for i, s in enumerate(TRAINED_STATES) if sum(conf[i])],
        "confusion": {"rows_self_label": list(TRAINED_STATES), "columns_predicted": list(TRAINED_STATES),
                      "counts": conf},
        "clips": [{"clip": i, "speaker_id": r.speaker_id, "self_label": r.self_label, "rater_label": r.rater_label,
                   "predicted": p if p is not None else "unscored"}
                  for i, (r, p) in enumerate(zip(rows, preds), start=1)],
        "agreement_self_vs_rater": _rate(agree, len(rows)),
        "krippendorff_alpha_nominal": krippendorff_alpha_nominal([[r.self_label, r.rater_label] for r in rows]),
        "model_input": "population",
        "checkpoint_sha256_12": checkpoint_sha256_12,
    }


def _fmt(v: float | None) -> str:
    return "undefined" if v is None else f"{v:.3f}"


def _pct(v: float | None) -> str:
    return "undefined" if v is None else f"{100.0 * v:.1f}%"


def markdown(report: Mapping[str, Any]) -> str:
    """The report as Markdown; its first line is the header."""
    lines = [report["header"], "", "# Pilot evaluation, self-recorded acted speech", "", report["method"], "",
             "| Item | Value |", "|---|---|",
             f"| Clips | {report['n_clips']} |",
             f"| Speakers | {report['n_speakers']} ({', '.join(report['speakers'])}) |",
             f"| Scored clips | {report['n_scored']} |",
             f"| Unscored clips (no voiced window) | {report['n_unscored']} |",
             f"| Accuracy vs self_label | {_fmt(report['accuracy_vs_self_label'])} |",
             f"| UAR vs self_label (states present: {', '.join(report['uar_states_present']) or 'none'}) "
             f"| {_fmt(report['uar_vs_self_label'])} |",
             f"| Percent agreement, self_label vs rater_label | {_pct(report['agreement_self_vs_rater'])} |",
             f"| Krippendorff's alpha (nominal), self_label vs rater_label | "
             f"{_fmt(report['krippendorff_alpha_nominal'])} |",
             f"| Checkpoint sha256 (first 12) | {report['checkpoint_sha256_12'] or 'n.a.'} |",
             "", "## Confusion matrix (rows self_label, columns predicted; scored clips)", "",
             "| self_label | " + " | ".join(TRAINED_STATES) + " |",
             "|---|" + "---|" * len(TRAINED_STATES)]
    for s, counts in zip(TRAINED_STATES, report["confusion"]["counts"]):
        lines.append(f"| {s} | " + " | ".join(str(c) for c in counts) + " |")
    lines += ["", "## Per clip", "", "| Clip | speaker_id | self_label | rater_label | Predicted |",
              "|---|---|---|---|---|"]
    for c in report["clips"]:
        lines.append(f"| {c['clip']} | {c['speaker_id']} | {c['self_label']} | {c['rater_label']} | {c['predicted']} |")
    lines += ["", "## Unscored clips", ""]
    lines += ([f"- clip {u['clip']} ({u['speaker_id']})" for u in report["unscored"]] or ["- none"])
    return "\n".join(lines) + "\n"


def check_clean(text: str, rows: Sequence[Row] = ()) -> None:
    """Refuse report text holding a path separator or any clip's file name."""
    if "\\" in text or "/" in text:
        raise PilotError("report text holds a path separator; not written")
    low = text.lower()
    if NAME_MARK in low or any(r.file.lower() in low for r in rows):
        raise PilotError("report text holds a file name; not written")


def output_dir(out_dir: Path, root: Path) -> Path:
    """``out_dir`` resolved under ``root``; only inside results/ or outputs/."""
    p = Path(out_dir)
    p = (p if p.is_absolute() else Path(root) / p).resolve()
    r = Path(root).resolve()
    if not any(p == (r / top) or p.is_relative_to(r / top) for top in OUT_ROOTS):
        raise PilotError(f"--out-dir must be inside {' or '.join(OUT_ROOTS)} of the repository")
    return p


# ============================================================================ main
def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--audio-dir", type=Path, required=True, help="folder of self-recorded clips (outside the repo)")
    ap.add_argument("--labels", type=Path, required=True, help="CSV: file,speaker_id,self_label,rater_label")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="inside results/ or outputs/")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="best.pt or the folder holding it")
    ap.add_argument("--dry-run", action="store_true", help="only check the labels and file names; load no model")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None, *, root: Path = ROOT,
         scorer_factory: Callable[[Path, Path], tuple[Scorer, str | None]] | None = None) -> int:
    args = parse_args(argv)
    root = Path(root)
    try:
        rows = validate(args.labels, args.audio_dir)
        if args.dry_run:
            print("\n".join(summary_lines(rows)))
            return 0
        out = output_dir(args.out_dir, root)
        ckpt = args.checkpoint if args.checkpoint.is_absolute() else root / args.checkpoint
        score, sha = (scorer_factory or load_scorer)(ckpt, root)
        preds: list[str | None] = []
        for r in rows:
            check_name(r.file)
            preds.append(clip_prediction(score((Path(args.audio_dir) / r.file).read_bytes())))
        report = build_report(rows, preds, sha)
        md = markdown(report)
        js = json.dumps(report, indent=1, ensure_ascii=True)
        check_clean(md, rows)
        check_clean(js, rows)
    except PilotError as exc:
        print(f"pilot_eval: {exc}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    (out / JSON_NAME).write_text(js + "\n", encoding="utf-8")
    (out / MD_NAME).write_text(md, encoding="utf-8")
    print(md)
    print(f"written: {JSON_NAME}, {MD_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
