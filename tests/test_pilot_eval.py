"""Tests for scripts/pilot_eval.py (task PILOT-EVAL).

Hermetic: synthetic labels and synthetic engine updates only. The listed clip files are EMPTY
placeholders (no audio); no checkpoint, no WavLM, no network. The real-clip path is not run here.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "pilot_eval.py"
STATES7 = ("calm", "stressed", "angry", "evasive", "distressed", "resigned", "cooperative")
FORBIDDEN = ("adversaries", "probes", "contrastive", "losses", "sampler", "objective", "labels",
             "vaani.data", "loaders", "pipeline", "feature_provider", "training", "whisper")


def load_script():
    spec = importlib.util.spec_from_file_location("pilot_eval_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("pilot_eval_script", mod)
    spec.loader.exec_module(mod)
    return mod


P = load_script()

GOOD_ROWS = [
    ("S001_self_recorded_01.wav", "S001", "calm", "calm"),
    ("S001_self_recorded_02.wav", "S001", "angry", "angry"),
    ("S002_self_recorded_01.wav", "S002", "stressed", "distressed"),
    ("S002_self_recorded_02.wav", "S002", "distressed", "distressed"),
]


def write_labels(path: Path, rows, header=("file", "speaker_id", "self_label", "rater_label")) -> Path:
    lines = [",".join(header)] + [",".join(r) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def world(tmp: Path, rows=GOOD_ROWS, header=("file", "speaker_id", "self_label", "rater_label")):
    """A temporary audio folder of EMPTY placeholder files plus a labels CSV."""
    audio = tmp / "pilot" / "audio"
    audio.mkdir(parents=True)
    for r in rows:
        if r and r[0]:
            (audio / r[0]).write_bytes(b"")
    labels = write_labels(tmp / "pilot" / "labels.csv", rows, header)
    return audio, labels


def upd(probs7, voiced=True):
    return {"kind": "window", "voiced": voiced, "state_names": list(STATES7),
            "state_probs": None if probs7 is None else list(probs7)}


def onehot(state, p=0.7):
    rest = (1.0 - p) / (len(STATES7) - 1)
    return [p if s == state else rest for s in STATES7]


# ============================================================================ Krippendorff alpha
def test_alpha_perfect_agreement_is_one():
    assert P.krippendorff_alpha_nominal([["a", "a"], ["b", "b"], ["a", "a"]]) == pytest.approx(1.0)


def test_alpha_reference_value():
    units = [["a", "a"], ["a", "b"], ["b", "b"], ["b", "a"], ["a", "a"], ["b", "b"]]
    assert P.krippendorff_alpha_nominal(units) == pytest.approx(0.389, abs=1e-3)


def test_alpha_systematic_disagreement():
    units = [["a", "b"], ["b", "a"], ["a", "b"], ["b", "a"]]
    assert P.krippendorff_alpha_nominal(units) == pytest.approx(-0.75)


def test_alpha_undefined_without_variation():
    assert P.krippendorff_alpha_nominal([["a", "a"], ["a", "a"]]) is None
    assert P.krippendorff_alpha_nominal([["a", None]]) is None


# ============================================================================ file-name guard
@pytest.mark.parametrize("name", ["S001_clip.wav", "selfrecorded.wav", "S001-self-recorded.wav", ""])
def test_name_guard_rejects(name):
    with pytest.raises(P.PilotError):
        P.check_name(name)


def test_name_guard_accepts():
    P.check_name("S001_self_recorded_01.wav")


def test_labels_reject_a_name_without_mark(tmp_path):
    rows = [*GOOD_ROWS[:1], ("S001_other_02.wav", "S001", "calm", "calm")]
    audio, labels = world(tmp_path, rows)
    with pytest.raises(P.PilotError, match="self_recorded"):
        P.validate(labels, audio)


def test_normal_mode_refuses_before_scoring(tmp_path):
    rows = [("S001_plain.wav", "S001", "calm", "calm")]
    audio, labels = world(tmp_path, rows)
    called = []
    rc = P.main(["--audio-dir", str(audio), "--labels", str(labels)], root=tmp_path,
                scorer_factory=lambda c, r: called.append(1) or ((lambda b: []), None))
    assert rc == 2 and not called


# ============================================================================ --dry-run
def dry(tmp_path, audio, labels, capsys, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("dry run must not load a model")

    monkeypatch.setattr(P, "load_scorer", boom)
    rc = P.main(["--audio-dir", str(audio), "--labels", str(labels), "--dry-run"], root=tmp_path)
    return rc, capsys.readouterr()


def test_dry_run_ok_loads_nothing_and_writes_nothing(tmp_path, capsys, monkeypatch):
    audio, labels = world(tmp_path)
    rc, cap = dry(tmp_path, audio, labels, capsys, monkeypatch)
    assert rc == 0
    assert "4 clips, 2 speakers" in cap.out and "no model" in cap.out
    assert not (tmp_path / "results").exists()


def test_dry_run_catches_bad_label(tmp_path, capsys, monkeypatch):
    rows = [*GOOD_ROWS[:3], ("S002_self_recorded_02.wav", "S002", "happy", "calm")]
    audio, labels = world(tmp_path, rows)
    rc, cap = dry(tmp_path, audio, labels, capsys, monkeypatch)
    assert rc == 2 and "self_label must be one of" in cap.err


def test_dry_run_catches_missing_column(tmp_path, capsys, monkeypatch):
    rows = [r[:3] for r in GOOD_ROWS]
    audio, labels = world(tmp_path, rows, header=("file", "speaker_id", "self_label"))
    rc, cap = dry(tmp_path, audio, labels, capsys, monkeypatch)
    assert rc == 2 and "missing column" in cap.err and "rater_label" in cap.err


def test_dry_run_catches_duplicate_file(tmp_path, capsys, monkeypatch):
    rows = [*GOOD_ROWS, GOOD_ROWS[0]]
    audio, labels = world(tmp_path, rows)
    rc, cap = dry(tmp_path, audio, labels, capsys, monkeypatch)
    assert rc == 2 and "duplicate" in cap.err


def test_dry_run_catches_missing_rater_and_missing_file(tmp_path, capsys, monkeypatch):
    rows = [*GOOD_ROWS[:3], ("S002_self_recorded_02.wav", "S002", "calm", "")]
    audio, labels = world(tmp_path, rows)
    rc, cap = dry(tmp_path, audio, labels, capsys, monkeypatch)
    assert rc == 2 and "rater_label is missing" in cap.err
    (audio / GOOD_ROWS[1][0]).unlink()
    write_labels(labels, GOOD_ROWS)
    rc, cap = dry(tmp_path, audio, labels, capsys, monkeypatch)
    assert rc == 2 and "not found" in cap.err and str(audio) not in cap.err


def test_dry_run_rejects_non_anonymised_speaker_and_path(tmp_path, capsys, monkeypatch):
    audio, labels = world(tmp_path, [("S001_self_recorded_01.wav", "Asha", "calm", "calm")])
    rc, cap = dry(tmp_path, audio, labels, capsys, monkeypatch)
    assert rc == 2 and "anonymised" in cap.err
    write_labels(labels, [("sub/S001_self_recorded_01.wav", "S001", "calm", "calm")])
    rc, cap = dry(tmp_path, audio, labels, capsys, monkeypatch)
    assert rc == 2 and "bare file name" in cap.err


# ============================================================================ clip prediction
def test_prediction_is_mean_over_voiced_windows_of_trained_states():
    ups = [upd(onehot("angry", 0.6)), upd(onehot("calm", 0.5)), upd(onehot("calm", 0.5)),
           upd(onehot("stressed", 0.99), voiced=False)]  # the unvoiced window does not count
    assert P.clip_prediction(ups) == "calm"
    untrained = [upd(onehot("evasive", 0.9))]
    untrained[0]["state_probs"][STATES7.index("distressed")] = 0.05
    assert P.clip_prediction(untrained) == "distressed"  # evasive is outside the four trained states


def test_unscored_clip_handling():
    assert P.clip_prediction([]) is None
    assert P.clip_prediction([upd(onehot("calm"), voiced=False)]) is None
    assert P.clip_prediction([upd(None, voiced=True)]) is None  # voiced but refused before scoring
    assert P.clip_prediction([{"kind": "tick", "voiced": None, "state_names": list(STATES7),
                               "state_probs": None}]) is None


def fake_scorer(script):
    """score(bytes) returns the next synthetic update list (the bytes are ignored: empty files)."""
    it = iter(script)
    return lambda ckpt, root: ((lambda data: next(it)), "0123456789ab")


def run_full(tmp_path, script):
    audio, labels = world(tmp_path)
    rc = P.main(["--audio-dir", str(audio), "--labels", str(labels)], root=tmp_path,
                scorer_factory=fake_scorer(script))
    out = tmp_path / "results" / "reports"
    return rc, audio, labels, out


def test_report_with_an_unscored_clip(tmp_path, capsys):
    script = [[upd(onehot("calm"))], [upd(onehot("angry"))], [upd(onehot("distressed"))],
              [upd(onehot("calm"), voiced=False)]]
    rc, _, _, out = run_full(tmp_path, script)
    assert rc == 0
    rep = json.loads((out / "pilot_selfrec.json").read_text(encoding="utf-8"))
    assert rep["n_clips"] == 4 and rep["n_speakers"] == 2 and rep["n_scored"] == 3 and rep["n_unscored"] == 1
    assert rep["unscored"] == [{"clip": 4, "speaker_id": "S002"}]
    assert rep["clips"][3]["predicted"] == "unscored"
    assert rep["accuracy_vs_self_label"] == pytest.approx(2 / 3)
    assert rep["uar_states_present"] == ["calm", "stressed", "angry"]
    assert rep["uar_vs_self_label"] == pytest.approx(2 / 3)
    assert sum(map(sum, rep["confusion"]["counts"])) == 3
    assert rep["agreement_self_vs_rater"] == pytest.approx(0.75)
    units = [[r[2], r[3]] for r in GOOD_ROWS]
    assert rep["krippendorff_alpha_nominal"] == pytest.approx(P.krippendorff_alpha_nominal(units))
    assert sorted(p.name for p in out.iterdir()) == ["pilot_selfrec.json", "pilot_selfrec.md"]


# ============================================================================ report hygiene
def test_report_text_has_no_path_backslash_or_file_name(tmp_path, capsys):
    script = [[upd(onehot("calm"))], [upd(onehot("angry"))], [upd(onehot("stressed"))], []]
    rc, audio, labels, out = run_full(tmp_path, script)
    assert rc == 0
    header = P.HEADER.format(speakers=2, clips=4)
    for name in ("pilot_selfrec.md", "pilot_selfrec.json"):
        text = (out / name).read_text(encoding="utf-8")
        assert "\\" not in text and "/" not in text
        assert str(audio) not in text and str(labels) not in text and str(tmp_path) not in text
        assert not any(r[0] in text for r in GOOD_ROWS) and "self_recorded" not in text
        assert header in text
    assert (out / "pilot_selfrec.md").read_text(encoding="utf-8").splitlines()[0] == header
    assert json.loads((out / "pilot_selfrec.json").read_text(encoding="utf-8"))["header"] == header
    assert header == ("Pilot, acted speech, Indian-English speakers, n=2 speakers, 4 clips. "
                      "Not tuned on; not a test-set result; intervals are not meaningful at this size.")


@pytest.mark.parametrize("text", ["C:\\pilot\\audio", "a/b", "S001_self_recorded_01.wav"])
def test_check_clean_refuses(text):
    with pytest.raises(P.PilotError):
        P.check_clean(text, [P.Row("S001_self_recorded_01.wav", "S001", "calm", "calm")])


def test_out_dir_must_be_under_results_or_outputs(tmp_path, capsys):
    audio, labels = world(tmp_path)
    rc = P.main(["--audio-dir", str(audio), "--labels", str(labels), "--out-dir", "configs"], root=tmp_path,
                scorer_factory=fake_scorer([[]] * 4))
    assert rc == 2 and not (tmp_path / "configs").exists()


def test_checkpoint_dir_accepts_file_or_folder():
    assert P.checkpoint_dir(Path("models/release/best.pt")) == Path("models/release")
    assert P.checkpoint_dir(Path("models/release")) == Path("models/release")


# ============================================================================ imports
def test_script_imports_nothing_training_only_and_no_asr():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods.append(node.module or "")
    vaani = [m for m in mods if m.startswith("vaani")]
    assert vaani == ["vaani.demo", "vaani.demo.browser_input"]  # the WAV-upload path only, imported lazily
    assert not [m for m in mods if any(f in m for f in FORBIDDEN)]
    top_level = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert not [n for n in top_level if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("vaani")]
