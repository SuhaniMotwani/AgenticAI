"""Tests for src/vaani/eval/content_invariance.py and scripts/content_invariance.py (task A5-lite).
Synthetic prediction, metadata and split tables only; no audio, no model."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from vaani.eval import content_invariance as C  # noqa: E402
from vaani.eval import evaluation as E  # noqa: E402

STATES7 = ("calm", "stressed", "angry", "evasive", "distressed", "resigned", "cooperative")
FOUR = E.STATES4
SENTS = ("cremad:AAA", "cremad:BBB", "cremad:CCC")
FORBIDDEN = ("adversaries", "probes", "contrastive", "losses", "sampler", "objective", "labels",
             "vaani.data", "loaders", "pipeline", "feature_provider", "training", "whisper")


def load_script():
    spec = importlib.util.spec_from_file_location("content_invariance_script", REPO / "scripts" / "content_invariance.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("content_invariance_script", mod)
    spec.loader.exec_module(mod)
    return mod


def clip_id(spk: str, sent: str, state: str) -> str:
    return f"cremad:{spk}_{sent.split(':')[1]}_{state}"


def world(tmp: Path, *, model_right: bool = True, partition: str = "test", n_test: int = 6, n_train: int = 6):
    """Every speaker says every sentence in every trained state (a matched, fully crossed corpus)."""
    import pandas as pd

    meta, train, test = [], [], []
    for role, n, out in (("tr", n_train, train), ("te", n_test, test)):
        for k in range(n):
            spk = f"{role}{k}"
            for s in SENTS:
                for st in FOUR:
                    cid = clip_id(spk, s, st)
                    meta.append({"clip_id": cid, "dataset": "crema_d", "sentence_id": s, "state": st})
                    out.append({"clip_id": cid, "speaker_id": f"cremad:{spk}", "state": st})
    sp = tmp / "splits"
    sp.mkdir()
    pd.DataFrame([{k: r[k] for k in ("clip_id", "speaker_id")} for r in train]).to_csv(sp / "train_crema_d.csv", index=False)
    pd.DataFrame(columns=["clip_id", "speaker_id"]).to_csv(sp / "train_ravdess.csv", index=False)
    pd.DataFrame(columns=["clip_id", "reason"]).to_csv(sp / "excluded.csv", index=False)
    md = pd.DataFrame(meta)
    n = len(test)
    probs = np.zeros((n, len(STATES7)))
    pred = [r["state"] if model_right else "calm" for r in test]
    probs[np.arange(n), [STATES7.index(p) for p in pred]] = 1.0
    nan = np.full(n, np.nan)
    it = E.Items(np.array([r["speaker_id"] for r in test], dtype=object), np.array(["crema_d"] * n, dtype=object),
                 probs, STATES7, np.array([STATES7.index(r["state"]) for r in test]), nan, nan, nan, nan, nan, nan, nan)
    cache = E.prediction_frame(it, partition=partition, condition="clean", level="clip", model=C.MAIN_MODEL,
                               clip_id=np.array([r["clip_id"] for r in test], dtype=object), window=None,
                               gender=np.array(["female"] * n, dtype=object), age_band=np.array(["<30"] * n, dtype=object))
    return cache, md, sp


# ============================================================================ pieces
def test_one_hot_marks_one_column_and_an_unseen_sentence_is_all_zero() -> None:
    x = C.one_hot(["b", "a", "z"], ("a", "b"))
    assert x.tolist() == [[0, 1], [1, 0], [0, 0]]


def test_text_baseline_learns_the_sentence_when_the_sentence_gives_the_state_away() -> None:
    sents = ["s1"] * 10 + ["s2"] * 10 + ["s3"] * 10 + ["s4"] * 10
    states = ["calm"] * 10 + ["stressed"] * 10 + ["angry"] * 10 + ["distressed"] * 10
    clf, vocab = C.fit_text_baseline(sents, states)
    assert vocab == ("s1", "s2", "s3", "s4")
    assert C.predict_text(clf, vocab, ["s3", "s1"]).tolist() == [2, 0]


def test_matched_pairs_count_only_pairs_with_different_true_states() -> None:
    spk = np.array(["a", "a", "a", "b", "b"], dtype=object)
    sent = np.array(["x", "x", "x", "x", "x"], dtype=object)
    true4 = np.array([0, 0, 1, 2, 2])  # speaker b has one state only: no group
    pred = np.array(["calm", "calm", "calm", "angry", "calm"], dtype=object)
    ps, diff, groups = C.matched_pairs(spk, sent, true4, pred)
    assert groups == 1 and len(diff) == 2  # (0,2) and (1,2); (0,1) has the same true state
    assert ps.tolist() == ["a", "a"] and diff.tolist() == [False, False]


def test_per_sentence_uar() -> None:
    true4 = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    pred4 = np.array([0, 1, 2, 3, 0, 0, 0, 0])
    sents = np.array(["x"] * 4 + ["y"] * 4, dtype=object)
    per = C.per_sentence_uar(true4, pred4, sents, ["x", "y"])
    assert per == {"x": 1.0, "y": 0.25}


# ============================================================================ the report
def test_report_on_a_matched_corpus(tmp_path: Path) -> None:
    cache, md, sp = world(tmp_path)
    r = C.content_report(cache, md, sp, n_boot=50)
    assert r["clips"] == 6 * 3 * 4 and r["speakers"] == 6 and r["text_baseline"]["train_clips"] == 6 * 3 * 4
    assert r["text_baseline"]["uar"]["point"] == pytest.approx(0.25)  # the words give nothing away here
    assert r["main_model_uar"]["point"] == 1.0
    assert r["sentence_state_counts"]["cremad:AAA"] == {s: 6 for s in FOUR}
    per = r["per_sentence_uar_crema_d"]
    assert set(per["values"]) == set(SENTS) and per["min"] == per["max"] == 1.0 and per["std_ddof0"] == 0.0
    mp = r["matched_pairs"]
    assert mp["speaker_sentence_groups"] == 18 and mp["pairs"] == 18 * 6 and mp["speakers"] == 6
    assert mp["main_fraction_differ"]["point"] == 1.0 and mp["text_fraction_differ"] == 0.0
    lines = "\n".join(C.markdown_lines(r, "x.csv.gz"))
    assert "text-only baseline (sentence id)" in lines and "| cremad:AAA | 6 | 6 | 6 | 6 | 24 |" in lines


def test_a_model_that_ignores_the_voice_never_separates_matched_pairs(tmp_path: Path) -> None:
    cache, md, sp = world(tmp_path, model_right=False)
    r = C.content_report(cache, md, sp, n_boot=20)
    assert r["main_model_uar"]["point"] == 0.25 and r["matched_pairs"]["main_fraction_differ"]["point"] == 0.0


def test_bootstrap_is_repeatable_with_the_same_seed(tmp_path: Path) -> None:
    cache, md, sp = world(tmp_path)
    rng = np.random.default_rng(3)
    probs = cache[[f"prob_{s}" for s in STATES7]].to_numpy()
    flip = rng.random(len(cache)) < 0.3  # some wrong predictions so the CIs are not degenerate
    probs[flip] = np.roll(probs[flip], 1, axis=1)
    cache[[f"prob_{s}" for s in STATES7]] = probs
    a = C.content_report(cache, md, sp, n_boot=100, seed=1234)
    b = C.content_report(cache, md, sp, n_boot=100, seed=1234)
    c = C.content_report(cache, md, sp, n_boot=100, seed=7)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert json.dumps(a, sort_keys=True) != json.dumps(c, sort_keys=True)


def test_refuses_a_validation_cache_and_unknown_clips(tmp_path: Path) -> None:
    cache, md, sp = world(tmp_path, partition="val")
    with pytest.raises(E.EvalError, match="not a TEST prediction cache"):
        C.content_report(cache, md, sp, n_boot=5)
    other = tmp_path / "b"
    other.mkdir()
    cache, md, sp = world(other)
    with pytest.raises(C.ContentError, match="missing from the metadata"):
        C.content_report(cache, md.iloc[1:], sp, n_boot=5)


# ============================================================================ script and isolation
def test_script_writes_only_outputs_and_no_ids(tmp_path: Path) -> None:
    script = load_script()
    cache, md, sp = world(tmp_path)
    (tmp_path / "outputs" / "a2").mkdir(parents=True)
    cache.to_csv(tmp_path / "outputs" / "a2" / "predictions_test.csv.gz", index=False)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    md.to_csv(tmp_path / "data" / "processed" / "metadata_labelled.csv", index=False)
    sp.rename(tmp_path / "data" / "splits")
    assert script.main(["--n-boot", "20"], root=tmp_path) == 0
    out = tmp_path / "outputs" / "a5"
    js, mdt = (out / "content_invariance.json").read_text(), (out / "content_invariance.md").read_text()
    assert json.loads(js)["format"] == C.FORMAT and "Matched pairs" in mdt
    assert "te0" not in js + mdt and "tr0" not in js + mdt  # no speaker or clip ids
    for bad in ("docs", "configs", "src/vaani/safety"):
        assert script.main(["--out-dir", bad, "--n-boot", "5"], root=tmp_path) == 2


def test_modules_load_no_model_no_audio_and_nothing_training_only() -> None:
    for path in (REPO / "src" / "vaani" / "eval" / "content_invariance.py", REPO / "scripts" / "content_invariance.py"):
        names: list[str] = []
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                names += [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                names += [a.name for a in node.names]
        bad = [n for n in names if any(f in n for f in FORBIDDEN + ("torch", "soundfile", "checkpoint", "streaming"))]
        assert not bad, (path.name, bad)
