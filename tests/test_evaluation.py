"""Tests for src/vaani/eval/evaluation.py and scripts/evaluate.py (task A2). Synthetic data only."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from vaani.eval import evaluation as E  # noqa: E402

STATES7 = ("calm", "stressed", "angry", "evasive", "distressed", "resigned", "cooperative")


def load_script():
    spec = importlib.util.spec_from_file_location("evaluate_script", REPO / "scripts" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("evaluate_script", mod)
    spec.loader.exec_module(mod)
    return mod


def items(true_state, pred_state, speakers, *, distress=None, true_distress=None, a=None, ta=None) -> E.Items:
    n = len(true_state)
    probs = np.zeros((n, len(STATES7)))
    probs[np.arange(n), [STATES7.index(s) for s in pred_state]] = 1.0
    ts = np.array([STATES7.index(s) if s is not None else -1 for s in true_state])
    nan = np.full(n, np.nan)
    d = nan if distress is None else np.asarray(distress, dtype=float)
    return E.Items(np.array(speakers, dtype=object), np.array(["crema_d"] * n, dtype=object), probs, STATES7, ts,
                   nan if a is None else np.asarray(a, float), nan, nan if ta is None else np.asarray(ta, float), nan,
                   d, d, nan if true_distress is None else np.asarray(true_distress, dtype=float))


# ============================================================================ metrics on tiny cases
def test_uar_macro_f1_and_recall_by_hand() -> None:
    # calm: 2 of 2 right; stressed: 1 of 2; angry: 0 of 1 (predicted calm); distressed: 1 of 1
    true = ["calm", "calm", "stressed", "stressed", "angry", "distressed"]
    pred = ["calm", "calm", "stressed", "angry", "calm", "distressed"]
    it = items(true, pred, ["s1"] * 6)
    cm = E.state_confusion(it)
    assert cm.tolist() == [[2, 0, 0, 0, 0], [0, 1, 1, 0, 0], [1, 0, 0, 0, 0], [0, 0, 0, 1, 0]]
    assert E.recalls(cm).tolist() == [1.0, 0.5, 0.0, 1.0]
    assert E.uar(cm) == pytest.approx((1 + 0.5 + 0 + 1) / 4)
    # F1: calm 2*2/(2+3)=0.8, stressed 2*1/(2+1)=2/3, angry 0, distressed 1
    assert E.macro_f1(cm) == pytest.approx((0.8 + 2 / 3 + 0 + 1) / 4)


def test_prediction_on_an_untrained_head_is_a_miss_in_the_extra_column() -> None:
    it = items(["calm", "stressed", "angry", "distressed"], ["evasive", "stressed", "angry", "distressed"], ["s"] * 4)
    cm = E.state_confusion(it)
    assert cm[0].tolist() == [0, 0, 0, 0, 1]
    assert E.uar(cm) == pytest.approx(0.75)


def test_uar_undefined_without_every_class_and_chance_majority() -> None:
    cm = E.confusion(np.array([0, 0, 1]), np.array([0, 0, 1]), 4, 5)
    assert math.isnan(E.uar(cm)) and math.isnan(E.macro_f1(cm))
    true = ["calm", "stressed", "angry", "distressed"] * 3
    assert E.uar(E.state_confusion(items(true, ["stressed"] * 12, ["s"] * 12))) == pytest.approx(0.25)


def test_ccc_and_auroc_by_hand() -> None:
    assert E.safe_ccc(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(1.0)
    # t = [0, 2], p = [1, 1]: cov 0 -> CCC 0
    assert E.safe_ccc(np.array([0.0, 2.0]), np.array([1.0, 1.0])) == pytest.approx(0.0)
    # t = [0, 1, 2], p = t + 1: 2*(2/3) / (2/3 + 2/3 + 1) = (4/3)/(7/3) = 4/7
    assert E.safe_ccc(np.array([0.0, 1, 2]), np.array([1.0, 2, 3])) == pytest.approx(4 / 7)
    assert E.auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == pytest.approx(0.75)
    assert E.auroc(np.array([0.5, 0.5]), np.array([0, 1])) == pytest.approx(0.5)  # a tie counts one half
    assert math.isnan(E.auroc(np.array([0.1, 0.2]), np.array([1, 1])))


# ============================================================================ bootstrap
def test_bootstrap_resamples_whole_speakers_and_is_reproducible() -> None:
    speakers = np.array(["a", "a", "a", "b", "b", "c", "d", "d", "d", "d"], dtype=object)
    groups = {s: set(np.flatnonzero(speakers == s).tolist()) for s in set(speakers)}
    seen: list[np.ndarray] = []

    def stat(idx: np.ndarray) -> dict[str, float]:
        seen.append(idx.copy())
        return {"mean": float(np.mean(idx))}

    r1 = E.speaker_bootstrap(stat, speakers, n_boot=200, seed=1234)
    first = [x.copy() for x in seen]
    for idx in first[1:]:  # first call is the point estimate on all items
        counts = {s: sum(1 for i in idx if i in g) for s, g in groups.items()}
        for s, g in groups.items():
            assert counts[s] % len(g) == 0  # a speaker's windows always come together
        assert sum(counts[s] // len(groups[s]) for s in groups) == len(groups)  # n_speakers draws
    seen.clear()
    r2 = E.speaker_bootstrap(stat, speakers, n_boot=200, seed=1234)
    assert [x.tolist() for x in seen] == [x.tolist() for x in first]
    assert r1["mean"] == r2["mean"]
    seen.clear()
    r3 = E.speaker_bootstrap(stat, speakers, n_boot=200, seed=99)
    assert (r3["mean"].low, r3["mean"].high) != (r1["mean"].low, r1["mean"].high)


def test_bootstrap_skips_undefined_resamples_per_key() -> None:
    it = items(["calm", "stressed", "angry", "distressed"], ["calm", "stressed", "angry", "distressed"],
               ["a", "b", "c", "d"])
    res = E.speaker_bootstrap(E.state_stat(it), it.speaker, n_boot=300, seed=1234)
    assert res["uar"].point == 1.0
    assert 0 < res["uar"].n_valid < 300  # resamples missing a class are skipped, not counted


# ============================================================================ masked rows, threshold
def test_masked_distress_rows_are_excluded() -> None:
    td = [1, 0, np.nan, 0, np.nan]
    d = [0.9, 0.1, 0.99, 0.2, 0.0]
    stat = E.distress_stat(np.array(d), np.array(td), 0.5)
    r = stat(np.arange(5))
    assert r["recall"] == 1.0 and r["fa"] == 0.0 and r["auroc"] == 1.0
    it = items(["calm"] * 5, ["calm"] * 5, list("abcde"), distress=d, true_distress=td)
    blk = E.evaluate_block(it, {"raw": 0.5}, has_av=False, has_distress=True, n_boot=10, seed=1)
    assert (blk.n_distress, blk.n_distress_masked) == (3, 2)
    # a masked row with a huge score never changes the validation threshold
    t1 = E.distress_threshold(np.array([0.1, 0.2, 0.9, 0.3] * 10), np.array([0, 0, 1, 0] * 10))
    t2 = E.distress_threshold(np.array([0.1, 0.2, 0.9, 0.3] * 10 + [0.99]), np.array([0, 0, 1, 0] * 10 + [np.nan]))
    assert t1 == t2


def test_threshold_comes_from_validation_and_test_rows_cannot_change_it() -> None:
    rng = np.random.default_rng(0)
    val_s = rng.random(200)
    val_y = (rng.random(200) < 0.3).astype(float)
    t = E.distress_threshold(val_s, val_y)
    neg = np.sort(val_s[val_y == 0])
    assert np.mean(neg >= t) <= E.TARGET_FA  # at most 5% validation false alarms
    # evaluated (test) rows: whatever they are, the rule applies the same validation threshold
    for test_s in (np.zeros(50), np.ones(50), rng.random(50)):
        test_y = (rng.random(50) < 0.5).astype(float)
        r = E.distress_stat(test_s, test_y, t)(np.arange(50))
        assert r["recall"] == pytest.approx(float(np.mean(test_s[test_y == 1] >= t)))
        assert E.distress_threshold(val_s, val_y) == t  # unchanged after seeing test rows
    # the threshold function only takes validation arrays
    import inspect
    assert list(inspect.signature(E.distress_threshold).parameters) == ["val_scores", "val_labels", "target_fa"]


def test_script_thresholds_use_validation_items_only() -> None:
    src = (REPO / "scripts" / "evaluate.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "distress_threshold"]
    assert calls, "the script must call distress_threshold"
    for c in calls:
        for a in c.args:
            names = {x.id for x in ast.walk(a) if isinstance(x, ast.Name)}
            assert names <= {"vc", "vt"}, names  # validation items only, never ev_items (the evaluated partition)
    assert 'vc = val_items["clean"][name].clips' in src  # the deployable threshold: CLEAN validation
    assert 'vt = val_items["telephony"][name].clips' in src  # secondary row only
    assert 'recal[name] = E.distress_threshold(vt.' in src


def test_one_clean_validation_threshold_is_used_for_both_conditions() -> None:
    src = (REPO / "scripts" / "evaluate.py").read_text(encoding="utf-8")
    # the blocks of BOTH conditions get thresholds[name] (no condition in the key)
    assert "sub, thresholds.get(name, {}), has_av=is_nn" in src
    assert "thresholds[(name, cond)]" not in src
    assert "re-calibrated per condition, not deployable" in src


# ============================================================================ clip aggregation
def ema03(d):
    out = [d[0]]
    for v in d[1:]:
        out.append(0.3 * v + 0.7 * out[-1])
    return out


def test_ema_smoothing_matches_the_engine_code() -> None:
    script = load_script()
    d = [0.2, 0.9, 0.4, 0.95]
    assert script.ema_smoother(1.0)(d) == pytest.approx(ema03(d))


def test_clip_aggregation_mean_probs_mean_av_max_distress() -> None:
    probs = np.zeros((3, 7))
    probs[0, 0], probs[0, 1] = 0.6, 0.4
    probs[1, 0], probs[1, 1] = 0.3, 0.7
    probs[2, 2] = 1.0
    it, ids = E.aggregate_clips(np.array(["c1", "c1", "c2"], dtype=object), np.array([1, 0, 0]),
                                np.array(["s", "s", "t"], dtype=object), np.array(["x", "x", "y"], dtype=object),
                                probs, STATES7, np.array([0, 0, 2]), np.array([0.2, 0.4, 0.0]), np.zeros(3),
                                np.array([0.5, 0.5, 0.1]), np.zeros(3), np.array([0.3, 0.8, 0.1]),
                                np.array([1.0, 1.0, np.nan]), smooth=ema03)
    assert ids.tolist() == ["c1", "c2"]
    assert np.argmax(it.state_prob[0]) == 1  # mean (0.45, 0.55) -> stressed
    assert it.arousal[0] == pytest.approx(0.3)
    assert it.distress[0] == pytest.approx(0.8)  # max over windows
    # window order: window 0 (0.8) then window 1 (0.3): EMA 0.8, 0.3*0.3+0.7*0.8 = 0.65 -> max 0.8
    assert it.distress_smoothed[0] == pytest.approx(0.8)
    assert math.isnan(it.true_distress[1])


# ============================================================================ test lock, output guard
def test_test_lock_refuses_without_final_and_refuses_a_repeat(tmp_path: Path) -> None:
    assert E.check_test_lock(tmp_path, partition="val", final=False, allow_repeat=False) is None
    with pytest.raises(E.EvalError, match="--final"):
        E.check_test_lock(tmp_path, partition="test", final=False, allow_repeat=False)
    assert E.check_test_lock(tmp_path, partition="test", final=True, allow_repeat=False) is None
    E.record_test_use(tmp_path, {"partition": "test"})
    assert json.loads((tmp_path / "outputs" / "test_used.json").read_text())["runs"][0]["partition"] == "test"
    with pytest.raises(E.EvalError, match="already used"):
        E.check_test_lock(tmp_path, partition="test", final=True, allow_repeat=False)
    warn = E.check_test_lock(tmp_path, partition="test", final=True, allow_repeat=True)
    assert warn and "ALREADY USED" in warn


def test_script_refuses_test_before_reading_anything(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    script = load_script()
    # tmp_path has no configs or data: a refusal must happen before any of it is read
    assert script.main(["--partition", "test"], root=tmp_path) == 2
    assert "--final" in capsys.readouterr().err
    assert not (tmp_path / "outputs" / "test_used.json").exists()
    E.record_test_use(tmp_path, {"partition": "test"})
    assert script.main(["--partition", "test", "--final"], root=tmp_path) == 2
    assert "already used" in capsys.readouterr().err
    assert len(json.loads((tmp_path / "outputs" / "test_used.json").read_text())["runs"]) == 1


@pytest.mark.parametrize("bad", ["configs/x.txt", "docs/RESULTS_TABLE.md", "src/vaani/safety/x.txt", "x.txt"])
def test_never_writes_configs_docs_or_safety(tmp_path: Path, bad: str, capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(E.EvalError):
        E.check_output_path(bad, tmp_path)
    assert load_script().main(["--out", bad], root=tmp_path) == 2
    assert load_script().main(["--cache-dir", str(Path(bad).parent)], root=tmp_path) == 2
    assert E.check_output_path("outputs/a2/r.txt", tmp_path) == (tmp_path / "outputs" / "a2" / "r.txt").resolve()


# ============================================================================ isolation
FORBIDDEN = ("adversaries", "probes", "contrastive", "losses", "sampler", "objective", "labels",
             "vaani.data", "loaders", "pipeline", "feature_provider", "training", "whisper")


def test_evaluation_module_imports_nothing_training_only() -> None:
    names: list[str] = []
    for node in ast.walk(ast.parse((REPO / "src" / "vaani" / "eval" / "evaluation.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            names += [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            names += [a.name for a in node.names]
    assert not [n for n in names if any(f in n for f in FORBIDDEN)], names


def test_importing_evaluation_loads_no_training_module_in_a_fresh_process() -> None:
    code = r"""
import sys
sys.path.insert(0, sys.argv[1])
import vaani.eval.evaluation
bad = [m for m in sys.modules if m.startswith(("vaani.training", "vaani.data", "vaani.models.adversaries",
       "vaani.models.losses", "vaani.eval.probes")) or "whisper" in m.lower()]
print("BAD", bad)
sys.exit(1 if bad else 0)
"""
    r = subprocess.run([sys.executable, "-c", code, str(REPO / "src")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "BAD []" in r.stdout, r.stdout + r.stderr


def test_no_inference_module_imports_the_evaluation_tool() -> None:
    for pkg in ("streaming", "demo", "safety", "audio", "features", "models"):
        for p in (REPO / "src" / "vaani" / pkg).glob("*.py"):
            text = p.read_text(encoding="utf-8")
            assert "vaani.eval.evaluation" not in text and "scripts" not in text.split("import"), p.name


def test_not_attempted_and_pending_rows_are_listed(tmp_path: Path) -> None:
    joined = " ".join(E.NOT_ATTEMPTED)
    for row in ("seed 43", "seed 44", "cross-corpus", "self-recorded", "real calls"):
        assert row in joined
    script = load_script()
    runs = [r for _, r in script.MODELS]
    assert "abl_no_contrastive" in runs and "abl_a_only" in runs  # pending rows when their folders are missing
    assert not script.checkpoint_present(tmp_path, "abl_a_only")
    (tmp_path / "abl_a_only" / "seed_42").mkdir(parents=True)
    assert not script.checkpoint_present(tmp_path, "abl_a_only")  # a folder without best.pt is still pending
    (tmp_path / "abl_a_only" / "seed_42" / "best.pt").write_bytes(b"x")
    assert script.checkpoint_present(tmp_path, "abl_a_only")


# ============================================================================ A2b: paired comparison
def test_paired_comparison_same_clips_and_difference() -> None:
    true = ["calm", "stressed", "angry", "distressed"] * 2
    clean = items(true, true, list("aabbccdd"), distress=[0.9, 0.1] * 4, true_distress=[1, 0] * 4)
    tel = items(true, ["calm"] * 8, list("aabbccdd"), distress=[0.4, 0.1] * 4, true_distress=[1, 0] * 4)
    stat = E.paired_stat(clean, tel, 0.5, has_av=False, has_distress=True)
    r = stat(np.arange(8))
    assert r["uar_clean"] == 1.0 and r["uar_telephony"] == 0.25 and r["uar_diff"] == pytest.approx(-0.75)
    assert r["recall_clean"] == 1.0 and r["recall_telephony"] == 0.0 and r["recall_diff"] == -1.0  # ONE threshold 0.5
    res = E.speaker_bootstrap(stat, clean.speaker, n_boot=50, seed=1234)
    assert res["uar_diff"].point == pytest.approx(-0.75)
    with pytest.raises(E.EvalError, match="same clips"):
        E.paired_stat(clean, items(true, true, list("abababab")), 0.5, has_av=False, has_distress=False)


def test_pair_indices_keep_only_clips_usable_in_both() -> None:
    ci, ti = E.pair_indices(np.array(["c1", "c2", "c3", "c5"]), np.array(["c2", "c3", "c4"]))
    assert ci.tolist() == [1, 2] and ti.tolist() == [0, 1]


# ============================================================================ A2b: prediction cache -> fairness
def _cache_frame() -> "pd.DataFrame":
    import pandas as pd

    true = ["calm", "stressed", "angry", "distressed", None] * 2
    it = items(true, ["calm", "stressed", "calm", "distressed", "angry"] * 2, list("aabbccddee"),
               distress=[0.2, 0.9, 0.4, 0.8, 0.1] * 2, true_distress=[0, 1, 0, 1, np.nan] * 2,
               a=np.linspace(-1, 1, 10), ta=np.linspace(-0.8, 1, 10))
    frames = [E.prediction_frame(it, partition="val", condition=c, level="clip", model="m", clip_id=np.array(
        [f"c{i}" for i in range(10)], dtype=object), window=None,
        gender=np.array(["female", "male"] * 5, dtype=object), age_band=np.array(["18-29"] * 10, dtype=object))
        for c in ("clean", "telephony")]
    return pd.concat(frames, ignore_index=True), it


def test_fairness_path_reads_the_prediction_cache(tmp_path: Path) -> None:
    from vaani.eval.metrics import per_group

    df, original = _cache_frame()
    path = tmp_path / "predictions_val.csv.gz"
    df.to_csv(path, index=False)
    back = E.read_prediction_cache(path)
    it, rows = E.items_from_cache(back, model="m", condition="telephony", level="clip")
    assert np.array_equal(it.true_state, original.true_state)  # masked state survives as -1
    assert np.isnan(it.true_distress[4]) and it.distress[1] == pytest.approx(0.9)
    assert E.uar(E.state_confusion(it)) == E.uar(E.state_confusion(original))
    mask, t4, p4 = E.state_targets(it)
    br = per_group(lambda t, p: E.uar(E.confusion(t, p, 4, 5)), [t4[mask], p4[mask]],
                   rows["gender"].to_numpy()[mask], min_n=1)
    assert set(br.groups) == {"female", "male"}
    with pytest.raises(E.EvalError, match="no cached rows"):
        E.items_from_cache(back, model="other", condition="clean", level="clip")
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    with pytest.raises(E.EvalError, match="not a prediction cache"):
        E.read_prediction_cache(tmp_path / "bad.csv")


VAL_CACHE = REPO / "outputs" / "a2" / "predictions_val.csv.gz"


@pytest.mark.skipif(not VAL_CACHE.is_file(), reason="local validation prediction cache not present (git-ignored)")
def test_fairness_path_reads_the_real_validation_cache() -> None:
    df = E.read_prediction_cache(VAL_CACHE)
    assert set(df["partition"]) == {"val"}  # a validation run never writes test rows
    it, rows = E.items_from_cache(df, model="main (run1b)", condition="clean", level="clip")
    assert len(it.speaker) == rows["clip_id"].nunique() and rows["gender"].notna().any()


# ============================================================================ A2b: branch-only scoring, B1b draw
class _FakeFusion:
    def __init__(self) -> None:
        import types
        self.config = types.SimpleNamespace(input_dim_a=3)
        self.seen = {}

    def __call__(self, emb, z, missing, voiced):
        import torch, types
        self.seen = {"emb": emb.clone(), "z": z.clone(), "missing": missing.clone()}
        n = emb.shape[0]
        return types.SimpleNamespace(state_logits=torch.zeros(n, 7), arousal=torch.zeros(n), valence=torch.zeros(n),
                                     distress_logit=torch.zeros(n))


@pytest.mark.parametrize("branches", ["b_only", "a_only", "both"])
def test_branch_only_models_get_the_training_inputs(branches: str) -> None:
    import torch
    script = load_script()
    fusion = _FakeFusion()
    wavlm = None if branches == "b_only" else (lambda w, m: torch.ones(w.shape[0], 3))
    s = script.Scorer("x", "x", branches, wavlm, fusion, "id")
    z, miss = torch.full((2, 4), 2.0), torch.zeros(2, 4, dtype=torch.bool)
    s.score(torch.zeros(2, 10), torch.ones(2, 10, dtype=torch.bool), z, miss, torch.ones(2, dtype=torch.bool))
    seen = fusion.seen
    if branches == "b_only":  # train.TrainModel.embed: zeros for Branch B only
        assert torch.all(seen["emb"] == 0) and torch.all(seen["z"] == 2)
    elif branches == "a_only":  # train.TrainModel.branch_b: zero z, every feature missing
        assert torch.all(seen["emb"] == 1) and torch.all(seen["z"] == 0) and bool(seen["missing"].all())
    else:
        assert torch.all(seen["emb"] == 1) and torch.all(seen["z"] == 2) and not bool(seen["missing"].any())


def test_b1b_uses_the_pipelines_own_augmentation_draw() -> None:
    import types
    import pandas as pd
    script = load_script()
    from vaani.training.pipeline import BranchB

    win = 8
    clips = pd.DataFrame({"clip_id": [f"c{i}" for i in range(6)], "state": ["calm", "angry", None, "stressed",
                          "distressed", "calm"], "split": ["train"] * 6})
    calls = {"aug": []}

    class Pipe:
        settings = types.SimpleNamespace(window_samples=win, hop_samples=4, sample_rate_hz=16000)

        def __init__(self):
            self.clips = clips

        def positions(self, part):
            return list(range(6))

        def waveforms(self, row):
            return np.ones(win, dtype=np.float32)

        def _augment(self, cid, epoch):
            assert epoch == script.AUG_EPOCH
            return cid in ("c0", "c3")

        def augmenter(self, audio, sr, cid):
            calls["aug"].append(cid)
            return audio * 3, "g711_mulaw"

        def features(self, row, specs, *, audio, mask):
            n = len(specs)
            return BranchB(z=np.tile(audio[:, :1], (1, 2)).astype(float), missing=np.zeros((n, 2), dtype=bool),
                           voiced=np.ones(n, dtype=bool))

    X, y, n, n_aug = script.b1_train_features(Pipe(), 1, lambda m: None, augment=True)
    assert (n, n_aug) == (5, 2) and calls["aug"] == ["c0", "c3"]  # the no-state clip is skipped
    assert sorted(set(X[:, 0].tolist())) == [1.0, 3.0]  # augmented clips' features come from augmented audio
    Xc, _, _, n_aug_c = script.b1_train_features(Pipe(), 1, lambda m: None, augment=False)
    assert n_aug_c == 0 and set(Xc[:, 0].tolist()) == {1.0}
