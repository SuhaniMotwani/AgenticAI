"""Tests for src/vaani/eval/fairness.py and scripts/fairness.py (task A3). Synthetic prediction tables only."""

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

from vaani.eval import evaluation as E  # noqa: E402
from vaani.eval import fairness as F  # noqa: E402

STATES7 = ("calm", "stressed", "angry", "evasive", "distressed", "resigned", "cooperative")
FOUR = ("calm", "stressed", "angry", "distressed")
FORBIDDEN = ("adversaries", "probes", "contrastive", "losses", "sampler", "objective", "labels",
             "vaani.data", "loaders", "pipeline", "feature_provider", "training", "whisper")


def load_script():
    spec = importlib.util.spec_from_file_location("fairness_script", REPO / "scripts" / "fairness.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("fairness_script", mod)
    spec.loader.exec_module(mod)
    return mod


def speaker_rows(spk: str, *, good: bool, catch_all: bool = True, rng: np.random.Generator | None = None):
    """Four clips (one per trained state). good: every state right; else every clip predicted calm.
    Distress truth: stressed and distressed = 1. catch_all: both distress clips fire, else only one."""
    pred = list(FOUR) if good else ["calm"] * 4
    if rng is not None:
        pred = [FOUR[int(k)] for k in rng.integers(0, 4, 4)]
    distress = [0.1, 0.9 if catch_all else 0.2, 0.1, 0.9]
    return list(FOUR), pred, distress, [0.0, 1.0, 0.0, 1.0]


def cache(speakers: list[dict], *, partition: str = "test", model: str = F.MAIN_MODEL,
          conditions: tuple[str, ...] = ("clean", "telephony")) -> "pd.DataFrame":
    """speakers: dicts with id, gender, corpus, age, good, catch_all (and optional seed for random predictions)."""
    import pandas as pd

    rows = {k: [] for k in ("t", "p", "d", "td", "spk", "corpus", "gender", "age")}
    for s in speakers:
        rng = np.random.default_rng(s["seed"]) if "seed" in s else None
        t, p, d, td = speaker_rows(s["id"], good=s.get("good", True), catch_all=s.get("catch_all", True), rng=rng)
        rows["t"] += t
        rows["p"] += p
        rows["d"] += d
        rows["td"] += td
        rows["spk"] += [s["id"]] * 4
        rows["corpus"] += [s.get("corpus", "crema_d")] * 4
        rows["gender"] += [s["gender"]] * 4
        rows["age"] += [s.get("age", "<30")] * 4
    n = len(rows["t"])
    probs = np.zeros((n, len(STATES7)))
    probs[np.arange(n), [STATES7.index(x) for x in rows["p"]]] = 1.0
    nan = np.full(n, np.nan)
    d = np.asarray(rows["d"], dtype=float)
    it = E.Items(np.array(rows["spk"], dtype=object), np.array(rows["corpus"], dtype=object), probs, STATES7,
                 np.array([STATES7.index(x) for x in rows["t"]]), nan, nan, nan, nan, d, d,
                 np.asarray(rows["td"], dtype=float))
    frames = [E.prediction_frame(it, partition=partition, condition=c, level="clip", model=model,
                                 clip_id=np.array([f"clip{i}" for i in range(n)], dtype=object), window=None,
                                 gender=np.array(rows["gender"], dtype=object),
                                 age_band=np.array(rows["age"], dtype=object)) for c in conditions]
    return pd.concat(frames, ignore_index=True)


def population(n_f: int = 6, n_m: int = 6, n_ravdess: int = 0) -> list[dict]:
    """Females all right, males all predicted calm; the last n_ravdess speakers of each gender are RAVDESS."""
    out = []
    for g, n, good in (("female", n_f, True), ("male", n_m, False)):
        for i in range(n):
            out.append({"id": f"spk_{g}_{i}", "gender": g, "good": good,
                        "corpus": "ravdess" if i >= n - n_ravdess else "crema_d"})
    return out


def find(report: dict, key: str, family: str, name: str) -> dict:
    field = "group" if key == "groups" else "gap"
    hits = [g for g in report[key] if g["family"] == family and g[field] == name]
    assert len(hits) == 1, (family, name, [g[field] for g in report[key]])
    return hits[0]


# ============================================================================ group split
def test_groups_are_split_by_column_and_condition() -> None:
    rep = F.fairness_report(cache(population()), n_boot=50)
    fem, male = find(rep, "groups", "gender", "female"), find(rep, "groups", "gender", "male")
    assert (fem["speakers"], fem["clips"], fem["state_clips"], fem["distress_clips"]) == (6, 24, 24, 24)  # clean only
    assert fem["metrics"]["uar"]["point"] == 1.0 and male["metrics"]["uar"]["point"] == 0.25
    clean, tel = find(rep, "groups", "codec condition", "clean"), find(rep, "groups", "codec condition", "telephony")
    assert (clean["speakers"], clean["clips"], tel["speakers"], tel["clips"]) == (12, 48, 12, 48)
    assert clean["condition"] == "both" and fem["condition"] == "clean"
    gap = find(rep, "gaps", "gender", "female minus male")["metrics"]
    assert gap["uar"]["point"] == pytest.approx(0.75) and gap["uar"]["ci_includes_zero"] is False
    assert gap["recall"]["point"] == 0.0 and gap["recall"]["ci_includes_zero"] is True
    assert find(rep, "gaps", "codec condition", "telephony minus clean")["metrics"]["uar"]["point"] == 0.0


def test_distress_uses_the_one_fixed_threshold_inclusive() -> None:
    items = E.Items(np.array(list("abcd"), dtype=object), np.array(["crema_d"] * 4, dtype=object),
                    np.tile(np.eye(7)[0], (4, 1)), STATES7, np.zeros(4, dtype=int), *([np.full(4, np.nan)] * 4),
                    np.array([0.5804, 0.5803, 0.9, 0.1]), np.array([0.5804, 0.5803, 0.9, 0.1]),
                    np.array([1.0, 1.0, 0.0, 0.0]))
    r = F.group_stat(items, F.THRESHOLD)(np.arange(4))
    assert r["recall"] == 0.5 and r["fa"] == 0.5  # score >= 0.5804 fires
    assert F.THRESHOLD == 0.5804


def test_largest_recall_gap_is_reported() -> None:
    pop = population()
    for s in pop:
        s["good"] = True
        s["catch_all"] = s["gender"] == "female"  # males miss half their distress clips
    rep = F.fairness_report(cache(pop), n_boot=50)
    lg = rep["largest_recall_gap"]
    assert lg["family"] == "gender" and lg["recall"]["point"] == pytest.approx(0.5)
    assert lg["recall"]["ci_includes_zero"] is False
    md = "\n".join(F.markdown_lines(rep, "x.csv.gz"))
    assert "Largest gap in distress recall" in md and "does not include 0" in md
    assert "fair" not in md.lower().replace("fairness", "")  # never called fair or unfair


# ============================================================================ insufficient-data rule
@pytest.mark.parametrize("n_rav, sufficient", [(4, False), (5, True)])
def test_fewer_than_five_speakers_is_insufficient_data(n_rav: int, sufficient: bool) -> None:
    pop = population(n_f=8, n_m=8)
    for i, s in enumerate(pop[:n_rav]):
        s["corpus"] = "ravdess"
    rep = F.fairness_report(cache(pop), n_boot=20)
    rav = find(rep, "groups", "corpus", "RAVDESS")
    assert rav["speakers"] == n_rav and rav["sufficient"] is sufficient
    assert (rav["metrics"] is None) is (not sufficient)
    gap = find(rep, "gaps", "corpus", "RAVDESS minus CREMA-D")
    assert (gap["metrics"] is None) is (not sufficient)
    md = "\n".join(F.markdown_lines(rep, "x.csv.gz"))
    row = [ln for ln in md.splitlines() if ln.startswith("| corpus: RAVDESS")][0]
    assert (F.INSUFFICIENT in row) is (not sufficient)
    assert f"| {n_rav} |" in row  # speaker count is still shown


def test_age_band_missing_values_are_their_own_group() -> None:
    pop = population()
    for s in pop[:2]:
        s["age"] = "missing"
    rep = F.fairness_report(cache(pop), n_boot=20)
    miss = find(rep, "groups", "age band", "missing (no age in metadata)")
    assert miss["speakers"] == 2 and miss["metrics"] is None
    assert find(rep, "groups", "age band", "<30")["speakers"] == 10


# ============================================================================ bootstrap seed repeatability
def test_bootstrap_is_repeatable_with_the_same_seed_and_changes_with_another() -> None:
    pop = [{"id": f"s{i}", "gender": "female" if i % 2 else "male", "seed": i} for i in range(12)]
    df = cache(pop)
    a = F.fairness_report(df, n_boot=100, seed=1234)
    b = F.fairness_report(df, n_boot=100, seed=1234)
    c = F.fairness_report(df, n_boot=100, seed=99)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert json.dumps(a, sort_keys=True) != json.dumps(c, sort_keys=True)
    assert a["groups"][0]["metrics"]["uar"]["point"] == c["groups"][0]["metrics"]["uar"]["point"]  # only CIs move


def test_gap_resamples_draw_both_groups_together_with_evaluation_bootstrap() -> None:
    df = cache(population())
    items, cols = F.clip_table(df)
    clean = cols["condition"] == "clean"
    in_a, in_b = clean & (cols["gender"] == "female"), clean & (cols["gender"] == "male")
    sel = np.flatnonzero(in_a | in_b)
    sub = items.subset(sel)
    direct = E.speaker_bootstrap(F.gap_stat(sub, in_a[sel], F.THRESHOLD), sub.speaker, n_boot=30, seed=7)
    via = F.evaluate_gap(items, in_a, in_b, F.THRESHOLD, n_boot=30, seed=7)["metrics"]["uar"]
    assert via["low"] == direct["uar_gap"].low and via["high"] == direct["uar_gap"].high


# ============================================================================ input and output guards
def test_refuses_a_cache_that_is_not_test() -> None:
    with pytest.raises(F.FairnessError, match="not a TEST prediction cache"):
        F.fairness_report(cache(population(), partition="val"), n_boot=5)


def test_script_writes_only_outputs_and_no_ids(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    script = load_script()
    p = tmp_path / "outputs" / "a2" / "predictions_test.csv.gz"
    p.parent.mkdir(parents=True)
    cache(population()).to_csv(p, index=False)
    assert script.main(["--n-boot", "20"], root=tmp_path) == 0
    out = tmp_path / "outputs" / "a3"
    js, md = (out / "fairness_test.json").read_text(), (out / "fairness_test.md").read_text()
    assert json.loads(js)["format"] == F.FORMAT and "| gender: female |" in md
    assert "spk_" not in js + md and "clip0" not in js + md
    assert sorted(x.name for x in out.iterdir()) == ["fairness_test.json", "fairness_test.md"]
    for bad in ("docs", "configs", "src/vaani/safety"):
        assert script.main(["--out-dir", bad, "--n-boot", "5"], root=tmp_path) == 2
    assert not (tmp_path / "docs").exists()


def test_modules_load_no_model_no_audio_and_nothing_training_only() -> None:
    for path in (REPO / "src" / "vaani" / "eval" / "fairness.py", REPO / "scripts" / "fairness.py"):
        names: list[str] = []
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                names += [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                names += [a.name for a in node.names]
        bad = [n for n in names if any(f in n for f in FORBIDDEN + ("torch", "soundfile", "checkpoint", "streaming"))]
        assert not bad, (path.name, bad)


TEST_CACHE = REPO / "outputs" / "a2" / "predictions_test.csv.gz"


@pytest.mark.skipif(not TEST_CACHE.is_file(), reason="local TEST prediction cache not present (git-ignored)")
def test_real_test_cache_counts_match_the_evaluation_report() -> None:
    df = E.read_prediction_cache(TEST_CACHE)
    F.check_test_cache(df)
    items, cols = F.clip_table(df)
    clean = cols["condition"] == "clean"
    assert int(clean.sum()) == 1218 and int((~clean).sum()) == 926  # outputs/a2/eval_test.txt COVERAGE
    assert len(set(map(str, items.speaker))) == 17
