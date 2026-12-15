"""Fairness report from CACHED TEST predictions (task A3). Offline tool; numpy only for the numbers.

Used by scripts/fairness.py. It reads ONLY the per-clip prediction cache that
``scripts/evaluate.py --partition test --final`` wrote (outputs/a2/predictions_test.csv.gz): no
model is loaded, no audio is read and the TEST split is never scored again. This module imports
nothing training-only (no adversaries, probes, losses, labels, data loaders, pipeline,
feature_provider, train) and no ASR. Group attributes are used for REPORTING only.

Definitions
-----------
- Items are CLIPS of the main model (run1b), as in scripts/evaluate.py: state = argmax of the mean
  state probabilities, distress = maximum raw window distress probability.
- Groups: gender, corpus and age band on CLEAN clips; codec condition = clean vs telephony
  (each condition on its own usable clips).
- Metrics per group: state UAR over the four trained states; distress recall and false-alarm rate
  at ONE fixed threshold (chosen on clean VALIDATION, never on test); speakers and clips.
- A group with fewer than :data:`MIN_SPEAKERS` speakers gets "insufficient data" instead of metrics,
  and so does every gap that involves it.
- CIs: the speaker-level percentile bootstrap of :func:`vaani.eval.evaluation.speaker_bootstrap`
  (same method, resamples and seed as the evaluation report). A gap (first group minus second) is
  bootstrapped over the speakers of BOTH groups together, so the two groups' values in a resample
  come from the same draw; a resample in which a group is empty is skipped for that value.
- A gap is described only by its value, its CI and whether the CI includes 0. This tool never calls
  a difference fair or unfair.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from vaani.eval import evaluation as E

MAIN_MODEL = "main (run1b)"
THRESHOLD = 0.5804  # main model's distress threshold, clean VALIDATION at 5% FA (outputs/a2/eval_test.txt, Table 3)
MIN_SPEAKERS = 5
INSUFFICIENT = "insufficient data"
METRICS: tuple[str, ...] = ("uar", "recall", "fa")
CONDITIONS: tuple[str, ...] = ("clean", "telephony")
FORMAT = "vaani-fairness-v1"


class FairnessError(E.EvalError):
    """Refused: a cache that is not a TEST prediction cache, or rows that cannot be grouped."""


@dataclass(frozen=True)
class Family:
    """One grouping: a cached column, the condition it is read in (None = both) and its gaps."""

    name: str
    column: str
    condition: str | None
    groups: tuple[tuple[str, str], ...]  # (cached value, label), in report order
    gaps: tuple[tuple[str, str], ...]  # (a, b): gap = a - b, cached values


FAMILIES: tuple[Family, ...] = (
    Family("gender", "gender", "clean", (("female", "female"), ("male", "male")), (("female", "male"),)),
    Family("corpus", "corpus", "clean", (("crema_d", "CREMA-D"), ("ravdess", "RAVDESS")), (("ravdess", "crema_d"),)),
    Family("codec condition", "condition", None, (("clean", "clean"), ("telephony", "telephony")),
           (("telephony", "clean"),)),
    Family("age band", "age_band", "clean",
           (("<30", "<30"), ("30-49", "30-49"), (">=50", ">=50"), ("missing", "missing (no age in metadata)")),
           (("30-49", "<30"), (">=50", "<30"), (">=50", "30-49"))),
)


# ============================================================================ input
def check_test_cache(df: "pd.DataFrame") -> None:
    """Refuse anything but a TEST prediction cache (a validation cache has no place in this report)."""
    parts = set(map(str, df["partition"].unique()))
    if parts != {"test"}:
        raise FairnessError(f"not a TEST prediction cache (partitions {sorted(parts)}); "
                            "run scripts/evaluate.py --partition test --final once to write it")


def concat_items(parts: Sequence[E.Items]) -> E.Items:
    """Several Items with the same state heads -> one Items (rows in the given order)."""
    names = parts[0].state_names
    if any(p.state_names != names for p in parts):
        raise FairnessError("cached rows disagree on the state heads")
    return E.Items(*(names if f == "state_names" else np.concatenate([getattr(p, f) for p in parts])
                     for f in E.Items.__dataclass_fields__))


def clip_table(df: "pd.DataFrame", model: str = MAIN_MODEL) -> tuple[E.Items, dict[str, np.ndarray]]:
    """The model's CLIP rows in both conditions -> (Items, group columns aligned with them)."""
    items, cols = [], {c: [] for c in ("condition", "gender", "corpus", "age_band")}
    for cond in CONDITIONS:
        it, rows = E.items_from_cache(df, model=model, condition=cond, level="clip")
        items.append(it)
        for c in cols:
            cols[c].append(rows[c].fillna("missing").astype(str).to_numpy(dtype=object))
    return concat_items(items), {c: np.concatenate(v) for c, v in cols.items()}


# ============================================================================ metrics
def group_stat(items: E.Items, threshold: float) -> Callable[[np.ndarray], dict[str, float]]:
    """State UAR and distress recall / false-alarm rate at ONE fixed threshold (evaluation.py metrics)."""
    st = E.state_stat(items)
    ds = E.distress_stat(items.distress, items.true_distress, threshold)

    def stat(idx: np.ndarray) -> dict[str, float]:
        s, d = st(idx), ds(idx)
        return {"uar": s["uar"], "recall": d["recall"], "fa": d["fa"]}
    return stat


def counts(items: E.Items) -> dict[str, int]:
    mask, _, _ = E.state_targets(items)
    td = items.true_distress
    defined = np.isfinite(td)
    return {"speakers": len(set(map(str, items.speaker))), "clips": int(len(items.speaker)),
            "state_clips": int(mask.sum()), "distress_clips": int(defined.sum()),
            "distress_positive": int((td[defined] == 1).sum())}


def interval_dict(iv: E.Interval) -> dict[str, float | int | None]:
    f = lambda v: float(v) if math.isfinite(v) else None  # noqa: E731
    return {"point": f(iv.point), "low": f(iv.low), "high": f(iv.high), "n_valid": int(iv.n_valid)}


def includes_zero(iv: E.Interval) -> bool | None:
    """True / False when the CI is defined, None otherwise."""
    if not (math.isfinite(iv.low) and math.isfinite(iv.high)):
        return None
    return bool(iv.low <= 0.0 <= iv.high)


def evaluate_group(items: E.Items, threshold: float, *, n_boot: int = E.N_BOOT, seed: int = E.BOOT_SEED,
                   min_speakers: int = MIN_SPEAKERS) -> dict[str, Any]:
    """Counts always; metrics with speaker-bootstrap CIs only when the group has enough speakers."""
    c = counts(items)
    out: dict[str, Any] = {**c, "sufficient": c["speakers"] >= min_speakers}
    if not out["sufficient"] or c["clips"] == 0:
        out["sufficient"] = False
        out["metrics"] = None
        return out
    res = E.speaker_bootstrap(group_stat(items, threshold), items.speaker, n_boot=n_boot, seed=seed)
    out["metrics"] = {k: interval_dict(res[k]) for k in METRICS}
    return out


def gap_stat(items: E.Items, in_a: np.ndarray, threshold: float) -> Callable[[np.ndarray], dict[str, float]]:
    """Metrics of group a, group b (= not a) and a - b on the same resampled indices."""
    base = group_stat(items, threshold)

    def stat(idx: np.ndarray) -> dict[str, float]:
        va, vb = base(idx[in_a[idx]]), base(idx[~in_a[idx]])
        res: dict[str, float] = {}
        for k in METRICS:
            res[f"{k}_a"], res[f"{k}_b"], res[f"{k}_gap"] = va[k], vb[k], va[k] - vb[k]
        return res
    return stat


def evaluate_gap(items: E.Items, in_a: np.ndarray, in_b: np.ndarray, threshold: float, *, n_boot: int = E.N_BOOT,
                 seed: int = E.BOOT_SEED, min_speakers: int = MIN_SPEAKERS) -> dict[str, Any]:
    """Gap a - b with a CI from ONE speaker bootstrap over both groups; insufficient if either is small."""
    na = len(set(map(str, items.speaker[in_a])))
    nb = len(set(map(str, items.speaker[in_b])))
    out: dict[str, Any] = {"speakers_a": na, "speakers_b": nb, "sufficient": min(na, nb) >= min_speakers}
    if not out["sufficient"]:
        out["metrics"] = None
        return out
    sel = np.flatnonzero(in_a | in_b)
    sub = items.subset(sel)
    res = E.speaker_bootstrap(gap_stat(sub, in_a[sel], threshold), sub.speaker, n_boot=n_boot, seed=seed)
    out["metrics"] = {k: {**interval_dict(res[f"{k}_gap"]), "ci_includes_zero": includes_zero(res[f"{k}_gap"])}
                      for k in METRICS}
    return out


# ============================================================================ report
def fairness_report(df: "pd.DataFrame", *, threshold: float = THRESHOLD, model: str = MAIN_MODEL,
                    n_boot: int = E.N_BOOT, seed: int = E.BOOT_SEED, min_speakers: int = MIN_SPEAKERS,
                    families: Sequence[Family] = FAMILIES) -> dict[str, Any]:
    """All groups and gaps of ``families`` for ``model`` (JSON-ready; no speaker or clip ids)."""
    check_test_cache(df)
    items, cols = clip_table(df, model)
    kw = {"n_boot": n_boot, "seed": seed, "min_speakers": min_speakers}
    groups, gaps = [], []
    for fam in families:
        scope = np.ones(len(items.speaker), dtype=bool) if fam.condition is None else cols["condition"] == fam.condition
        col = cols[fam.column]
        labels = dict(fam.groups)
        seen = [v for v, _ in fam.groups] + sorted(set(col[scope].tolist()) - set(labels))  # unexpected values too
        for v in seen:
            m = scope & (col == v)
            if not m.any():
                continue
            groups.append({"family": fam.name, "group": labels.get(v, v), "condition": fam.condition or "both",
                           **evaluate_group(items.subset(np.flatnonzero(m)), threshold, **kw)})
        for a, b in fam.gaps:
            ma, mb = scope & (col == a), scope & (col == b)
            if not (ma.any() and mb.any()):
                continue
            gaps.append({"family": fam.name, "gap": f"{labels.get(a, a)} minus {labels.get(b, b)}",
                         "condition": fam.condition or "both", **evaluate_gap(items, ma, mb, threshold, **kw)})
    return {"format": FORMAT, "model": model, "threshold": threshold, "n_boot": n_boot, "seed": seed,
            "min_speakers": min_speakers, "groups": groups, "gaps": gaps,
            "largest_recall_gap": largest_recall_gap(gaps)}


def largest_recall_gap(gaps: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The gap with the largest absolute distress-recall point value among gaps with enough data."""
    ok = [g for g in gaps if g.get("metrics") and g["metrics"]["recall"]["point"] is not None]
    if not ok:
        return None
    g = max(ok, key=lambda x: abs(x["metrics"]["recall"]["point"]))
    return {"family": g["family"], "gap": g["gap"], "condition": g["condition"], "recall": g["metrics"]["recall"]}


def fmt_interval(d: Mapping[str, Any] | None, nd: int = 3) -> str:
    if not d or d.get("point") is None:
        return "n/a"
    ci = "n/a" if d.get("low") is None else f"{d['low']:.{nd}f} to {d['high']:.{nd}f}"
    return f"{d['point']:.{nd}f} [{ci}]"


def fmt_zero(d: Mapping[str, Any]) -> str:
    z = d.get("ci_includes_zero")
    return "n/a" if z is None else ("yes" if z else "no")


def markdown_lines(report: Mapping[str, Any], source: str) -> list[str]:
    """The Markdown tables (groups, gaps, largest distress-recall gap). No speaker or clip ids."""
    t = report["threshold"]
    L = [f"PROVISIONAL: acted speech, few speakers, clip level. Source: `{source}` (TEST predictions cached by "
         "scripts/evaluate.py, run once); no model loaded, no audio read, TEST not scored again. "
         f"Model: {report['model']}. Distress labels are a PROXY; ONE threshold {t:.4f} chosen on clean VALIDATION, "
         f"applied unchanged. 95% speaker-bootstrap CIs ({report['n_boot']} resamples, seed {report['seed']}). "
         f"Groups with fewer than {report['min_speakers']} speakers: \"{INSUFFICIENT}\".",
         "",
         "| Group | Condition | Speakers | Clips (state-labelled / distress-labelled) | State UAR (4 states) "
         "| Distress recall | False-alarm rate |",
         "|---|---|---|---|---|---|---|"]
    for g in report["groups"]:
        n = f"{g['clips']} ({g['state_clips']} / {g['distress_clips']})"
        if g["metrics"] is None:
            vals = [INSUFFICIENT] * 3
        else:
            vals = [fmt_interval(g["metrics"][k]) for k in METRICS]
        L.append(f"| {g['family']}: {g['group']} | {g['condition']} | {g['speakers']} | {n} | " + " | ".join(vals) + " |")
    L += ["",
          "Gaps: first group minus second, 95% CI from one speaker bootstrap over both groups; "
          "\"CI includes 0\" is stated, nothing else is concluded. Codec condition: each condition on its own "
          "usable clips (the same 17 speakers), so its resamples are paired by speaker.",
          "",
          "| Gap | Condition | UAR gap | CI includes 0 | Recall gap | CI includes 0 | FA gap | CI includes 0 |",
          "|---|---|---|---|---|---|---|---|"]
    for g in report["gaps"]:
        if g["metrics"] is None:
            cells = [INSUFFICIENT, "-"] * 3
        else:
            cells = [x for k in METRICS for x in (fmt_interval(g["metrics"][k]), fmt_zero(g["metrics"][k]))]
        L.append(f"| {g['family']}: {g['gap']} | {g['condition']} | " + " | ".join(cells) + " |")
    lg = report["largest_recall_gap"]
    L.append("")
    if lg is None:
        L.append("Largest gap in distress recall: none with enough data.")
    else:
        z = lg["recall"].get("ci_includes_zero")
        zs = "n/a" if z is None else ("includes 0" if z else "does not include 0")
        L.append(f"Largest gap in distress recall (missed distress is the dangerous error): {lg['family']}, "
                 f"{lg['gap']} ({lg['condition']}): {fmt_interval(lg['recall'])}; the CI {zs}.")
    return L


__all__: list[str] = [
    "FAMILIES", "Family", "FairnessError", "INSUFFICIENT", "MAIN_MODEL", "MIN_SPEAKERS", "THRESHOLD",
    "check_test_cache", "clip_table", "concat_items", "counts", "evaluate_gap", "evaluate_group", "fairness_report",
    "gap_stat", "group_stat", "includes_zero", "largest_recall_gap", "markdown_lines",
]
