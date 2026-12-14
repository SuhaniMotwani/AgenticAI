"""D5b: does the page's 48 kHz -> 16 kHz downsampler change what the engine says?

For N VALIDATION clips (seed 1234, equal numbers per enabled corpus): decode at the native rate,
average to mono (as training), resample to 48 kHz in memory (a browser's usual rate), then make the
16 kHz input twice:
  page:     the page's algorithm (demo/web/js/downsample.js Downsampler, ported below) and its
            16-bit step (toInt16). --filter sinc (default) is the D5b Kaiser-windowed sinc;
            --filter box is the D5 box filter it replaced (exact port: 128-sample render blocks);
  training: scipy.signal.resample_poly, as vaani.data.loaders.load_mono_resampled.
Both are cut to the same length, a whole number of 100 ms chunks (the page sends only whole
chunks), and scored through the real engine path (adapter.new_engine + run_engine_clip, a fresh
engine per clip, population model input, configs read only). Per clip: distress = max raw
distress_prob over scored windows; state = argmax of the mean state probabilities (as A2).

Prints the table only. Nothing is written; audio stays in memory. Uses VALIDATION clips only.
PROVISIONAL: acted speech, short clips, two corpora.

    .venv\\Scripts\\python scripts\\measure_browser_downsampling.py [--n 50] [--filter box|sinc]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SEED = 1234
PAGE_RATE = 48000
OUT_RATE = 16000
CHUNK = 1600
BLOCK = 128  # AudioWorklet render quantum


# ============================================================================ the page's algorithms, ported
def page_box(x: np.ndarray, in_rate: int, out_rate: int = OUT_RATE, block: int = BLOCK) -> np.ndarray:
    """Exact port of downsample.js ``Downsampler`` (box filter) fed in ``block``-sample pushes."""
    ratio = in_rate / out_rate
    acc, count, t, nxt = 0.0, 0, 0, ratio
    out: list[float] = []
    xs = np.asarray(x, dtype=np.float32).astype(np.float64).tolist()
    for b in range(0, len(xs), block):
        for v in xs[b:b + block]:
            acc += v
            count += 1
            t += 1
            if t >= nxt:
                out.append(acc / count)
                acc, count = 0.0, 0
                nxt += ratio
        if t > 1e6:
            nxt -= t
            t = 0
    return np.asarray(out, dtype=np.float32)


def page_int16(y: np.ndarray) -> np.ndarray:
    """Exact port of downsample.js ``toInt16`` (clip, Math.round = floor(v + 0.5)), back to float."""
    v = np.clip(np.asarray(y, dtype=np.float32).astype(np.float64), -1.0, 1.0)
    q = np.floor(np.where(v < 0, v * 32768, v * 32767) + 0.5).astype(np.int16)
    return (q.astype(np.float32) / np.float32(32768.0)).astype(np.float32)


def training_resample(x: np.ndarray, in_rate: int, out_rate: int = OUT_RATE) -> np.ndarray:
    """As loaders.load_mono_resampled: resample_poly with up/down reduced by their gcd."""
    from scipy.signal import resample_poly

    g = math.gcd(int(in_rate), int(out_rate))
    return np.asarray(resample_poly(np.asarray(x, dtype=np.float64), out_rate // g, in_rate // g), dtype=np.float32)


# ============================================================================ clips and scoring
def pick_clips(root: Path, cfgs: dict[str, Any], n: int) -> list[dict[str, Any]]:
    import pandas as pd

    from vaani.training.pipeline import read_split_files

    data = cfgs["data"]
    enabled = [k for k, b in (data.get("datasets") or {}).items() if (b or {}).get("enabled") is True]
    rows, excluded, _ = read_split_files(root / data["paths"]["splits_dir"], enabled, ("val",))
    meta = pd.read_csv(root / "data" / "processed" / "metadata_labelled.csv", dtype=str, keep_default_na=False,
                       usecols=["clip_id", "path", "dataset"])
    val = rows[~rows["clip_id"].isin(excluded)].merge(meta, on="clip_id", how="inner")
    rng = np.random.default_rng(SEED)
    corpora = sorted(val["dataset"].unique())
    per = [n // len(corpora) + (1 if i < n % len(corpora) else 0) for i in range(len(corpora))]
    out = []
    for c, k in zip(corpora, per):
        sub = val[val["dataset"] == c].sort_values("clip_id").reset_index(drop=True)
        for i in sorted(rng.choice(len(sub), size=k, replace=False)):
            out.append(sub.iloc[int(i)].to_dict())
    return out


def score(engine_factory: Any, ctx: Any, x: np.ndarray) -> tuple[float | None, int | None, list[tuple[float, float]]]:
    from vaani.demo import adapter as A

    ups: list[dict[str, Any]] = []
    A.run_engine_clip(engine_factory(), A.file_source(x, None, OUT_RATE), ctx, ups.append, realtime=False)
    wins = [u for u in ups if u["kind"] == "window" and u["scored"] and u["distress_prob"] is not None]
    if not wins:
        return None, None, []
    probs = np.mean([u["state_probs"] for u in wins], axis=0)
    return max(u["distress_prob"] for u in wins), int(np.argmax(probs)), [(u["t_s"], u["distress_prob"]) for u in wins]


def main(argv: list[str] | None = None) -> int:
    import soundfile

    from vaani.demo import adapter as A
    from vaani.training.pipeline import RawAudioProvider

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--checkpoint", default="models/checkpoints/run1b/seed_42")
    ap.add_argument("--filter", choices=("box", "sinc"), default="sinc",
                    help="sinc: the page's filter since D5b (default); box: the D5 filter it replaced")
    args = ap.parse_args(argv)
    cfgs = A.read_configs(ROOT / "configs")
    roots = RawAudioProvider(cfgs["data"], OUT_RATE).roots
    loaded = A.load_checkpoint_model(ROOT / args.checkpoint, cfgs)
    names, covered, uncovered = A.state_coverage(cfgs["states_mapping"])
    ctx = A.ClipContext("a", A.SOURCE_ENGINE, loaded.checkpoint_id, names, covered, uncovered,
                        float(cfgs["model"]["window"]["length_s"]), None)
    factory = lambda: A.new_engine(cfgs, loaded.model, ROOT, model_input=A.MODEL_INPUT_POPULATION)  # noqa: E731
    page = page_box if args.filter == "box" else page_sinc
    clip_d, win_d, changed, unscored, by_corpus = [], [], 0, 0, {}
    clips = pick_clips(ROOT, cfgs, args.n)
    for i, c in enumerate(clips):
        raw, sr = soundfile.read(str(roots[c["dataset"]] / c["path"]), dtype="float32", always_2d=True)
        mono = raw.mean(axis=1, dtype=np.float64)
        x48 = training_resample(mono, int(sr), PAGE_RATE)
        a = page_int16(page(x48, PAGE_RATE))
        b = training_resample(x48, PAGE_RATE)
        n = min(a.size, b.size) // CHUNK * CHUNK
        da, sa, wa = score(factory, ctx, a[:n])
        db, sb, wb = score(factory, ctx, b[:n])
        if da is None or db is None:
            unscored += 1
            continue
        clip_d.append(abs(da - db))
        changed += int(sa != sb)
        by_corpus.setdefault(c["dataset"], []).append(abs(da - db))
        tb = dict(wb)
        win_d += [abs(p - tb[t]) for t, p in wa if t in tb]
        print(f"  clip {i + 1:2d}/{len(clips)} ({c['dataset']}): |d distress| {abs(da - db):.4f}"
              f"{'  state changed' if sa != sb else ''}", flush=True)
    d = np.asarray(clip_d)
    print(f"\nPROVISIONAL (acted speech, short clips, two corpora). VALIDATION clips, seed {SEED}; page filter: "
          f"{args.filter}; population input; per-clip distress = max raw window distress_prob.")
    print("| measure | value |\n|---|---|")
    print(f"| clips scored (both versions) | {d.size} of {len(clips)} ({unscored} with no scored window) |")
    print(f"| mean abs diff, clip distress | {d.mean():.4f} |")
    print(f"| p95 abs diff | {np.percentile(d, 95):.4f} |")
    print(f"| max abs diff | {d.max():.4f} |")
    print(f"| clips whose predicted state changes | {changed} of {d.size} ({100 * changed / d.size:.1f}%) |")
    print(f"| mean abs diff per window ({len(win_d)} windows) | {np.mean(win_d):.4f} |")
    for k, v in sorted(by_corpus.items()):
        print(f"| mean abs diff, {k} ({len(v)} clips) | {np.mean(v):.4f} |")
    return 0


def bessel_i0(x: float) -> float:
    """Port of downsample.js ``besselI0`` (same series, same stop rule)."""
    s, term, q = 1.0, 1.0, x * x / 4
    for k in range(1, 60):
        term *= q / (k * k)
        s += term
        if term < s * 1e-17:
            break
    return s


def sinc_table(in_rate: int, out_rate: int = OUT_RATE, zeros: int = 10, beta: float = 5.0) -> tuple[int, int, np.ndarray]:
    """Port of downsample.js ``sincTable``: (gcd, half, taps of shape (phases, 2 * half))."""
    g = math.gcd(in_rate, out_rate)
    half = math.ceil(zeros * in_rate / out_rate)
    fc = out_rate / 2 / in_rate
    i0b = bessel_i0(beta)
    table = np.zeros((out_rate // g, 2 * half))
    for ph in range(out_rate // g):
        f = ph * g / out_rate
        for j in range(2 * half):
            d = f + half - 1 - j
            r = d / half
            w = 0.0 if abs(r) >= 1 else bessel_i0(beta * math.sqrt(1 - r * r)) / i0b
            v = 2 * fc if d == 0 else math.sin(2 * math.pi * fc * d) / (math.pi * d)
            table[ph, j] = v * w
        table[ph] /= table[ph].sum()
    return g, half, table


def page_sinc(x: np.ndarray, in_rate: int, out_rate: int = OUT_RATE) -> np.ndarray:
    """Port of downsample.js ``Downsampler`` (D5b windowed sinc): the outputs a stream of ``x``
    yields (each waits for ``half`` later inputs), computed at once. Matches the page to about
    1e-7 (summation order and libm ``sin`` may differ in the last bits)."""
    g, half, table = sinc_table(int(in_rate), out_rate)
    xs = np.concatenate([np.zeros(half - 1), np.asarray(x, dtype=np.float32).astype(np.float64)])
    last = len(x) - 1
    k = np.arange(0, (len(x) * out_rate) // in_rate + 2, dtype=np.int64)
    n0, rem = (k * in_rate) // out_rate, (k * in_rate) % out_rate
    keep = n0 + half <= last
    n0, rem = n0[keep], rem[keep]
    idx = (n0 - half + 1 + (half - 1))[:, None] + np.arange(2 * half)[None, :]
    y = np.einsum("ij,ij->i", xs[idx], table[rem // g])
    return y.astype(np.float32)


if __name__ == "__main__":
    sys.exit(main())
