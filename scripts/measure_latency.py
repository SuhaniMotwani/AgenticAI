"""Measure streaming latency on THIS machine (metric M7). A HUMAN runs it on the demo laptop.

Example (Windows, from the repo root):
    .venv\\Scripts\\python scripts\\measure_latency.py --audio <speech clip >= 10 s> ^
        --model torch --wavlm-branch models\\wavlm_branch.pt --fusion-weights models\\fusion.pt ^
        --out results\\tables\\latency.json

Everything else comes from configs/ (model, data, safety, streaming, eval, states_mapping);
the engine refuses to start while a required value is null. See src/vaani/eval/latency.py
for exactly what is timed and how the statistics are computed. The audio file is only
read; its path is not stored (only its duration and sample rate). Nothing but the JSON
result is written.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import soundfile  # noqa: E402
import yaml  # noqa: E402

from vaani.eval.latency import (  # noqa: E402
    MIN_AUDIO_S,
    LatencyConfig,
    LatencyResultError,
    build_result,
    check_output_path,
    collect_updates,
    describe_model,
    runtime_info,
    write_result,
)
from vaani.streaming.engine import engine_from_configs  # noqa: E402
from vaani.streaming.sources import split_channels  # noqa: E402

RESULTS_DIR = ROOT / "results"
CONFIG_FILES = ("model", "data", "safety", "streaming", "eval", "states_mapping")


def load_configs(configs_dir: Path) -> dict[str, dict[str, Any]]:
    """Parse the yaml files the harness needs."""
    return {n: yaml.safe_load((configs_dir / f"{n}.yaml").read_text(encoding="utf-8")) or {} for n in CONFIG_FILES}


def load_torch_model(cfgs: dict[str, dict[str, Any]], wavlm_branch: Path, fusion_weights: Path) -> Any:
    """WavLM branch (saved with save_used_layers) + fusion state dict -> TorchFusionAdapter."""
    import torch

    from vaani.models.fusion import FusionConfig, FusionModel
    from vaani.models.wavlm_branch import WavLMBranch
    from vaani.streaming.torch_adapter import TorchFusionAdapter

    states = cfgs["states_mapping"].get("target_states")
    if not states:
        raise LatencyResultError("states_mapping.yaml: target_states must be set (currently null)")
    branch = WavLMBranch.load_used_layers(wavlm_branch)
    fusion = FusionModel(FusionConfig.from_model_yaml(cfgs["model"]))
    fusion.load_state_dict(torch.load(fusion_weights, map_location="cpu", weights_only=True), strict=True)
    return TorchFusionAdapter(branch, fusion, list(states))


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True, type=Path, help="speech clip, at least 10 s (looped as needed)")
    ap.add_argument("--out", required=True, type=Path, help="output .json under results/")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    ap.add_argument("--model", required=True, choices=("torch", "onnx"), help="model adapter (onnx: not built yet)")
    ap.add_argument("--wavlm-branch", type=Path, help="torch: file written by WavLMBranch.save_used_layers")
    ap.add_argument("--fusion-weights", type=Path, help="torch: FusionModel state_dict file")
    ap.add_argument("--configs-dir", type=Path, default=ROOT / "configs")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        check_output_path(args.out, RESULTS_DIR, args.overwrite)  # refuse early, before heavy work
        cfgs = load_configs(args.configs_dir)
        cfg = LatencyConfig.from_eval_yaml(cfgs["eval"])
        if args.model == "onnx":
            from vaani.streaming.scoring import OnnxScoringModel

            model: Any = OnnxScoringModel()  # raises NotImplementedError (P5.2 not built)
            weight_files: list[Path] = []
        else:
            if args.wavlm_branch is None or args.fusion_weights is None:
                raise LatencyResultError("--model torch needs --wavlm-branch and --fusion-weights")
            if cfg.torch_num_threads is not None:
                import torch

                torch.set_num_threads(cfg.torch_num_threads)
            model = load_torch_model(cfgs, args.wavlm_branch, args.fusion_weights)
            weight_files = [args.wavlm_branch, args.fusion_weights]
        engine = engine_from_configs(cfgs["model"], cfgs["data"], cfgs["safety"], cfgs["streaming"], model)

        data, sr = soundfile.read(str(args.audio), dtype="float32", always_2d=True)
        if sr != engine.config.sample_rate_hz:
            raise LatencyResultError(f"audio is {sr} Hz; configured {engine.config.sample_rate_hz} Hz (no resampling)")
        duration = data.shape[0] / sr
        if duration < MIN_AUDIO_S:
            raise LatencyResultError(f"audio is {duration:.1f} s; need at least {MIN_AUDIO_S:.0f} s of speech")
        borrower, agent = split_channels(data, (cfgs["streaming"].get("channels") or {}).get("borrower_channel"))

        run = collect_updates(engine, borrower, agent, cfg.warmup_updates, cfg.measured_updates)
        result = build_result(
            run, cfg, model=describe_model(model, weight_files), audio_duration_s=duration, sample_rate_hz=sr,
            window_s=engine.config.window_s, hop_s=engine.config.hop_s, runtime=runtime_info(model),
        )
        print(json.dumps({k: result[k] for k in ("all_updates", "voiced_updates", "target_met", "counts")}, indent=2))
        path = write_result(result, args.out, RESULTS_DIR, args.overwrite)
    except (LatencyResultError, ValueError, NotImplementedError, OSError) as exc:
        print(f"measure_latency: refused: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
