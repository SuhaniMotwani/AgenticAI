"""Train the VAANI-Safe model (P4.7). TRAINING ONLY. A HUMAN runs it.

Usage (from the repo root, after scripts/make_splits.py, scripts/apply_labels.py and
scripts/compute_population_stats.py):
    .venv\\Scripts\\python scripts\\train.py --tiny                          # CPU smoke test first
    .venv\\Scripts\\python scripts\\train.py --run-name full_s42             # a real run (train.yaml device)
    .venv\\Scripts\\python scripts\\train.py --resume full_s42               # continue after a cut session
    .venv\\Scripts\\python scripts\\train.py --run-name no_adv --no-adversaries
    .venv\\Scripts\\python scripts\\train.py --run-name b_only --branch b

Flags: --run-name NAME | --resume NAME | --tiny | --amp | --config-dir DIR |
       --no-adversaries | --no-contrastive | --no-baselining | --branch {both,a,b}

Reads configs/*.yaml, data/processed/metadata_labelled.csv, ONLY the train and val split files,
the population statistics and the raw audio. The test split is never opened. Writes checkpoints,
validation predictions and the metrics log only under the git-ignored folders named in
configs/train.yaml (checkpoint.dir, logging.metrics_json). Details: src/vaani/training/train.py.

Exit codes: 0 done; 1 the run failed (last good checkpoint kept); 2 a setting is null or invalid,
or an input is missing (the message names it); 130 interrupted (Ctrl+C; resume with --resume NAME).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vaani.training.train import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(root=ROOT))
