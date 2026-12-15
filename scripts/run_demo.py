"""Run the VAANI-Safe local demo server (127.0.0.1 only). Details and the update schema: docs/DEMO.md.

Examples (Windows, from the repo root):
    .venv\\Scripts\\python scripts\\run_demo.py           (no flags: live checking when a checkpoint and the
        population statistics are found, else SAMPLE DATA with one line naming the missing file; --help)
    .venv\\Scripts\\python scripts\\run_demo.py --source fixture              (SAMPLE DATA, no model)
    .venv\\Scripts\\python scripts\\run_demo.py --source engine --audio <call.wav> ^
        --checkpoint models\\checkpoints\\<run>\\seed_42 --record demo1.jsonl
    .venv\\Scripts\\python scripts\\run_demo.py --source replay --session logs\\demo_sessions\\demo1.jsonl
    .venv\\Scripts\\python scripts\\run_demo.py --source engine --browser-input ^
        --checkpoint models\\checkpoints\\<run>\\seed_42          (browser microphone / WAV upload; no --record)
Then open http://127.0.0.1:8765/ in a browser (always 127.0.0.1, never localhost).
The engine's model input defaults to "population" here (the server's default); pass
--model-input call_baseline for the engine's own default.

Exit codes: 0 stopped normally; 2 an input or setting is missing or invalid (message printed).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vaani.demo.server import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(root=ROOT))
