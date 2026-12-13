"""Run the VAANI-Safe local demo server (127.0.0.1 only). Details and the update schema: docs/DEMO.md.

Examples (Windows, from the repo root):
    .venv\\Scripts\\python scripts\\run_demo.py --source fixture              (SAMPLE DATA, no model)
    .venv\\Scripts\\python scripts\\run_demo.py --source engine --audio <call.wav> ^
        --checkpoint models\\checkpoints\\<run>\\seed_42 --record demo1.jsonl
    .venv\\Scripts\\python scripts\\run_demo.py --source replay --session logs\\demo_sessions\\demo1.jsonl
Then open http://127.0.0.1:8765/ in a browser.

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
