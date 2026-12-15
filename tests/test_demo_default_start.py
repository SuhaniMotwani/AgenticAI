"""UI2: ``run_demo.py`` with no ``--source`` (vaani/demo/default_start.py). Argument resolution only:
no model, no WavLM, no server. Every checkpoint and statistics file here is a FAKE in a temporary
folder (``best.pt`` holds a few bytes; nothing is loaded); the repo's configs/ is only read.

Also: an explicit --source is left exactly as parsed, the default never records, the fixture
fallback's line reaches /status only when set, and the page lands on the live-checking page when
the URL has no hash (Node, skipped when node is not on PATH).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from vaani.demo import adapter as A
from vaani.demo import default_start as D
from vaani.demo import server as S

from test_demo_default_start_wavlm import FakeCache  # UI2c: the same fake cache lookup (tests/ is on sys.path)

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "demo" / "web"
STATS_REL = "data/processed/population_stats_train.json"
NODE = shutil.which("node")


@pytest.fixture(autouse=True)
def _hermetic_wavlm_cache(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """UI2c: WavLM always 'cached' through a fake lookup on temp files, and the real HF_HOME / HF_HUB_CACHE
    are not read, so these tests do not depend on this machine's Hugging Face cache (UI2b adds the check)."""
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    fake = FakeCache(tmp_path_factory.mktemp("fake_hf_cache"), ("config.json", "pytorch_model.bin"))
    monkeypatch.setattr(D, "_hf_lookup", fake)


def _root(tmp_path: Path, *, ckpt: str | None = "models/release", stats: bool = True,
          stats_key: str | None = STATS_REL) -> Path:
    """A fake repo root: configs/model.yaml naming the statistics file, and optionally a fake
    checkpoint folder (best.pt) and a fake statistics file."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "model.yaml").write_text(
        yaml.safe_dump({"baselining": {"population_stats_path": stats_key}}), encoding="utf-8")
    if ckpt is not None:
        (tmp_path / ckpt).mkdir(parents=True)
        (tmp_path / ckpt / "best.pt").write_bytes(b"fake")
    if stats:
        (tmp_path / STATS_REL).parent.mkdir(parents=True)
        (tmp_path / STATS_REL).write_text("{}", encoding="utf-8")
    return tmp_path


def test_both_found_resolves_to_engine_browser_input_population_probe_and_no_record(tmp_path: Path) -> None:
    root = _root(tmp_path)
    args = S.parse_args([])
    assert args.source is None
    d = D.apply_default_start(args, root)
    assert d is not None and d.source == "engine" and d.missing is None and d.page_line() is None
    assert args.source == "engine" and args.checkpoint == root / "models" / "release"
    assert args.browser_input is True and args.model_input == A.MODEL_INPUT_POPULATION
    assert args.safety_probe is True and args.record is None and args.live is False
    assert "models/release" in d.terminal_line(root) and str(root) not in d.terminal_line(root)


def test_checkpoint_search_order(tmp_path: Path) -> None:
    root = _root(tmp_path, ckpt="models/checkpoints/run1b/seed_42")
    d = D.resolve_default_start(S.parse_args([]), root)
    assert d.source == "engine" and d.checkpoint == root / "models" / "checkpoints" / "run1b" / "seed_42"
    (root / "models" / "release").mkdir(parents=True)
    (root / "models" / "release" / "best.pt").write_bytes(b"fake")
    assert D.resolve_default_start(S.parse_args([]), root).checkpoint == root / "models" / "release"
    own = root / "my_ckpt"
    own.mkdir()
    (own / "best.pt").write_bytes(b"fake")
    assert D.resolve_default_start(S.parse_args(["--checkpoint", str(own)]), root).checkpoint == own
    # a --checkpoint that is not usable is named, never silently replaced by another folder
    d = D.resolve_default_start(S.parse_args(["--checkpoint", str(root / "nope")]), root)
    assert d.source == "fixture" and "nope" in d.missing and "--checkpoint" in d.missing


def test_missing_checkpoint_resolves_to_the_fixture_and_names_the_checkpoint_folder(tmp_path: Path) -> None:
    root = _root(tmp_path, ckpt=None)
    args = S.parse_args([])
    d = D.apply_default_start(args, root)
    assert d is not None and d.source == "fixture"
    assert "checkpoint not found" in d.missing and "models/release/" in d.missing and "best.pt" in d.missing
    assert "models/checkpoints/run1b/seed_42/" in d.missing and "population" not in d.missing
    assert d.page_line() == D.PAGE_PREFIX + d.missing and "SAMPLE DATA fixture instead (not live)" in d.terminal_line(root)
    assert vars(args) == vars(S.parse_args(["--source", "fixture"])), "exactly as --source fixture today"


def test_missing_statistics_resolves_to_the_fixture_and_names_the_statistics_file(tmp_path: Path) -> None:
    root = _root(tmp_path, stats=False)
    args = S.parse_args([])
    d = D.apply_default_start(args, root)
    assert d is not None and d.source == "fixture" and d.checkpoint == root / "models" / "release"
    assert "population statistics not found" in d.missing and STATS_REL in d.missing
    assert "checkpoint not found" not in d.missing and str(root) not in d.missing
    assert vars(args) == vars(S.parse_args(["--source", "fixture"]))


def test_unset_statistics_path_in_the_config_is_named(tmp_path: Path) -> None:
    root = _root(tmp_path, stats_key=None)
    d = D.resolve_default_start(S.parse_args([]), root)
    assert d.source == "fixture" and D.STATS_KEY in d.missing


def test_both_missing_names_both(tmp_path: Path) -> None:
    root = _root(tmp_path, ckpt=None, stats=False)
    d = D.resolve_default_start(S.parse_args([]), root)
    assert d.source == "fixture" and "models/release/" in d.missing and STATS_REL in d.missing


def test_the_repo_config_names_the_statistics_file_and_is_only_read() -> None:
    cfg = ROOT / "configs" / "model.yaml"
    before = cfg.read_bytes()
    path, why = D.stats_path(ROOT)
    assert why is None and path == ROOT / STATS_REL
    assert cfg.read_bytes() == before


@pytest.mark.parametrize("argv", [
    ["--source", "replay", "--session", "x.jsonl"],
    ["--source", "fixture"],
    ["--source", "engine", "--audio", "a.wav", "--checkpoint", "models/checkpoints/run1b/seed_42"],
    ["--source", "replay", "--session", "x.jsonl", "--autostart", "--port", "8799"],
])
def test_an_explicit_source_is_left_exactly_as_parsed(argv: list[str], tmp_path: Path) -> None:
    root = _root(tmp_path)  # even with a usable checkpoint and statistics file
    args = S.parse_args(argv)
    before = dict(vars(args))
    assert D.apply_default_start(args, root) is None
    assert vars(args) == before


@pytest.mark.parametrize("found", [(True, True), (False, True), (True, False), (False, False)])
def test_the_default_never_records(found: tuple[bool, bool], tmp_path: Path) -> None:
    root = _root(tmp_path, ckpt="models/release" if found[0] else None, stats=found[1])
    args = S.parse_args([])
    D.apply_default_start(args, root)
    assert args.record is None


def test_start_note_reaches_status_only_when_set() -> None:
    sm = yaml.safe_load((ROOT / "configs" / "states_mapping.yaml").read_text(encoding="utf-8"))
    sess = S.fixture_session(sm, pair=False, realtime=False, seed=0, seconds=6.0)
    assert "start_note" not in sess.status(), "every existing start sends the same status as before"
    sess.info.start_note = D.PAGE_PREFIX + "checkpoint not found: put best.pt in models/release/"
    st = sess.status()
    assert st["start_note"].startswith("SAMPLE DATA, not live: ") and st["banner"] == A.SAMPLE_BANNER and not st["live"]


def test_help_describes_the_no_flag_start(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        S.parse_args(["--help"])
    out = " ".join(capsys.readouterr().out.split())
    for must in ("models/release/", "models/checkpoints/run1b/seed_42/", "baselining.population_stats_path",
                 "never --record", "microsoft/wavlm-base-plus", "http://127.0.0.1:8765/"):
        assert must in out, must


def test_page_has_the_start_note_line_on_the_live_checking_page() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    live = html[html.index('id="live-call"'):html.index('id="voice-map"')]
    assert '<p id="start-note" class="start-note" role="status" hidden></p>' in live
    assert 'id="live-input"' in live and 'id="mic-start"' in live and 'id="wav-file"' in live
    app = (WEB / "app.js").read_text(encoding="utf-8")
    assert "renderStartNote(meta);" in app and "meta.start_note" in app
    pager = (WEB / "js" / "pager.js").read_text(encoding="utf-8")
    assert 'export const LANDING_ID = "live-input";' in pager
    assert "show(startIndex(win.location.hash, ids, landing), false);" in pager


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_landing_page_is_the_live_checking_page_when_the_url_has_no_hash(tmp_path: Path) -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    main = re.search(r"<main>(.*?)</main>", html, re.S).group(1)
    ids = re.findall(r"""<section\b[^>]*\bid=["']([\w-]+)["']""", main)
    live = ids.index("live-call")
    script = tmp_path / "check.mjs"
    script.write_text(f"""
const P = await import({json.dumps((WEB / "js" / "pager.js").as_uri())});
const ids = {json.dumps(ids)};
console.log(JSON.stringify([P.startIndex("", ids, {live}), P.startIndex("#", ids, {live}),
  P.startIndex("#page-3", ids, {live}), P.startIndex("#handoff", ids, {live}), P.startIndex("", ids, -1)]));
""", encoding="utf-8")
    r = subprocess.run([NODE, str(script)], capture_output=True, text=True, timeout=60, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [live, live, 2, ids.index("handoff"), 0]
