"""UI2b: the no-flag start checks that WavLM is in the local Hugging Face cache (default_start.py).

No model is loaded and nothing touches the network: the cache lookup is a fake, or the real
``huggingface_hub.try_to_load_from_cache`` pointed (through HF_HUB_CACHE) at a FAKE cache folder in a
temporary directory holding a few bytes. Checkpoint and statistics files are fakes too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from vaani.demo import default_start as D
from vaani.demo import server as S

ROOT = Path(__file__).resolve().parents[1]
REPO = "microsoft/wavlm-base-plus"
STATS_REL = "data/processed/population_stats_train.json"
EXPECTED = ("WavLM is not cached. With internet on, run once: .venv\\Scripts\\python -c \"from transformers import "
            "WavLMModel; WavLMModel.from_pretrained('microsoft/wavlm-base-plus')\" then restart.")


def _root(tmp_path: Path, *, ckpt: bool = True) -> Path:
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "model.yaml").write_text(yaml.safe_dump(
        {"wavlm": {"checkpoint": REPO}, "baselining": {"population_stats_path": STATS_REL}}), encoding="utf-8")
    if ckpt:
        (root / "models" / "release").mkdir(parents=True)
        (root / "models" / "release" / "best.pt").write_bytes(b"fake")
    (root / STATS_REL).parent.mkdir(parents=True)
    (root / STATS_REL).write_text("{}", encoding="utf-8")
    return root


class FakeCache:
    """A cache lookup that knows the given file names (each a real small temp file) and records calls."""

    def __init__(self, folder: Path, names: tuple[str, ...]) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self.files = {}
        for n in names:
            p = folder / n
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")
            self.files[n] = str(p)

    def __call__(self, repo: str, name: str, cache_dir: Any) -> Any:
        self.calls.append((repo, name, cache_dir))
        return self.files.get(name) if repo == REPO else None


def test_cached_resolves_to_the_engine(tmp_path: Path) -> None:
    root = _root(tmp_path)
    fake = FakeCache(tmp_path / "cache", ("config.json", "pytorch_model.bin"))
    args = S.parse_args([])
    d = D.apply_default_start(args, root, cache_lookup=fake)
    assert d is not None and d.source == "engine" and d.missing is None
    assert args.source == "engine" and args.browser_input and args.safety_probe and args.record is None
    assert {(r, n) for r, n, _ in fake.calls} >= {(REPO, "config.json"), (REPO, "pytorch_model.bin")}


def test_safetensors_weights_count_as_cached(tmp_path: Path) -> None:
    fake = FakeCache(tmp_path / "cache", ("config.json", "model.safetensors"))
    assert D.resolve_default_start(S.parse_args([]), _root(tmp_path), cache_lookup=fake).source == "engine"


@pytest.mark.parametrize("names", [(), ("config.json",), ("pytorch_model.bin",)])
def test_uncached_resolves_to_the_fixture_with_the_caching_command(names: tuple[str, ...], tmp_path: Path) -> None:
    root = _root(tmp_path)
    args = S.parse_args([])
    d = D.apply_default_start(args, root, cache_lookup=FakeCache(tmp_path / "cache", names))
    assert d is not None and d.source == "fixture" and d.page_raw is True
    assert d.missing == EXPECTED and D.wavlm_missing_line() == EXPECTED
    assert d.page_line() == D.PAGE_PREFIX + EXPECTED and d.page_line().startswith("SAMPLE DATA, not live: ")
    assert EXPECTED in d.terminal_line(root) and "SAMPLE DATA fixture instead (not live)" in d.terminal_line(root)
    assert vars(args) == vars(S.parse_args(["--source", "fixture"])), "exactly as --source fixture today"


@pytest.mark.parametrize("answer", [None, object(), 3, "does/not/exist.json"])
def test_a_lookup_that_finds_no_file_is_not_cached(answer: Any, tmp_path: Path) -> None:
    look = lambda repo, name, cache_dir: answer  # noqa: E731
    assert D.wavlm_cached(REPO, look) is False


def test_a_failing_lookup_is_not_cached(tmp_path: Path) -> None:
    def boom(repo: str, name: str, cache_dir: Any) -> Any:
        raise OSError("unreadable cache")

    d = D.resolve_default_start(S.parse_args([]), _root(tmp_path), cache_lookup=boom)
    assert d.source == "fixture" and d.missing == EXPECTED


def test_cache_is_not_consulted_when_the_checkpoint_is_missing(tmp_path: Path) -> None:
    fake = FakeCache(tmp_path / "cache", ("config.json", "pytorch_model.bin"))
    d = D.resolve_default_start(S.parse_args([]), _root(tmp_path, ckpt=False), cache_lookup=fake)
    assert d.source == "fixture" and "checkpoint not found" in d.missing and not d.page_raw and fake.calls == []


def test_hf_hub_cache_then_hf_home_are_respected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    assert D.hf_cache_dir() is None
    monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))
    assert D.hf_cache_dir() == str(tmp_path / "home" / "hub")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub_cache"))
    assert D.hf_cache_dir() == str(tmp_path / "hub_cache")
    fake = FakeCache(tmp_path / "cache", ("config.json", "pytorch_model.bin"))
    D.wavlm_cached(REPO, fake)
    assert {c for _, _, c in fake.calls} == {str(tmp_path / "hub_cache")}


def test_real_lookup_on_a_fake_cache_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("huggingface_hub")
    cache = tmp_path / "hub"
    cache.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    assert D.wavlm_cached(REPO) is False  # empty cache: not cached (a local lookup only)
    model = cache / "models--microsoft--wavlm-base-plus"
    snap = model / "snapshots" / "0123456789abcdef0123456789abcdef01234567"
    snap.mkdir(parents=True)
    (model / "refs").mkdir()
    (model / "refs" / "main").write_text(snap.name, encoding="utf-8")
    (snap / "config.json").write_text("{}", encoding="utf-8")
    assert D.wavlm_cached(REPO) is False  # config only, no weights
    (snap / "pytorch_model.bin").write_bytes(b"fake")
    assert D.wavlm_cached(REPO) is True


def test_repo_id_comes_from_the_config_read_only() -> None:
    cfg = ROOT / "configs" / "model.yaml"
    before = cfg.read_bytes()
    assert D.wavlm_repo(ROOT) == REPO
    assert cfg.read_bytes() == before
    assert D.wavlm_repo(ROOT / "no_such_root") == D.WAVLM_DEFAULT


def test_the_page_shows_the_command_as_written() -> None:
    # the generic page filter would hide the .venv\Scripts path, so the server shows this line unfiltered
    assert "(path hidden)" in S.page_message(EXPECTED, [])
    src = (ROOT / "src" / "vaani" / "demo" / "server.py").read_text(encoding="utf-8")
    assert "line if default.page_raw else page_message(line, [args.configs_dir, root])" in src
