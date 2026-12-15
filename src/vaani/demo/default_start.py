"""UI2: what ``scripts/run_demo.py`` starts when NO ``--source`` is given (the live-checking default).

Demo only, inference side; reads files, never writes any (configs/ is read only here).

- The checkpoint is searched in this order: the ``--checkpoint`` argument if given (it must then hold
  best.pt; it is never silently replaced by another folder), then ``models/release/``, then
  ``models/checkpoints/run1b/seed_42/``. A folder counts when it holds ``best.pt``.
- The engine also needs the population statistics file named in configs/model.yaml
  (``baselining.population_stats_path``; read only, relative to the repo root).
- UI2b: then WavLM (configs/model.yaml ``wavlm.checkpoint``, microsoft/wavlm-base-plus) must be in the
  local Hugging Face cache (its config.json and a weights file), checked WITHOUT loading anything and
  without network (``huggingface_hub.try_to_load_from_cache``; ``HF_HUB_CACHE``, else ``HF_HOME``/hub,
  else the library default). Not cached: the fixture, with the one-line caching command.
- All present: the real engine with browser input (microphone / WAV upload), ``--model-input`` as
  parsed (population unless given), the safety probe on, and NO recording (``--record`` is never set
  here). The page's stamp is the one the server already sends for that source.
- Either missing: the SAMPLE DATA fixture, exactly as ``--source fixture``, plus one line naming the
  missing file(s) and where to put them (printed, and shown on the page). Sample data is never
  presented as live.

An explicit ``--source`` is never changed (:func:`apply_default_start` returns None).
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

CacheLookup = Callable[[str, str, "str | None"], Any]  # (repo id, file name, cache dir) -> path, or not a path

WAVLM_DEFAULT = "microsoft/wavlm-base-plus"
WAVLM_CONFIG_FILE = "config.json"
WAVLM_WEIGHT_FILES = ("pytorch_model.bin", "model.safetensors")
CHECKPOINT_SEARCH = (Path("models") / "release", Path("models") / "checkpoints" / "run1b" / "seed_42")
CHECKPOINT_FILE = "best.pt"
STATS_KEY = "baselining.population_stats_path"
STATS_WRITER = "scripts/compute_population_stats.py"
PAGE_PREFIX = "SAMPLE DATA, not live: "


@dataclass(frozen=True)
class DefaultStart:
    """The resolved no-flag start: ``source`` "engine" or "fixture"; ``missing`` is the one line naming
    the missing file(s) and where to put them (None when both were found)."""

    source: str
    checkpoint: Path | None
    stats: Path | None
    missing: str | None
    page_raw: bool = False  # UI2b: the line holds no local path (the caching command): shown as written

    def terminal_line(self, root: Path | None = None) -> str:
        if self.source == "engine":
            return (f"run_demo: no --source given: starting the real engine for live checking (browser microphone "
                    f"or WAV upload; safety probe on; nothing recorded) with checkpoint "
                    f"{_shown(self.checkpoint, root)}")
        return f"run_demo: no --source given: {self.missing}; starting the SAMPLE DATA fixture instead (not live)"

    def page_line(self) -> str | None:
        return None if self.missing is None else PAGE_PREFIX + self.missing


def _shown(p: Path | None, root: Path | None = None) -> str:
    """A path as text: relative to the repo root (forward slashes) when it lies under it."""
    if p is None:
        return "n/a"
    if root is not None:
        try:
            return Path(p).resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            pass
    return Path(p).as_posix()


def checkpoint_ok(folder: Path) -> bool:
    return Path(folder).is_dir() and (Path(folder) / CHECKPOINT_FILE).is_file()


def find_checkpoint(root: Path, given: Path | None) -> tuple[Path | None, str | None]:
    """(checkpoint folder, None) or (None, the one-line reason naming where to put it)."""
    if given is not None:
        if checkpoint_ok(given):
            return Path(given), None
        return None, (f"checkpoint not found: {_shown(given, root)} must be a folder holding {CHECKPOINT_FILE} "
                      f"(the --checkpoint given)")
    for rel in CHECKPOINT_SEARCH:
        if checkpoint_ok(Path(root) / rel):
            return Path(root) / rel, None
    where = ", then ".join(f"{rel.as_posix()}/" for rel in CHECKPOINT_SEARCH)
    return None, (f"checkpoint not found: put {CHECKPOINT_FILE} in {CHECKPOINT_SEARCH[0].as_posix()}/ "
                  f"(searched {where}; or pass --checkpoint)")


def stats_path(root: Path, configs_dir: Path | None = None) -> tuple[Path | None, str | None]:
    """(configured statistics path, None) or (None, why it is not configured). Reads configs/model.yaml
    only; the file itself is not checked here."""
    cfg_file = Path(configs_dir or Path(root) / "configs") / "model.yaml"
    try:
        cfg: Any = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None, f"configs/model.yaml could not be read (it names the population statistics, {STATS_KEY})"
    p = ((cfg or {}).get("baselining") or {}).get("population_stats_path") if isinstance(cfg, dict) else None
    if not isinstance(p, str) or not p.strip():
        return None, f"configs/model.yaml has no {STATS_KEY} (the population statistics file)"
    path = Path(p)
    return (path if path.is_absolute() else Path(root) / path), None


def find_stats(root: Path, configs_dir: Path | None = None) -> tuple[Path | None, str | None]:
    """(statistics file, None) or (None, the one-line reason naming the file and where it goes)."""
    path, why = stats_path(root, configs_dir)
    if path is None:
        return None, why
    if path.is_file():
        return path, None
    return None, (f"population statistics not found: put the file at {_shown(path, root)} "
                  f"(configs/model.yaml {STATS_KEY}; {STATS_WRITER} writes it from the TRAIN split)")


def wavlm_repo(root: Path, configs_dir: Path | None = None) -> str:
    """configs/model.yaml ``wavlm.checkpoint`` (read only), or microsoft/wavlm-base-plus when unreadable."""
    try:
        cfg: Any = yaml.safe_load((Path(configs_dir or Path(root) / "configs") / "model.yaml").read_text(
            encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return WAVLM_DEFAULT
    repo = ((cfg or {}).get("wavlm") or {}).get("checkpoint") if isinstance(cfg, dict) else None
    return repo if isinstance(repo, str) and repo.strip() else WAVLM_DEFAULT


def wavlm_missing_line(repo: str = WAVLM_DEFAULT) -> str:
    return ("WavLM is not cached. With internet on, run once: .venv\\Scripts\\python -c \"from transformers import "
            f"WavLMModel; WavLMModel.from_pretrained('{repo}')\" then restart.")


def hf_cache_dir() -> str | None:
    """The Hugging Face hub cache folder: ``HF_HUB_CACHE``, else ``HF_HOME``/hub, else None (the library's
    own default, which also reads these variables)."""
    hub = os.environ.get("HF_HUB_CACHE")
    if hub:
        return hub
    home = os.environ.get("HF_HOME")
    return str(Path(home) / "hub") if home else None


def _hf_lookup(repo: str, filename: str, cache_dir: str | None) -> Any:
    """huggingface_hub.try_to_load_from_cache: a local lookup only (no network, nothing loaded)."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    return try_to_load_from_cache(repo, filename, cache_dir=cache_dir)


def wavlm_cached(repo: str = WAVLM_DEFAULT, lookup: CacheLookup | None = None) -> bool:
    """True when the cache holds the model's config.json and one weights file (nothing is loaded)."""
    find = lookup or _hf_lookup
    cache_dir = hf_cache_dir()

    def hit(name: str) -> bool:
        try:
            got = find(repo, name, cache_dir)
        except Exception:  # noqa: BLE001 - an unreadable cache counts as not cached
            return False
        return isinstance(got, (str, os.PathLike)) and Path(got).is_file()

    return hit(WAVLM_CONFIG_FILE) and any(hit(w) for w in WAVLM_WEIGHT_FILES)


def resolve_default_start(args: argparse.Namespace, root: Path, *,
                          cache_lookup: CacheLookup | None = None) -> DefaultStart:
    """What the no-flag start runs (reads files only; changes nothing). ``cache_lookup`` replaces the
    Hugging Face cache lookup (tests)."""
    ckpt, ckpt_why = find_checkpoint(root, getattr(args, "checkpoint", None))
    stats, stats_why = find_stats(root, getattr(args, "configs_dir", None))
    if ckpt is not None and stats is not None:
        repo = wavlm_repo(root, getattr(args, "configs_dir", None))
        if wavlm_cached(repo, cache_lookup):
            return DefaultStart("engine", ckpt, stats, None)
        return DefaultStart("fixture", ckpt, stats, wavlm_missing_line(repo), page_raw=True)
    missing = "; ".join(w for w in (ckpt_why, stats_why) if w)
    return DefaultStart("fixture", ckpt, stats, missing)


def apply_default_start(args: argparse.Namespace, root: Path, *,
                        cache_lookup: CacheLookup | None = None) -> DefaultStart | None:
    """With no ``--source``: resolve and set the arguments of that start (in place). With an explicit
    ``--source``: None, and ``args`` is left exactly as parsed."""
    if getattr(args, "source", None) is not None:
        return None
    d = resolve_default_start(args, root, cache_lookup=cache_lookup)
    if d.source == "engine":
        args.source = "engine"
        args.checkpoint = d.checkpoint
        args.browser_input = True
        args.safety_probe = True
    else:
        args.source = "fixture"  # as --source fixture today: no browser input, no probe
        args.checkpoint = None   # a --checkpoint that was not usable is named in the message, not used
    return d
