"""Unit tests for scripts/check_env.py.

These tests use fake ``which``/``run`` functions and fake checks, so they do not depend on
which packages or system programs are installed on the machine running them.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Sequence

import pytest

SCRIPT_PATH: Path = Path(__file__).resolve().parents[1] / "scripts" / "check_env.py"

FFMPEG_ENCODERS_SAMPLE: str = """Encoders:
 V..... = Video
 A..... = Audio
 S..... = Subtitle
 .F.... = Frame-level multithreading
 ------
 V....D a64multi             Multicolor charset for Commodore 64 (codec a64_multi)
 A....D pcm_alaw             PCM A-law / G.711 A-law
 A....D pcm_mulaw            PCM mu-law / G.711 mu-law
 A..... libopencore_amrnb    OpenCORE AMR-NB (Adaptive Multi-Rate Narrow-Band) (codec amr_nb)
"""


def _load_module() -> ModuleType:
    """Import scripts/check_env.py as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("check_env", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_env"] = module  # dataclasses need the module registered
    spec.loader.exec_module(module)
    return module


ce = _load_module()


def _which_found(name: str) -> str:
    return f"/fake/bin/{name}"


def _which_missing(name: str) -> None:
    return None


def _run_returning(text: str):
    def _run(cmd: Sequence[str]) -> str:
        return text

    return _run


def _run_raising(cmd: Sequence[str]) -> str:
    raise OSError("boom")


# --- ffmpeg encoder parsing --------------------------------------------------


def test_parse_ffmpeg_encoders_reads_names_after_separator() -> None:
    names = ce.parse_ffmpeg_encoders(FFMPEG_ENCODERS_SAMPLE)
    assert {"pcm_alaw", "pcm_mulaw", "libopencore_amrnb", "a64multi"} <= names
    assert "=" not in names  # legend lines are not encoders


def test_parse_ffmpeg_encoders_empty_output() -> None:
    assert ce.parse_ffmpeg_encoders("") == set()


def test_g711_present() -> None:
    probe = ce.probe_ffmpeg_encoders(
        ce.G711_ENCODERS, "hint", which=_which_found, run=_run_returning(FFMPEG_ENCODERS_SAMPLE)
    )
    assert probe.ok


def test_amr_nb_missing_is_reported() -> None:
    without_amr = FFMPEG_ENCODERS_SAMPLE.replace("libopencore_amrnb", "other_encoder")
    probe = ce.probe_ffmpeg_encoders(
        [ce.AMR_NB_ENCODER], "use G.711", which=_which_found, run=_run_returning(without_amr)
    )
    assert not probe.ok
    assert "libopencore_amrnb" in probe.detail
    assert probe.hint == "use G.711"


def test_encoders_when_ffmpeg_missing() -> None:
    probe = ce.probe_ffmpeg_encoders(ce.G711_ENCODERS, "install ffmpeg", which=_which_missing)
    assert not probe.ok
    assert "PATH" in probe.detail


def test_encoders_when_ffmpeg_fails_to_run() -> None:
    probe = ce.probe_ffmpeg_encoders(ce.G711_ENCODERS, "hint", which=_which_found, run=_run_raising)
    assert not probe.ok


# --- executables and python --------------------------------------------------


def test_executable_missing() -> None:
    probe = ce.probe_executable("sox", ["--version"], "install sox", which=_which_missing)
    assert not probe.ok and probe.hint == "install sox"


def test_executable_found_reports_first_line() -> None:
    probe = ce.probe_executable(
        "ffmpeg", ["-version"], "hint", which=_which_found, run=_run_returning("\nffmpeg version 7.0\nmore")
    )
    assert probe.ok and probe.detail == "ffmpeg version 7.0"


@pytest.mark.parametrize(("version", "ok"), [((3, 10, 14), True), ((3, 11, 9), True), ((3, 13, 5), False)])
def test_python_version_target(version: tuple[int, int, int], ok: bool) -> None:
    assert ce.probe_python(version).ok is ok


def test_import_probe_missing_module() -> None:
    probe = ce.make_import_probe("definitely_not_a_real_module_xyz", "pip install it")()
    assert not probe.ok and probe.hint == "pip install it"


# --- runner, profiles, exit code ---------------------------------------------


def _checks(required_ok: bool, optional_ok: bool) -> list:
    return [
        ce.Check("required", lambda: ce.Probe(required_ok, "r", "fix r"), frozenset({"laptop"})),
        ce.Check("optional", lambda: ce.Probe(optional_ok, "o", "fix o"), frozenset()),
    ]


def test_failed_required_check_is_fail_and_optional_is_warn() -> None:
    results = ce.run_checks(_checks(required_ok=False, optional_ok=False), "laptop")
    assert [r.status for r in results] == ["FAIL", "WARN"]


def test_requirement_depends_on_profile() -> None:
    results = ce.run_checks(_checks(required_ok=False, optional_ok=True), "offline")
    assert [r.status for r in results] == ["WARN", "OK"]


def test_crashing_probe_becomes_fail_not_exception() -> None:
    def _crash() -> "ce.Probe":
        raise RuntimeError("bad")

    results = ce.run_checks([ce.Check("crashy", _crash, frozenset({"laptop"}))], "laptop")
    assert results[0].status == "FAIL"
    assert "RuntimeError" in results[0].detail


def test_main_exit_code_nonzero_on_required_failure(capsys: pytest.CaptureFixture[str]) -> None:
    assert ce.main(["--profile", "laptop"], checks=_checks(required_ok=False, optional_ok=True)) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "fix r" in out


def test_main_exit_code_zero_when_only_warnings() -> None:
    assert ce.main(["--profile", "laptop"], checks=_checks(required_ok=True, optional_ok=False)) == 0


def test_every_check_has_known_profiles() -> None:
    for check in ce.build_checks():
        assert check.required_for <= set(ce.PROFILES), check.name
