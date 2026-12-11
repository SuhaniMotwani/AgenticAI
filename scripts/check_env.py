#!/usr/bin/env python
"""Environment smoke test for VAANI-Safe (ANTIGRAVITY_PROMPTS P0.2).

Reports, for the current machine:
  - Python version (target 3.10 / 3.11, PROJECT_GUIDE Phase 0)
  - torch / torchaudio / transformers / onnxruntime versions, and CUDA availability
  - whether ffmpeg and sox are on PATH
  - whether ffmpeg has the G.711 encoders (pcm_mulaw, pcm_alaw) and AMR-NB (libopencore_amrnb)
  - whether opensmile, pyworld and silero_vad import
  - whether the microphone device list loads (devices are only LISTED; nothing is recorded)

Nothing is downloaded or installed, and no model weights are loaded.

Usage:
    python scripts/check_env.py                    # laptop profile: inference + live demo
    python scripts/check_env.py --profile offline  # Kaggle: training + offline evaluation

Exit code: 0 if every check REQUIRED for the chosen profile passes, 1 otherwise.
Checks that are optional for the profile are reported as WARN and do not fail the run.
"""

from __future__ import annotations

import argparse
import importlib
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable, Literal, Sequence

Status = Literal["OK", "WARN", "FAIL"]

PROFILES: tuple[str, ...] = ("laptop", "offline")
TARGET_PYTHON: tuple[tuple[int, int], ...] = ((3, 10), (3, 11))
G711_ENCODERS: tuple[str, ...] = ("pcm_mulaw", "pcm_alaw")
AMR_NB_ENCODER: str = "libopencore_amrnb"
SUBPROCESS_TIMEOUT_S: float = 20.0

WhichFn = Callable[[str], "str | None"]
RunFn = Callable[[Sequence[str]], str]


@dataclass(frozen=True)
class Probe:
    """Raw outcome of one check, before the profile decides FAIL vs WARN.

    Attributes:
        ok: Whether the check passed.
        detail: Short human-readable result (version, device count, error text).
        hint: What to do if the check did not pass. Empty when ok.
    """

    ok: bool
    detail: str
    hint: str = ""


@dataclass(frozen=True)
class Check:
    """One named environment check.

    Attributes:
        name: Label printed in the report.
        probe: Zero-argument callable that performs the check.
        required_for: Profiles in which a failed probe is a FAIL (otherwise WARN).
    """

    name: str
    probe: Callable[[], Probe]
    required_for: frozenset[str]


@dataclass(frozen=True)
class CheckResult:
    """Final, profile-aware result of one check."""

    name: str
    status: Status
    detail: str
    hint: str


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------


def probe_python(version_info: Sequence[int] | None = None) -> Probe:
    """Check that the interpreter is one of the target versions (3.10 / 3.11).

    Args:
        version_info: (major, minor, ...) to check; defaults to the running interpreter.
    """
    vi = tuple(version_info if version_info is not None else sys.version_info[:3])
    text = ".".join(str(p) for p in vi[:3])
    if tuple(vi[:2]) in TARGET_PYTHON:
        return Probe(True, text)
    targets = " or ".join(f"{a}.{b}" for a, b in TARGET_PYTHON)
    return Probe(
        False,
        f"{text} (target {targets})",
        f"Create a Python {targets} environment; some audio packages may lack wheels for {text}.",
    )


def make_import_probe(module_name: str, hint: str) -> Callable[[], Probe]:
    """Build a probe that imports a module and reports its ``__version__``.

    Args:
        module_name: Importable module name, e.g. ``"onnxruntime"``.
        hint: Advice shown if the import fails.
    """

    def _probe() -> Probe:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # ImportError, OSError from missing native libs, etc.
            return Probe(False, f"import failed: {type(exc).__name__}: {exc}", hint)
        return Probe(True, f"version {getattr(module, '__version__', 'unknown')}")

    return _probe


def probe_cuda() -> Probe:
    """Report whether torch sees a CUDA device. Informational on the laptop."""
    try:
        torch = importlib.import_module("torch")
    except Exception as exc:
        return Probe(False, f"torch not importable: {type(exc).__name__}", "Install torch first.")
    if torch.cuda.is_available():
        return Probe(True, f"available: {torch.cuda.get_device_name(0)}")
    return Probe(
        False,
        "not available",
        "Expected on a CPU laptop. On Kaggle, enable a GPU accelerator in the notebook settings.",
    )


def _run(cmd: Sequence[str]) -> str:
    """Run a command and return combined stdout+stderr. Raises on non-zero exit or timeout."""
    completed = subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        errors="replace",
        timeout=SUBPROCESS_TIMEOUT_S,
        check=True,
    )
    return (completed.stdout or "") + (completed.stderr or "")


def probe_executable(
    name: str,
    version_args: Sequence[str],
    hint: str,
    which: WhichFn = shutil.which,
    run: RunFn = _run,
) -> Probe:
    """Check that a system program is on PATH and runs.

    Args:
        name: Executable name, e.g. ``"ffmpeg"``.
        version_args: Arguments that print a version, e.g. ``["-version"]``.
        hint: Advice shown on failure.
        which: Path lookup function (injectable for tests).
        run: Command runner (injectable for tests).
    """
    path = which(name)
    if path is None:
        return Probe(False, "not found on PATH", hint)
    try:
        output = run([path, *version_args])
    except Exception as exc:
        return Probe(False, f"found at {path} but failed to run: {type(exc).__name__}", hint)
    first_line = next((ln.strip() for ln in output.splitlines() if ln.strip()), "")
    return Probe(True, first_line[:80] or path)


def parse_ffmpeg_encoders(text: str) -> set[str]:
    """Extract encoder names from ``ffmpeg -encoders`` output.

    The output has a legend, a ``------`` separator line, then one encoder per line in the
    form ``<6 flag chars> <name> <description>``. Only lines after the separator are read;
    if no separator is present, every line with that shape is read.

    Args:
        text: Raw output of ``ffmpeg -hide_banner -encoders``.

    Returns:
        Set of encoder names, e.g. ``{"pcm_mulaw", "pcm_alaw", ...}``.
    """
    lines = text.splitlines()
    sep_idx = next((i for i, ln in enumerate(lines) if ln.strip().startswith("------")), None)
    body = lines[sep_idx + 1 :] if sep_idx is not None else lines
    names: set[str] = set()
    for line in body:
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6 and parts[1] != "=":
            names.add(parts[1])
    return names


def probe_ffmpeg_encoders(
    required: Sequence[str],
    hint: str,
    which: WhichFn = shutil.which,
    run: RunFn = _run,
) -> Probe:
    """Check that ffmpeg provides every encoder in ``required``.

    Args:
        required: Encoder names that must all be present.
        hint: Advice shown on failure.
        which: Path lookup function (injectable for tests).
        run: Command runner (injectable for tests).
    """
    path = which("ffmpeg")
    if path is None:
        return Probe(False, "ffmpeg not found on PATH", hint)
    try:
        encoders = parse_ffmpeg_encoders(run([path, "-hide_banner", "-encoders"]))
    except Exception as exc:
        return Probe(False, f"could not list encoders: {type(exc).__name__}", hint)
    missing = [enc for enc in required if enc not in encoders]
    if missing:
        return Probe(False, f"missing: {', '.join(missing)}", hint)
    return Probe(True, f"present: {', '.join(required)}")


def probe_microphone() -> Probe:
    """List audio devices via sounddevice and check at least one input exists.

    Only queries the device list; never opens a stream or records audio.
    """
    hint = (
        "Laptop only: install sounddevice and check OS microphone permissions. "
        "On Kaggle there is no microphone; use --profile offline."
    )
    try:
        sd = importlib.import_module("sounddevice")
        devices = sd.query_devices()
    except Exception as exc:  # OSError if the PortAudio library is missing
        return Probe(False, f"device list failed: {type(exc).__name__}: {exc}", hint)
    inputs = [d for d in devices if int(d.get("max_input_channels", 0)) > 0]
    if not inputs:
        return Probe(False, f"{len(devices)} device(s), none with input channels", hint)
    return Probe(True, f"{len(inputs)} input device(s) found")


# ---------------------------------------------------------------------------
# Check list and runner
# ---------------------------------------------------------------------------

_BOTH = frozenset(PROFILES)
_LAPTOP = frozenset({"laptop"})
_OFFLINE = frozenset({"offline"})
_NONE: frozenset[str] = frozenset()

_FFMPEG_HINT = (
    "ffmpeg is a SYSTEM install (not pip): install it and add it to PATH "
    "(see the header of requirements.txt)."
)


def build_checks() -> list[Check]:
    """Return the ordered list of checks and the profiles that require each."""
    return [
        Check("Python version", probe_python, _NONE),
        Check("torch", make_import_probe("torch", "pip install torch (CPU build on the laptop)."), _BOTH),
        Check(
            "torchaudio (optional)",
            make_import_probe(
                "torchaudio",
                "Not required: dropped from requirements; librosa/soundfile handle audio I/O.",
            ),
            _NONE,
        ),
        Check("transformers", make_import_probe("transformers", "pip install transformers."), _BOTH),
        Check("onnxruntime", make_import_probe("onnxruntime", "pip install onnxruntime."), _BOTH),
        Check("CUDA", probe_cuda, _NONE),
        Check("ffmpeg on PATH", lambda: probe_executable("ffmpeg", ["-version"], _FFMPEG_HINT), _BOTH),
        Check(
            "sox on PATH (optional)",
            lambda: probe_executable(
                "sox", ["--version"], "Optional system install; ffmpeg is the default codec tool."
            ),
            _NONE,
        ),
        Check(
            "ffmpeg G.711 encoders",
            lambda: probe_ffmpeg_encoders(G711_ENCODERS, _FFMPEG_HINT),
            _BOTH,
        ),
        Check(
            "ffmpeg AMR-NB encoder",
            lambda: probe_ffmpeg_encoders(
                [AMR_NB_ENCODER],
                "This ffmpeg build lacks AMR-NB. Use G.711 and document it "
                "(PROJECT_GUIDE 3.2), or install an ffmpeg build with libopencore-amrnb.",
            ),
            _NONE,
        ),
        Check("opensmile", make_import_probe("opensmile", "pip install opensmile."), _BOTH),
        Check(
            "pyworld",
            make_import_probe(
                "pyworld",
                "pip install pyworld (needs a C compiler on Windows). Only needed offline (P7.2).",
            ),
            _OFFLINE,
        ),
        Check("silero_vad", make_import_probe("silero_vad", "pip install silero-vad."), _BOTH),
        Check("microphone device list", probe_microphone, _LAPTOP),
    ]


def run_checks(checks: Sequence[Check], profile: str) -> list[CheckResult]:
    """Run every check and classify it as OK / WARN / FAIL for ``profile``.

    A probe that raises is treated as a failed probe, so one broken check never stops the
    report.
    """
    results: list[CheckResult] = []
    for check in checks:
        try:
            probe = check.probe()
        except Exception as exc:
            probe = Probe(False, f"check crashed: {type(exc).__name__}: {exc}", "Report this error.")
        if probe.ok:
            status: Status = "OK"
        elif profile in check.required_for:
            status = "FAIL"
        else:
            status = "WARN"
        results.append(CheckResult(check.name, status, probe.detail, "" if probe.ok else probe.hint))
    return results


def format_report(results: Sequence[CheckResult], profile: str) -> str:
    """Render results as a plain-ASCII report (safe for Windows consoles)."""
    lines = [
        f"VAANI-Safe environment check  (profile: {profile})",
        f"platform: {platform.platform()}  |  executable: {sys.executable}",
        "",
    ]
    width = max((len(r.name) for r in results), default=0)
    lines += [f"[{r.status:<4}] {r.name:<{width}}  {r.detail}" for r in results]
    for status in ("FAIL", "WARN"):
        flagged = [r for r in results if r.status == status]
        if flagged:
            lines += ["", f"{status} ({len(flagged)}):"]
            lines += [f"  - {r.name}: {r.detail}" + (f"\n      fix: {r.hint}" if r.hint else "") for r in flagged]
    n_fail = sum(r.status == "FAIL" for r in results)
    lines += ["", f"RESULT: {'FAILED' if n_fail else 'OK'} ({n_fail} required check(s) failed)"]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, checks: Sequence[Check] | None = None) -> int:
    """Run the environment check and return the process exit code.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).
        checks: Check list to run (defaults to :func:`build_checks`; injectable for tests).

    Returns:
        0 if no required check failed for the chosen profile, else 1.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default="laptop",
        help="laptop = inference + live demo; offline = Kaggle training/evaluation",
    )
    args = parser.parse_args(argv)
    results = run_checks(checks if checks is not None else build_checks(), args.profile)
    print(format_report(results, args.profile))
    return 1 if any(r.status == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
