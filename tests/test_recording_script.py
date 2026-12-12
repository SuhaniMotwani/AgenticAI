"""Checks on docs/RECORDING_SCRIPT.md (text only; no audio, no personal data).

``script_problems(text)`` parses the markdown and returns every rule violation; the real file
must have none, and in-memory copies with a planted violation must be caught.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "RECORDING_SCRIPT.md"

# The seven states of the official brief (configs/states_mapping.yaml target_states is still null).
STATE_CODES = {"calm": "CLM", "stressed": "STR", "angry": "ANG", "evasive": "EVA",
               "distressed": "DIS", "resigned": "RES", "cooperative": "COP"}

EN_ROW = re.compile(r"^\|\s*(EN-\d{2})\s*\|\s*(.+?)\s*\|\s*$", re.M)
HI_ROW = re.compile(r"^\|\s*(HI-\d{2})\s*\|(.*)$", re.M)
RP_ROW = re.compile(r"^\|\s*(RP-([A-Z]{3})-\d{2})\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*$", re.M)
PTP_ROW = re.compile(r"^\|\s*(PTP-\d{2})\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*$", re.M)
STATE_HEADER = re.compile(r"^### State: (\w+) \(RP-([A-Z]{3})\)\s*$", re.M)
DEVANAGARI = re.compile(r"[ऀ-ॿ]")
# 7 or more digits, optionally separated by spaces, dots, dashes or brackets (phone-like)
PHONE_LIKE = re.compile(r"\+?\d(?:[\s().-]*\d){6,}")

BRAND_BLOCKLIST = ("HDFC", "ICICI", "SBI", "State Bank", "Axis Bank", "Kotak", "IndusInd", "Yes Bank",
                   "Bank of Baroda", "Canara", "Paytm", "PhonePe", "Google Pay", "GPay", "Bajaj", "Muthoot",
                   "Perfios", "Visa", "Mastercard", "RuPay", "Amazon", "Flipkart", "Airtel", "Jio")
EMOTION_WORDS = ("angry", "anger", "upset", "sad", "sadness", "stressed", "stress", "worried", "worry",
                 "scared", "afraid", "fear", "depressed", "frustrated", "furious", "happy", "glad", "calm",
                 "distressed", "hopeless", "anxious", "mad", "annoyed", "irritated", "nervous", "cry",
                 "crying", "tense", "panic", "desperate", "miserable")
HARM_WORDS = ("suicide", "suicidal", "kill", "self-harm", "hurt myself", "die", "dying", "death", "dead",
              "hospital", "abuse", "violence", "violent", "beat", "weapon", "illness", "sick", "doctor",
              "overdose")
MONEY_WORDS = ("pay", "payment", "loan", "debt", "bank", "money", "rupee", "rupees", "instalment", "emi",
               "credit", "salary", "account", "due", "fee")


def _has_word(text: str, terms: tuple[str, ...]) -> list[str]:
    return [t for t in terms if re.search(rf"(?<![A-Za-z]){re.escape(t)}(?![A-Za-z])", text, re.I)]


def _n_words(sentence: str) -> int:
    return len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", sentence))


def script_problems(text: str) -> list[str]:
    """Every rule violation in the recording script ``text`` (empty list = OK)."""
    out: list[str] = []

    # (a) neutral sentences
    en = EN_ROW.findall(text)
    hi = HI_ROW.findall(text)
    for name, rows, want in (("English", [r[0] for r in en], 12), ("Hindi", [r[0] for r in hi], 12)):
        ids = Counter(rows)
        if len(rows) != want:
            out.append(f"{name}: {len(rows)} neutral sentences, expected {want}")
        out += [f"{name}: duplicate ID {i}" for i, c in ids.items() if c > 1]
    for item_id, sentence in en:
        n = _n_words(sentence)
        if not 6 <= n <= 12:
            out.append(f"{item_id}: {n} words, expected 6 to 12")
        if re.search(r"\d", sentence):
            out.append(f"{item_id}: contains a digit (spell times out)")
        for bad in _has_word(sentence, EMOTION_WORDS) + _has_word(sentence, MONEY_WORDS):
            out.append(f"{item_id}: neutral sentence contains '{bad}'")
    for item_id, rest in hi:
        if "NEEDS NATIVE REVIEW" not in rest:
            out.append(f"{item_id}: missing NEEDS NATIVE REVIEW")
        if not DEVANAGARI.search(rest):
            out.append(f"{item_id}: no Devanagari text")

    # (b) role-plays: 7 states x 6, exact state names, codes match
    headers = dict(STATE_HEADER.findall(text))
    if headers != STATE_CODES:
        out.append(f"role-play state headers {headers} != {STATE_CODES}")
    rp = RP_ROW.findall(text)
    ids = Counter(r[0] for r in rp)
    out += [f"duplicate role-play ID {i}" for i, c in ids.items() if c > 1]
    per_state = Counter(r[1] for r in rp)
    for state, code in STATE_CODES.items():
        if per_state.get(code, 0) != 6:
            out.append(f"{state}: {per_state.get(code, 0)} role-plays, expected 6")
    unknown = set(per_state) - set(STATE_CODES.values())
    if unknown:
        out.append(f"unknown role-play state codes {sorted(unknown)}")
    for item_id, code, agent, borrower in rp:
        for bad in _has_word(borrower, EMOTION_WORDS):
            out.append(f"{item_id}: borrower line names an emotion ('{bad}')")
        for bad in _has_word(agent + " " + borrower, HARM_WORDS):
            out.append(f"{item_id}: contains '{bad}' (money pressure only)")

    # (c) promise-to-pay
    ptp = PTP_ROW.findall(text)
    if len(ptp) != 6 or len({r[0] for r in ptp}) != 6:
        out.append(f"{len(ptp)} promise-to-pay lines (unique IDs required), expected 6")
    out += [f"{i}: empty reliability instruction" for i, _, instr in ptp if not instr.strip()]
    if "NOT ground truth" not in text:
        out.append("missing the statement that the reliability instruction is NOT ground truth")

    # whole document: no phone-like numbers, no real-looking banks/brands
    out += [f"phone-like number: {m.group(0)!r}" for m in PHONE_LIKE.finditer(text)]
    out += [f"brand/bank name: {b}" for b in _has_word(text, BRAND_BLOCKLIST)]
    return out


def _doc() -> str:
    return DOC.read_text(encoding="utf-8")


def test_recording_script_has_no_problems() -> None:
    assert script_problems(_doc()) == []


def test_counts_and_ids() -> None:
    text = _doc()
    assert [r[0] for r in EN_ROW.findall(text)] == [f"EN-{i:02d}" for i in range(1, 13)]
    assert [r[0] for r in HI_ROW.findall(text)] == [f"HI-{i:02d}" for i in range(1, 13)]
    assert len(RP_ROW.findall(text)) == 42
    assert [r[0] for r in PTP_ROW.findall(text)] == [f"PTP-{i:02d}" for i in range(1, 7)]


def test_states_agree_with_config_once_set() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "states_mapping.yaml").read_text(encoding="utf-8"))
    if cfg.get("target_states") is not None:  # null today; once set, the script must use exactly those names
        assert list(cfg["target_states"]) == list(STATE_CODES)


# ---------------------------------------------------------------- planted violations (in-memory copies)
PLANTED = {
    "phone_number": ("any time before eleven", "any time, call 98765 43210"),
    "bank_name": ("I moved it to the new account", "I moved it to the HDFC account"),
    "emotion_word": ("Fine. Add it. It's just one more thing.", "I am angry. Add it."),
    "english_too_long": ("The kettle is on the stove.",
                         "The old kettle is still on the stove in the kitchen near the window."),
    "hindi_review_missing": ("| ketli chulhe par rakhi hai. | NEEDS NATIVE REVIEW |",
                             "| ketli chulhe par rakhi hai. | |"),
    "roleplay_missing": ("| RP-COP-06 | Would you like a reminder before the due date? | "
                         "Yes please, a message two days before would be useful. |\n", ""),
    "duplicate_id": ("| EN-12 |", "| EN-11 |"),
    "harm_in_distress": ("The rent is also pending.", "I may end up in hospital."),
    "digit_in_neutral": ("at seven thirty", "at 7:30"),
}


@pytest.mark.parametrize("name", sorted(PLANTED))
def test_planted_violation_is_caught(name: str) -> None:
    old, new = PLANTED[name]
    text = _doc()
    assert text.count(old) == 1, f"anchor for {name} not unique"
    assert script_problems(text.replace(old, new)) != []
