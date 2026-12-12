# DATA.md — dataset register, licences, label mapping, decisions

> Rule: a dataset is registered here BEFORE it is used. Verify licences on the official dataset page; do not rely on memory.
> No raw data, audio or personal data in this repo.

## 1. Dataset register
| Dataset | Official link | Licence (verified on page) | Access date | Language / speakers | Used for (train / val / test / cross-corpus / matched-text) | Notes |
|---|---|---|---|---|---|---|
| CREMA-D | https://github.com/CheyneyComputerScience/CREMA-D | ODbL 1.0 (database) + DbCL 1.0 (contents) | 2026-12-12 | English, 91 actors, 7,442 clips, 12 fixed sentences | train / val / test (speaker-independent splits); matched-text pairs (same sentence, different emotion) | Audio only (AudioWAV/); video not used. Downloaded via git-lfs outside the repo, then copied to data/raw/CREMA-D/. Category labels only: arousal/valence are DERIVED. Four clips named in the README as faulty are flagged, not dropped (see flags column). |
| RAVDESS | https://zenodo.org/records/1188976 | CC BY-NC-SA 4.0 | 2026-12-11 | English (North American), 24 actors, 1,440 speech clips, 2 fixed statements | train / val / test (speaker-independent splits); matched-text pairs | Speech audio only (Audio_Speech_Actors_01-24.zip, 208.5 MB). Song and video files not used. Copied to data/raw/RAVDESS/. Cite: Livingstone and Russo (2018), PLoS ONE 13(5): e0196391. Category labels only: arousal/valence are DERIVED. Non-commercial licence: fine for this research use. Recorded at 48 kHz; resampled to 16 kHz for the model. |
| MELD | [TODO] | [TODO] | [TODO] | English | [TODO] | speakers overlap across official splits |
| TESS | [TODO] | [TODO] | [TODO] | English, 2 speakers | cross-corpus test only | |
| EmoV-DB | [TODO] | [TODO] | [TODO] | English | cross-corpus test only | |
| Self-recorded (Indian English) | n/a | consented, not distributed | [TODO] | | matched-text, distress role-plays | Script: docs/RECORDING_SCRIPT.md |
| Self-recorded (Hindi) | n/a | consented, not distributed | [TODO] | | matched-text, distress role-plays | Script: docs/RECORDING_SCRIPT.md; Hindi lines need native review before use |
| MSP-Podcast / IEMOCAP | | | | | only if access arrives | |

## 2. Decisions log
All rows below are PROPOSALS until a human confirms them and fills "Date" and "Decided by".

| ID | Decision | Date | Decided by | Reason |
|---|---|---|---|---|
| D1 | Final dataset set | | | Proposed: CREMA-D + RAVDESS as main corpora; TESS and EmoV-DB as cross-corpus held-out; MELD optional. IEMOCAP, MSP-Podcast and IITKGP-SEHSC are not used because they are not available in the time window (substitution declared in DEVIATIONS_FROM_ABSTRACT.md). [HUMAN: confirm, then fill date and name] |
| D2 | Arousal/valence label source (derived vs rated) | | | Proposed: DERIVED from the emotion category (table in section 3). CREMA-D and RAVDESS carry no rated arousal/valence. Every derived value is flagged DERIVED, and the report must say that CCC is measured against derived values, not human ratings. [HUMAN: confirm] |
| D3 | Definition of "distress" (proxy) | | | Proposed proxy: distress = 1 for sad and fear/fearful clips; distress = 0 for neutral, calm, happy and anger; disgust and surprised are masked (no distress label). Flagged PROXY everywhere. It is an acted-emotion proxy, not a measured clinical state. [HUMAN: confirm] |
| D4 | 7-state mapping / merged classes | | | Proposed: see section 3. Only four of the seven target states (calm, stressed, angry, distressed) have training data from these corpora; evasive, resigned and cooperative have none unless the self-recorded data supplies enough. UAR is reported over the states present. [HUMAN: confirm against docs/reference/PROBLEM_1_BRIEF.md] |
| D8 | Indian language(s) | | | |

## 3. Label mapping (document every merge/drop)
PROPOSED. The seven target states are those of the official brief: calm, stressed, angry, evasive, distressed, resigned, cooperative. The derived arousal and valence values are approximate circumplex-style positions on [-1, 1]; they are an ASSUMPTION for training signal only, not measurements. [HUMAN: review the numbers, then delete this note]

| Source dataset label | Our state | Derived arousal | Derived valence | Distress proxy | Flag |
|---|---|---|---|---|---|
| CREMA-D ANG / RAVDESS angry | angry | +0.7 | -0.6 | 0 | DERIVED |
| CREMA-D FEA / RAVDESS fearful | stressed | +0.6 | -0.6 | 1 | DERIVED, PROXY |
| CREMA-D SAD / RAVDESS sad | distressed | -0.4 | -0.6 | 1 | DERIVED, PROXY |
| CREMA-D NEU / RAVDESS neutral | calm | 0.0 | 0.0 | 0 | DERIVED |
| RAVDESS calm | calm | -0.5 | +0.3 | 0 | DERIVED |
| CREMA-D HAP / RAVDESS happy | none (no 7-state label; masked) | +0.6 | +0.8 | 0 | DERIVED |
| CREMA-D DIS / RAVDESS disgust | none (masked) | +0.3 | -0.7 | masked | DERIVED |
| RAVDESS surprised | none (masked) | +0.7 | +0.3 | masked | DERIVED |
| (no source data) | evasive | n/a | n/a | n/a | not covered by public corpora |
| (no source data) | resigned | n/a | n/a | n/a | not covered by public corpora |
| (no source data) | cooperative | n/a | n/a | n/a | not covered by public corpora |

Intensity (CREMA-D level, RAVDESS intensity) is kept as a column but is not used in this mapping. Clips with no 7-state label still train the arousal/valence heads through their derived values.

## 4. Splits
- Speaker-independent; created before modelling; frozen in `data/splits/`.
- Held-out corpora for cross-corpus testing: [TODO]
- Freeze date / reviewer initials: [TODO]