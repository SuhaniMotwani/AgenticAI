# DATA.md — dataset register, licences, label mapping, decisions

> Rule: a dataset is registered here BEFORE it is used. Verify licences on the official dataset page; do not rely on memory.
> No raw data, audio or personal data in this repo.

## 1. Dataset register
| Dataset | Official link | Licence (verified on page) | Access date | Language / speakers | Used for (train / val / test / cross-corpus / matched-text) | Notes |
|---|---|---|---|---|---|---|
| CREMA-D | https://github.com/CheyneyComputerScience/CREMA-D | ODbL 1.0 (database) + DbCL 1.0 (contents) | 2026-12-12 | English, 91 actors, 7,442 clips, 12 fixed sentences | train / val / test (speaker-independent splits); matched-text pairs (same sentence, different emotion) | Audio only (AudioWAV/); video not used. Downloaded via git-lfs outside the repo, then copied to data/raw/CREMA-D/. Category labels only: arousal/valence are DERIVED. |
| RAVDESS | https://zenodo.org/records/1188976 | CC BY-NC-SA 4.0 | 2026-12-11 | English (North American), 24 actors, 1,440 speech clips, 2 fixed statements | train / val / test (speaker-independent splits); matched-text pairs | Speech audio only (Audio_Speech_Actors_01-24.zip, 208.5 MB). Song and video files not used. Copied to data/raw/RAVDESS/. Cite: Livingstone and Russo (2018), PLoS ONE 13(5): e0196391. Category labels only: arousal/valence are DERIVED. Non-commercial licence: fine for this research use. |
| MELD | [TODO] | [TODO] | [TODO] | English | [TODO] | speakers overlap across official splits |
| TESS | [TODO] | [TODO] | [TODO] | English, 2 speakers | cross-corpus test only | |
| EmoV-DB | [TODO] | [TODO] | [TODO] | English | cross-corpus test only | |
| Self-recorded (Indian English) | n/a | consented, not distributed | [TODO] | | matched-text, distress role-plays | |
| Self-recorded (Hindi) | n/a | consented, not distributed | [TODO] | | matched-text, distress role-plays | |
| MSP-Podcast / IEMOCAP | | | | | only if access arrives | |

## 2. Decisions log
| ID | Decision | Date | Decided by | Reason |
|---|---|---|---|---|
| D1 | Final dataset set | | | Proposed: CREMA-D + RAVDESS as main corpora; TESS and EmoV-DB as cross-corpus held-out; MELD optional. IEMOCAP, MSP-Podcast and IITKGP-SEHSC are not used because they are not available in the time window (substitution declared in DEVIATIONS_FROM_ABSTRACT.md). [HUMAN: confirm, then fill date and name] |
| D2 | Arousal/valence label source (derived vs rated) | | | |
| D3 | Definition of "distress" (proxy) | | | |
| D4 | 7-state mapping / merged classes | | | |
| D8 | Indian language(s) | | | |

## 3. Label mapping (document every merge/drop)
| Source dataset label | Our state | Derived arousal | Derived valence | Flag |
|---|---|---|---|---|
| [TODO] | | | | DERIVED |

## 4. Splits
- Speaker-independent; created before modelling; frozen in `data/splits/`.
- Held-out corpora for cross-corpus testing: [TODO]
- Freeze date / reviewer initials: [TODO]