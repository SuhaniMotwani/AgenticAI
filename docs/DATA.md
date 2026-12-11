# DATA.md — dataset register, licences, label mapping, decisions

> Rule: a dataset is registered here BEFORE it is used. Verify licences on the official dataset page; do not rely on memory.
> No raw data, audio or personal data in this repo.

## 1. Dataset register
| Dataset | Official link | Licence (verified on page) | Access date | Language / speakers | Used for (train / val / test / cross-corpus / matched-text) | Notes |
|---|---|---|---|---|---|---|
| CREMA-D | [TODO] | [TODO] | [TODO] | English | [TODO] | |
| RAVDESS | [TODO] | [TODO] | [TODO] | English | [TODO] | |
| MELD | [TODO] | [TODO] | [TODO] | English | [TODO] | speakers overlap across official splits |
| TESS | [TODO] | [TODO] | [TODO] | English, 2 speakers | cross-corpus test only | |
| EmoV-DB | [TODO] | [TODO] | [TODO] | English | cross-corpus test only | |
| Self-recorded (Indian English) | n/a | consented, not distributed | [TODO] | | matched-text, distress role-plays | |
| Self-recorded (Hindi) | n/a | consented, not distributed | [TODO] | | matched-text, distress role-plays | |
| MSP-Podcast / IEMOCAP | | | | | only if access arrives | |

## 2. Decisions log
| ID | Decision | Date | Decided by | Reason |
|---|---|---|---|---|
| D1 | Final dataset set | | | |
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
