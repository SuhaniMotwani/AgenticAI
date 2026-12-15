# DATA.md — dataset register, licences, label mapping, decisions

> Rule: a dataset is registered here BEFORE it is used. Verify licences on the official dataset page; do not rely on memory.
> No raw data, audio or personal data in this repo.

## 0. At a glance (A4a summary; the sections below hold the detail and sources)
- **Datasets used:** CREMA-D, ODbL 1.0 (database) + DbCL 1.0 (contents); RAVDESS speech, CC BY-NC-SA 4.0 (section 1).
- **Not used:** MELD, TESS, EmoV-DB, IEMOCAP, MSP-Podcast, IITKGP-SEHSC and any self-recorded set. The cross-corpus and self-recorded test rows read "not attempted" in `results/reports/eval_test.txt`.
- **Label mapping** (section 3):
  - angry <- CREMA-D ANG / RAVDESS angry;
  - stressed <- fear (CREMA-D FEA / RAVDESS fearful);
  - distressed <- sad;
  - calm <- neutral, and RAVDESS calm;
  - happy, disgust and surprised are masked (no state);
  - evasive, resigned and cooperative have no source data (`configs/states_mapping.yaml` `uncovered_states`).
- **Label types:**
  - the state is MAPPED from an acted emotion category, not a human-rated state;
  - arousal and valence are DERIVED from the category, not rated;
  - distress is a PROXY: 1 for sad and fear, 0 for neutral, calm, happy and angry, masked for disgust and surprised. It is an acted-emotion proxy, not a measured or clinical state.
- **Splits:** speaker-disjoint, seed 1234, 0.70 / 0.15 / 0.15 of speakers per dataset, stratified by gender. Frozen: `configs/data.yaml` `splits.frozen: true`, with SHA-256 values in section 4. The counts are in section 4 ("Real result"). The TEST split was scored once, by `scripts/evaluate.py --partition test --final` (`outputs/test_used.json`).
- **Self-recorded data:** none was collected for this build (`demo/scope.json`: "Self-recorded, consented evaluation set", not attempted). Rules for any future collection are in section 5.

## 1. Dataset register
| Dataset | Official link | Licence (verified on page) | Access date | Language / speakers | Used for (train / val / test / cross-corpus / matched-text) | Notes |
|---|---|---|---|---|---|---|
| CREMA-D | https://github.com/CheyneyComputerScience/CREMA-D | ODbL 1.0 (database) + DbCL 1.0 (contents) | 2026-12-12 | English, 91 actors, 7,442 clips, 12 fixed sentences | train / val / test (speaker-independent splits); matched-text pairs (same sentence, different emotion) | Audio only (AudioWAV/); video not used. Downloaded via git-lfs outside the repo, then copied to data/raw/CREMA-D/. Category labels only: arousal/valence are DERIVED. Four clips named in the README as faulty are flagged in the metadata and EXCLUDED from every split (section 4). |
| RAVDESS | https://zenodo.org/records/1188976 | CC BY-NC-SA 4.0 | 2026-12-11 | English (North American), 24 actors, 1,440 speech clips, 2 fixed statements | train / val / test (speaker-independent splits); matched-text pairs | Speech audio only (Audio_Speech_Actors_01-24.zip, 208.5 MB). Song and video files not used. Copied to data/raw/RAVDESS/. Cite: Livingstone and Russo (2018), PLoS ONE 13(5): e0196391. Category labels only: arousal/valence are DERIVED. Non-commercial licence: fine for this research use. Recorded at 48 kHz; resampled to 16 kHz for the model. |
| MELD | [TODO] | [TODO] | [TODO] | English | [TODO] | speakers overlap across official splits |
| TESS | [TODO] | [TODO] | [TODO] | English, 2 speakers | cross-corpus test only | |
| EmoV-DB | [TODO] | [TODO] | [TODO] | English | cross-corpus test only | |
| Self-recorded (Indian English) | n/a | consented, not distributed | [TODO] | | matched-text, distress role-plays; held-out TEST only, never trained on | Script: docs/RECORDING_SCRIPT.md |
| Self-recorded (Hindi) | n/a | consented, not distributed | [TODO] | | matched-text, distress role-plays; held-out TEST only | Script: docs/RECORDING_SCRIPT.md; Hindi lines need native review before use |
| MSP-Podcast / IEMOCAP | | | | | only if access arrives | |

## 2. Decisions log
All rows below are PROPOSALS until a human confirms them and fills "Date" and "Decided by".

| ID | Decision | Date | Decided by | Reason |
|---|---|---|---|---|
| D1 | Final dataset set | | | Proposed: CREMA-D + RAVDESS as main corpora; TESS and EmoV-DB as cross-corpus held-out; MELD optional. IEMOCAP, MSP-Podcast and IITKGP-SEHSC are not used because they are not available in the time window (substitution declared in DEVIATIONS_FROM_ABSTRACT.md). [HUMAN: confirm, then fill date and name] |
| D2 | Arousal/valence label source (derived vs rated) | | | Proposed: DERIVED from the emotion category (table in section 3). CREMA-D and RAVDESS carry no rated arousal/valence. Every derived value is flagged DERIVED, and the report must say that CCC is measured against derived values, not human ratings. [HUMAN: confirm] |
| D3 | Definition of "distress" (proxy) | | | Proposed proxy: distress = 1 for sad and fear/fearful clips; distress = 0 for neutral, calm, happy and anger; disgust and surprised are masked (no distress label). Flagged PROXY everywhere. It is an acted-emotion proxy, not a measured clinical state. [HUMAN: confirm] |
| D4 | 7-state mapping / merged classes | | | Proposed: see section 3. Only four of the seven target states (calm, stressed, angry, distressed) have training data from these corpora; evasive, resigned and cooperative have none unless the self-recorded data supplies enough. UAR is reported over the states present. [HUMAN: confirm against docs/reference/PROBLEM_1_BRIEF.md] |
| S1 | Split settings and exclusions | | | Proposed and implemented: speaker-independent splits per dataset, seed 1234, fractions 0.70 / 0.15 / 0.15 of speakers, stratified by gender (largest-remainder counts); the four README-flagged CREMA-D clips excluded from every split; no cross-corpus hold-out yet (TESS not downloaded). Real result and hashes in section 4. [HUMAN: confirm, then fill date and name] |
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

Label types in the labelled table (`scripts/apply_labels.py`): the state is `mapped` (an acted-emotion category mapped to a state, not a human-rated state), arousal and valence are `derived`, and distress is `proxy`. Reports must say so.

Result of applying this mapping to the real table (8,882 clips, run on 2026-12-12; the four flagged clips are still included at this stage and are excluded when the splits are made):

| Group | Clips |
|---|---|
| calm | 1,375 |
| stressed | 1,463 |
| angry | 1,463 |
| distressed | 1,463 |
| evasive, resigned, cooperative | 0 (no source data) |
| no state (happy, disgust, surprised) | 3,118 |
| distress proxy = 1 / 0 / masked | 2,926 / 4,301 / 1,655 |

## 4. Splits
- Speaker-independent; created before modelling; frozen in `data/splits/` (script: `scripts/make_splits.py`, logic in `src/vaani/data/splits.py`).
- Settings (decision S1): seed 1234; speakers split within each dataset at 0.70 / 0.15 / 0.15; stratified by gender; largest-remainder counts per gender; no speaker in more than one partition; each clip appears once; every partition has at least one speaker of each gender.
- Exclusions: the four CREMA-D clips named in the dataset README as faulty (`1076_MTI_SAD_XX`, `1076_MTI_NEU_XX`, `1064_TIE_SAD_XX`, `1064_IEO_DIS_MD`) are excluded from every split and listed with the reason in `data/splits/excluded.csv`. The README says the problem is the MP3 for three of them, and the WAV is documented as faulty only for `1076_MTI_SAD_XX`; all four are excluded to keep the rule simple (4 of 7,442 clips). No clip was excluded for duration.
- Subgroups: gender; age band with edges at 30 and 50 years (CREMA-D only, RAVDESS has no age); language (English only from the public corpora). Groups with fewer than 5 speakers are flagged and not reported as gaps.
- Held-out corpora for cross-corpus testing: none yet (TESS and EmoV-DB not downloaded). [TODO: set when downloaded; if none, say so in the report]
- Self-recorded clips (if collected) are a held-out test set only and are never used for training; their split files are not committed (`*self_recorded*` is git-ignored).

### Real result (script run on 2026-12-12)
| Dataset | Partition | Speakers | Clips | Female / male speakers |
|---|---|---|---|---|
| CREMA-D | train | 64 | 5,230 | 30 / 34 |
| CREMA-D | val | 14 | 1,148 | 7 / 7 |
| CREMA-D | test | 13 | 1,060 | 6 / 7 |
| RAVDESS | train | 16 | 960 | 8 / 8 |
| RAVDESS | val | 4 | 240 | 2 / 2 |
| RAVDESS | test | 4 | 240 | 2 / 2 |

CREMA-D clips: 5,230 + 1,148 + 1,060 = 7,438 (7,442 minus 4 excluded). RAVDESS: 1,440. Excluded clips: 4 (reason: README note).

Clips per mapped state (train / val / test), CREMA-D: calm 763 / 168 / 155; stressed 894 / 196 / 181; angry 894 / 196 / 181; distressed 892 / 196 / 181; no state 1,787 / 392 / 362. RAVDESS: calm 192 / 48 / 48; stressed, angry, distressed 128 / 32 / 32 each; no state 384 / 96 / 96.

### Known limitation: age band 50 and over
CREMA-D has only 18 speakers aged 50 or more; they fall 15 / 2 / 1 across train / val / test. Age bands below 5 speakers are flagged and are NOT reported as gaps: the 50-plus band in val (2) and test (1). Re-splitting cannot fix this (18 speakers cannot give 5 in each held-out partition at these fractions). The fairness report shows this band as "insufficient n", at most as an exploratory number on val and test pooled (3 speakers). This is also stated in DEVIATIONS_FROM_ABSTRACT.md / the limitations section. The under-30 and 30-49 bands, and gender, have at least 5 speakers in val and test (except test female 6, which is fine).

### Frozen split files (SHA-256, seed 1234)
```
excluded.csv        b9fb38aa88111498bda3eb6452f77b89a406158e3e67f2ea6a429b6c4fe92458
train_crema_d.csv   0a171a890efb0730d1689eff78eeb52fcab0497f96faf15053952f6913e09c55
val_crema_d.csv     0c8ffa2a3b50cb76a9473c98f387ed285903fed6f3de3f4a17fc4af952619c64
test_crema_d.csv    90ba680800aacd241179fa0450f7588998f5d142a1a18f92970fd1a2e844413d
train_ravdess.csv   ad35ef5d723beabc212ea23340bfd492cf98525a2dda165fd975faedef4cd1b3
val_ravdess.csv     db82a76abbe6052bccdcd09188dd9aa22de64f44d2814a643dfe378d8d4cb5e8
test_ravdess.csv    8c16b838b81a317bf956228a981514c03c8ed73c0182e5be677e62bd2e77e343
```
- Freeze date / reviewer initials: [HUMAN: fill after setting `splits.frozen: true` in `configs/data.yaml`]
  - A4a note: `configs/data.yaml` now has `splits.frozen: true`, with the comment "HUMAN-SET (2026-12-12)". The reviewer initials are still [HUMAN: fill].

## 5. Self-recorded data rules (A4a)
None has been collected for this build (`demo/scope.json`). If any is collected:
- **Consent first:** only speakers who signed the written consent form (`docs/CONSENT_FORM_TEMPLATE.md`) are recorded. The form covers anonymous IDs and the right to have recordings deleted.
- **Anonymised IDs only** (S001, S002, ...). The name-to-ID list is kept offline by the team leader (`docs/CONSENT_FORM_TEMPLATE.md`). It never enters the repository, a script, a log or a report.
- **Never in the repository:** audio under `data/self_recorded/`, and split files named `*self_recorded*` or `*selfrec*`, are git-ignored (`.gitignore`). File names must contain "self_recorded" or "selfrec".
- **Held-out test only:** self-recorded clips are never used for training or tuning (section 4).
- **Labels:** follow `docs/ANNOTATION_PROTOCOL.md`. Report Krippendorff's alpha (ordinal for arousal/valence, nominal for state) per attribute and per language, even if it is low. Krippendorff's alpha: [HUMAN: fill] (no self-labelled data exists yet).
- **Scripts:** `docs/RECORDING_SCRIPT.md`. The Hindi lines need native review before use.