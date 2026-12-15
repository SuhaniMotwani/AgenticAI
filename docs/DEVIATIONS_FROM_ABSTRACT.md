# State mapping, design choices and assumptions

Abstract: `docs/reference/ROUND1_ABSTRACT.md`. Brief: `docs/reference/PROBLEM_1_BRIEF.md`. Each assumption below is logged in `docs/ASSUMPTIONS.md`.

## 1. State mapping

The brief defines seven states: calm, stressed, angry, evasive, distressed, resigned and cooperative (`configs/states_mapping.yaml` `target_states`). The model has a head for each of them.

**Four states are trained.** These are calm, stressed, angry and distressed. Their labels map from the acted emotion categories of CREMA-D and RAVDESS (`docs/DATA.md` section 3):

| Source label (CREMA-D / RAVDESS) | State |
|---|---|
| ANG / angry | angry |
| FEA / fearful | stressed |
| SAD / sad | distressed |
| NEU / neutral, and RAVDESS calm | calm |
| HAP / happy, DIS / disgust, RAVDESS surprised | no state (masked from the state loss; these clips still train arousal and valence) |

**Three states are merged out.** Evasive, resigned and cooperative have no source data in the public corpora (`configs/states_mapping.yaml` `uncovered_states`). Public data is insufficient for them, so:
- they are not trained;
- UAR is reported over the four trained states;
- the demo page marks them "no training data".

## 2. Design choices and assumptions

| Choice | What the build does | Where |
|---|---|---|
| Arousal and valence are derived | Arousal and valence are DERIVED from the categorical labels with a fixed mapping. CCC is measured against these derived values, not human ratings. | `docs/DATA.md` section 3; `docs/ASSUMPTIONS.md` A2 |
| Distress is a proxy | Distress is a PROXY: 1 for acted fear and sadness, 0 for neutral, calm, happy and angry, and masked for disgust and surprised. | `docs/DATA.md` decision D3; `docs/ASSUMPTIONS.md` A3 |
| The telephone condition is simulated | The audio is resampled to 8 kHz, band-limited to 300-3400 Hz, coded with G.711 (mu-law or A-law), and has pink noise added at an SNR of 10-30 dB. Results are reported for both clean and simulated telephony. | `configs/telephony.yaml`; `docs/ASSUMPTIONS.md` A4 |
| Normalisation uses training-set statistics | The eGeMAPS features are deviations from TRAIN population statistics (`data/processed/population_stats_train.json`). The model was trained this way, and the live thresholds were set this way. A within-call baseline (deviations from the caller's own running baseline) is available as the engine mode `call_baseline`. | `configs/model.yaml` `baselining`; `docs/ASSUMPTIONS.md` A17, A34, A42 |
| The text-only baseline uses sentence identifiers | CREMA-D and RAVDESS use fixed sentences, so the sentence identifier is an exact stand-in for the transcript. The text-only baseline takes the identifier as its only input. | `docs/CONTENT_INVARIANCE.md`; `docs/ASSUMPTIONS.md` A43 |
