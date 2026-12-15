# Results summary table

Every number on this page is copied from the file named next to it. Nothing was re-computed for this page.

- **Model.** The main model is run1b. Every TEST number comes from one run of `scripts/evaluate.py --partition test --final`. Settings and thresholds were chosen on VALIDATION only.
- **Test set.** The TEST split is speaker-independent: 17 held-out speakers (13 CREMA-D, 4 RAVDESS). It is scored per clip, with CREMA-D and RAVDESS pooled.
- **Confidence intervals.** 95% speaker-level bootstrap intervals (1000 resamples, seed 1234).
- **Two conditions.** "Clean" is the original audio. "Telephony" is the same audio sent through a simulated phone channel: 8 kHz, 300-3400 Hz, G.711, noise.
- **Labels.** The states are mapped from acted emotion categories. Arousal and valence are DERIVED from those categories. Distress is a PROXY: acted fear and sadness. See `docs/DATA.md` section 3.

## Success metrics (problem-statement format)

| Metric | Our value | Test set used | Baseline value |
|---|---|---|---|
| CCC arousal, clean | 0.664 [0.597-0.726] | TEST, clean, 17 held-out speakers | Mean predictor: CCC = 0 by construction |
| CCC arousal, telephony | 0.648 [0.578-0.722] | TEST, simulated telephony, 17 held-out speakers | Mean predictor: CCC = 0 by construction |
| CCC valence, clean | 0.375 [0.307-0.436] | TEST, clean, 17 held-out speakers | Mean predictor: CCC = 0 by construction |
| CCC valence, telephony | 0.232 [0.196-0.265] | TEST, simulated telephony, 17 held-out speakers | Mean predictor: CCC = 0 by construction |
| UAR, 4 trained states, clean | 0.805 [0.749-0.861] | TEST, clean, 776 clips with a trained-state label | B0 majority class 0.250; B1 eGeMAPS + LR 0.658 [0.593-0.725]; B1b eGeMAPS + LR, telephony-augmented 0.607 [0.545-0.670] |
| UAR, 4 trained states, telephony | 0.715 [0.641-0.795] | TEST, simulated telephony, 570 clips with a trained-state label | B0 0.250; B1 0.422 [0.367-0.484]; B1b 0.549 [0.474-0.627] |
| Content invariance: voice model against a text-only model on the same clips | Main model UAR 0.805 [0.749 to 0.861]. Per CREMA-D sentence, the main model's UAR ranges from 0.737 to 0.885 (SD 0.044). Matched pairs (same speaker, same sentence, different true state): 0.876 [0.840 to 0.908] of 1644 pairs get different predicted states | The same 776 clean TEST clips, 17 speakers; matched pairs: 163 speaker-sentence groups | Text-only model (the sentence identifier is its only input): UAR 0.273 [0.266 to 0.279], chance 0.250. Matched pairs predicted differently: 0.000 |
| Incremental predictive power over a transcript-only baseline on PTP-kept (stretch) | not attempted | - | - |
| Distress recall at a stated false-alarm rate, clean | Recall 0.854 [0.751-0.940] at a false-alarm rate of 0.118 [0.065-0.176] (threshold 0.5804, chosen on validation); AUROC 0.941 [0.913-0.967] | TEST, clean, 398 distress / 587 non-distress clips | n/a: B0, B1 and B1b output states only |
| Distress recall at a stated false-alarm rate, telephony | Recall 0.648 [0.517-0.802] at a false-alarm rate of 0.115 [0.070-0.169] (same threshold 0.5804); AUROC 0.871 [0.834-0.918] | TEST, simulated telephony, 219 distress / 537 non-distress clips | n/a: B0, B1 and B1b output states only |
| Fairness gap by gender (female minus male) | UAR 0.066 [-0.045 to 0.186]; distress recall 0.190 [0.038 to 0.363]; false-alarm rate -0.019 [-0.132 to 0.092] | TEST, clean, 8 female and 9 male speakers | n/a |
| Fairness gap by age band (30-49 minus <30) | UAR 0.063 [-0.052 to 0.198]; distress recall 0.115 [-0.027 to 0.281]; false-alarm rate 0.002 [-0.136 to 0.130]. The >=50 band has 1 speaker: insufficient data | TEST, clean, CREMA-D, 6 + 6 speakers | n/a |
| Fairness gap by region or language | not attempted: English-only data | - | - |
| Streaming latency per update | D4: p95 326 ms, max 374 ms. D5, end to end: p95 280 ms, max 323 ms | D4: 186 updates on a laptop CPU. D5: one 20 s call, 17 windows, laptop CPU | Budget: 500 ms per update |
| Escalation actions after distress is latched | 0 in the exhaustive check of the live configuration (486,000 single steps, 20,736 four-step sequences). 0 in a 1,000-sequence fuzz | Every input combination of the safety state machine under `configs/safety.yaml` | n/a |

**Where each row comes from**

| Rows | Source |
|---|---|
| CCC | `results/reports/eval_test.txt` Table 2 |
| UAR and baselines | `results/reports/eval_test.txt` Table 1 |
| Clip counts | `results/reports/eval_test.txt` COVERAGE; telephony state-labelled count from `results/reports/fairness_test.md` |
| Content invariance | `results/reports/content_invariance.md` |
| Distress | `results/reports/eval_test.txt` Table 3 |
| Fairness | `results/reports/fairness_test.md` |
| Latency, D4 | The team lead's D4 report |
| Latency, D5 | `docs/DEMO.md` "Measured delay" |
| Escalation, exhaustive check | The team lead's live-configuration check (figures supplied for this document; not saved to a file) |
| Escalation, fuzz | `docs/DEMO.md` D6-3: seed 0, 1000 sequences, page 8 "Check it yourself" |

## 1. State UAR (4 trained states), per clip [95% CI]

The paired change is telephony minus clean, measured on the clips usable in both conditions:
- validation: 1147 clips, 18 speakers;
- test: 926 clips, 17 speakers.

| Model | Validation (used to choose settings): clean | telephony | paired change | Test (held out, scored once): clean | telephony | paired change |
|---|---|---|---|---|---|---|
| B0 majority class | 0.250 | 0.250 | 0.000 | 0.250 | 0.250 | 0.000 |
| B1 eGeMAPS + LR (clean training) | 0.678 [0.630-0.725] | 0.514 [0.475-0.548] | -0.148 [-0.199 to -0.108] | 0.658 [0.593-0.725] | 0.422 [0.367-0.484] | -0.200 [-0.285 to -0.135] |
| B1b eGeMAPS + LR (telephony-augmented) | 0.675 [0.634-0.714] | 0.610 [0.572-0.652] | -0.047 [-0.088 to -0.010] | 0.607 [0.545-0.670] | 0.549 [0.474-0.627] | -0.028 [-0.070 to 0.015] |
| abl_b_only (eGeMAPS branch only) | 0.667 [0.613-0.719] | 0.613 [0.571-0.656] | -0.027 [-0.066 to 0.010] | 0.620 [0.557-0.680] | 0.551 [0.459-0.655] | -0.049 [-0.089 to -0.007] |
| abl_a_only (WavLM branch only) | - | - | - | 0.827 [0.779-0.877] | 0.710 [0.640-0.788] | -0.098 [-0.140 to -0.058] |
| abl_no_contrastive | - | - | - | 0.796 [0.736-0.854] | 0.702 [0.625-0.785] | -0.072 [-0.108 to -0.033] |
| abl_no_adv (no adversaries) | 0.774 [0.726-0.817] | 0.737 [0.698-0.778] | -0.030 [-0.061 to 0.002] | 0.808 [0.747-0.865] | 0.703 [0.624-0.789] | -0.080 [-0.125 to -0.035] |
| **run1b (main)** | 0.776 [0.727-0.820] | 0.751 [0.710-0.797] | -0.020 [-0.050 to 0.011] | 0.805 [0.749-0.861] | 0.715 [0.641-0.795] | -0.077 [-0.121 to -0.037] |

**Sources**
- Validation: `results/reports/eval_val.txt`, Tables 1 and 4.
- Test: `results/reports/eval_test.txt`, Tables 1 and 4.
- B0's CIs are [0.250-0.250] in both files.
- "-": `results/reports/eval_val.txt` was written before the abl_a_only and abl_no_contrastive checkpoints existed and lists them as "pending".

## 2. Arousal and valence CCC, per clip (labels DERIVED) [95% CI]

| Model | Condition | Validation: CCC arousal | Validation: CCC valence | Test: CCC arousal | Test: CCC valence |
|---|---|---|---|---|---|
| abl_b_only | clean | 0.630 [0.565-0.694] | 0.180 [0.136-0.227] | 0.585 [0.532-0.645] | 0.202 [0.135-0.268] |
| abl_b_only | telephony | 0.594 [0.523-0.658] | 0.069 [0.041-0.099] | 0.588 [0.525-0.654] | 0.107 [0.054-0.163] |
| abl_a_only | clean | - | - | 0.657 [0.599-0.713] | 0.385 [0.325-0.438] |
| abl_a_only | telephony | - | - | 0.638 [0.573-0.706] | 0.244 [0.202-0.283] |
| abl_no_contrastive | clean | - | - | 0.668 [0.602-0.732] | 0.375 [0.306-0.434] |
| abl_no_contrastive | telephony | - | - | 0.643 [0.564-0.725] | 0.205 [0.171-0.238] |
| abl_no_adv | clean | 0.679 [0.623-0.732] | 0.364 [0.317-0.420] | 0.668 [0.601-0.731] | 0.386 [0.317-0.445] |
| abl_no_adv | telephony | 0.657 [0.604-0.704] | 0.243 [0.204-0.284] | 0.646 [0.567-0.728] | 0.214 [0.180-0.246] |
| **run1b (main)** | clean | 0.689 [0.625-0.748] | 0.355 [0.306-0.411] | 0.664 [0.597-0.726] | 0.375 [0.307-0.436] |
| **run1b (main)** | telephony | 0.684 [0.632-0.734] | 0.257 [0.216-0.302] | 0.648 [0.578-0.722] | 0.232 [0.196-0.265] |

**Sources**
- Validation: `results/reports/eval_val.txt` Table 2.
- Test: `results/reports/eval_test.txt` Table 2.
- "-" means pending in `eval_val.txt` (section 1).
- The baselines B0, B1 and B1b have no arousal, valence or distress output.
- A predictor that always outputs the mean has CCC = 0 by construction.

## 3. Distress (PROXY), main model, at the validation threshold 0.5804, per clip [95% CI]

- There is one threshold, chosen on clean validation clips at a 5% false-alarm rate.
- It is applied unchanged to both conditions and to test; it was not re-chosen on test.
- The clip score is the highest raw window distress.

| Partition | Condition | Distress 1 / 0 clips | Recall | False-alarm rate | AUROC |
|---|---|---|---|---|---|
| Validation (used to choose settings) | clean | 433 / 631 | 0.661 [0.558-0.754] | 0.049 [0.026-0.078] | 0.932 [0.898-0.958] |
| Validation (used to choose settings) | telephony | 324 / 603 | 0.568 [0.492-0.649] | 0.061 [0.032-0.095] | 0.911 [0.882-0.937] |
| Test (held out, scored once) | clean | 398 / 587 | 0.854 [0.751-0.940] | 0.118 [0.065-0.176] | 0.941 [0.913-0.967] |
| Test (held out, scored once) | telephony | 219 / 537 | 0.648 [0.517-0.802] | 0.115 [0.070-0.169] | 0.871 [0.834-0.918] |

**Sources:** validation `results/reports/eval_val.txt` Table 3; test `results/reports/eval_test.txt` Table 3.

## 4. Content invariance (TEST, clean, same clips for both models)

| Model (776 clean TEST clips, 17 speakers) | UAR (4 trained states) [95% CI] |
|---|---|
| Text-only baseline (sentence identifier only, logistic regression, fitted on 4019 TRAIN clips, 14 sentence ids) | 0.273 [0.266 to 0.279] |
| Main model (run1b, voice) | 0.805 [0.749 to 0.861] |
| Chance | 0.250 |

| Main model UAR per CREMA-D sentence | Value |
|---|---|
| Minimum (cremad:IEO) | 0.737 |
| Maximum (cremad:IWL) | 0.885 |
| Standard deviation across the 12 sentences | 0.044 |

| Matched pairs: groups (speaker x sentence) | Pairs | Speakers | Main model: fraction with different predicted states [95% CI] | Text-only: same fraction |
|---|---|---|---|---|
| 163 | 1644 | 17 | 0.876 [0.840 to 0.908] | 0.000 |

**Source:** `results/reports/content_invariance.md`, which has the per-sentence table and the clip counts by sentence and state. The method is in `docs/CONTENT_INVARIANCE.md`.

## 5. Main model confusion matrix, TEST, clean, per clip (rows true, columns predicted)

| True \ predicted | calm | stressed | angry | distressed | untrained head | Recall [95% CI] |
|---|---|---|---|---|---|---|
| calm | 134 | 4 | 6 | 21 | 0 | 0.812 [0.710-0.899] |
| stressed | 0 | 145 | 12 | 50 | 0 | 0.700 [0.586-0.810] |
| angry | 8 | 8 | 193 | 4 | 0 | 0.906 [0.871-0.942] |
| distressed | 9 | 26 | 3 | 153 | 0 | 0.801 [0.655-0.913] |

**Sources:** counts from `results/reports/eval_test.txt` Table 6 (main (run1b), clean); per-class recall from `results/reports/eval_test.txt` Table 1 (main (run1b), clean, pooled).

## 6. Coverage

| | Validation | Test |
|---|---|---|
| Clips in the split | 1388 | 1300 |
| Clean: usable / dropped (no voiced window) | 1315 / 73 | 1218 / 82 |
| Telephony: usable / dropped (no voiced window) | 1147 / 241 | 926 / 374 |
| Clean windows: used / dropped as unvoiced | 1662 / 172 | 1657 / 191 |
| Telephony windows: used / dropped as unvoiced | 1423 / 411 | 1212 / 636 |
| Speakers (CREMA-D + RAVDESS) | 18 (14 + 4) | 17 (13 + 4) |
| Clean clips with a trained-state label | 837 | 776 |
| Clean clips with a distress label / masked | 1064 / 251 | 985 / 233 |
| Clips usable in both conditions (paired) | 1147 (18 speakers) | 926 (17 speakers) |

**Sources:** `results/reports/eval_val.txt` and `results/reports/eval_test.txt`, section COVERAGE.

- A clip is dropped when it has no voiced window.
- A clip has no trained-state label when its acted emotion maps to no trained state (happy, disgust, surprised).
- Distress is masked for disgust and surprised (`docs/DATA.md` section 3).

## 7. Call-level check (joined calls, live thresholds)

- **Live thresholds:** caution_enter 0.72 and distress_latch 0.85.
- **How they were chosen:** a human chose them on VALIDATION joined calls, from `results/reports/joined_calibration_proposal.txt` (alpha 0.3).
- **Joined calls:** each joined call is 4 neutral lead-in sentences followed by 4 target sentences, about 22 windows, with population model input.
- **Test run:** 13 TEST speakers (CREMA-D), 65 calls, run once.

| Call type | Validation: entered CAUTION or above | Validation: latched | Test: entered CAUTION or above | Test: latched |
|---|---|---|---|---|
| neutral | 19% | 10% | 17 of 39 | 4 of 39 |
| fear | 86% | 71% | 11 of 13 | 9 of 13 |
| sad | 93% | 64% | 12 of 13 | 10 of 13 |

**Test (held out, run once), with 95% CIs.** The CIs and medians are from the D4e on-screen report, not saved in `test_heldout.json`; the counts are from that file.

| Call type | Entered CAUTION or above [95% CI] | Latched [95% CI] | Median time to the latch |
|---|---|---|---|
| neutral (39 calls) | 43.6% [20.5, 66.7] | 10.3% [0.0, 25.6] | - |
| fear (13 calls) | 84.6% [61.5, 100.0] | 69.2% [46.2, 92.3] | 5.3 s after the target started |
| sad (13 calls) | 92.3% [76.9, 100.0] | 76.9% [53.8, 100.0] | 5.4 s after the target started |

**Sources**
- Validation: `results/reports/joined_calibration_proposal.txt`, alpha 0.3, the lines "caution <= 20% neutral" and "latch <= 10% neutral". These were measured at the proposal values 0.715 and 0.847.
- Test counts: the per-call fields of `results/reports/test_heldout.json`. A call counts as "CAUTION or above" when `first_caution_s` is set, and as "latched" when `first_latch_s` is set (`scripts/diagnose_demo_calls.py` `heldout()`).

## 8. Latency per update (budget 500 ms)

| Check | What it measured | Median | 95th percentile | Max | Source |
|---|---|---|---|---|---|
| D4, 186 updates | Time per update on a laptop CPU | 238 ms | 326 ms | 374 ms | The team lead's D4 report |
| D5, 17 windows | The engine's own `latency_ms`: processing time of each update | 232 ms | 266 ms | not in `docs/DEMO.md` | `docs/DEMO.md` "Measured delay" |
| D5, 17 windows | From the chunk that completes a window to the update on `/events` (engine plus server) | 235 ms | 280 ms | 323 ms | `docs/DEMO.md` "Measured delay" |
| D5, 1 window | First window of a fresh server (model warm-up) | 1067 ms (one value) | - | - | `docs/DEMO.md` "Measured delay" |

D5 setup: a development laptop and the real checkpoint on its CPU. One 20 s demo call was POSTed in real time in 0.1 s chunks.

## 9. Fairness (copied from `results/reports/fairness_test.md`)

Main model (run1b), TEST, per clip. The distress threshold is 0.5804, from clean validation. Groups with fewer than 5 speakers show "insufficient data".

| Group | Condition | Speakers | Clips (state-labelled / distress-labelled) | State UAR (4 states) | Distress recall | False-alarm rate |
|---|---|---|---|---|---|---|
| gender: female | clean | 8 | 572 (362 / 461) | 0.840 [0.777 to 0.909] | 0.953 [0.926 to 0.981] | 0.107 [0.036 to 0.202] |
| gender: male | clean | 9 | 646 (414 / 524) | 0.774 [0.690 to 0.862] | 0.763 [0.603 to 0.914] | 0.126 [0.066 to 0.208] |
| corpus: CREMA-D | clean | 13 | 1044 (685 / 865) | 0.790 [0.728 to 0.851] | 0.842 [0.731 to 0.942] | 0.124 [0.067 to 0.190] |
| corpus: RAVDESS | clean | 4 | 174 (91 / 120) | insufficient data | insufficient data | insufficient data |
| codec condition: clean | both | 17 | 1218 (776 / 985) | 0.805 [0.749 to 0.861] | 0.854 [0.751 to 0.940] | 0.118 [0.065 to 0.176] |
| codec condition: telephony | both | 17 | 926 (570 / 756) | 0.715 [0.641 to 0.795] | 0.648 [0.517 to 0.802] | 0.115 [0.070 to 0.169] |
| age band: <30 | clean | 6 | 471 (308 / 390) | 0.769 [0.680 to 0.847] | 0.825 [0.679 to 0.944] | 0.131 [0.059 to 0.234] |
| age band: 30-49 | clean | 6 | 491 (323 / 407) | 0.832 [0.744 to 0.924] | 0.940 [0.885 to 0.982] | 0.133 [0.050 to 0.238] |
| age band: >=50 | clean | 1 | 82 (54 / 68) | insufficient data | insufficient data | insufficient data |
| age band: missing (no age in metadata) | clean | 4 | 174 (91 / 120) | insufficient data | insufficient data | insufficient data |

| Gap | Condition | UAR gap | CI includes 0 | Recall gap | CI includes 0 | FA gap | CI includes 0 |
|---|---|---|---|---|---|---|---|
| gender: female minus male | clean | 0.066 [-0.045 to 0.186] | yes | 0.190 [0.038 to 0.363] | no | -0.019 [-0.132 to 0.092] | yes |
| corpus: RAVDESS minus CREMA-D | clean | insufficient data | - | insufficient data | - | insufficient data | - |
| codec condition: telephony minus clean | both | -0.090 [-0.143 to -0.033] | no | -0.206 [-0.275 to -0.119] | no | -0.002 [-0.034 to 0.032] | yes |
| age band: 30-49 minus <30 | clean | 0.063 [-0.052 to 0.198] | yes | 0.115 [-0.027 to 0.281] | yes | 0.002 [-0.136 to 0.130] | yes |
| age band: >=50 minus <30 | clean | insufficient data | - | insufficient data | - | insufficient data | - |
| age band: >=50 minus 30-49 | clean | insufficient data | - | insufficient data | - | insufficient data | - |

The full report and the method are in `docs/FAIRNESS.md`.

## 10. Safety rule: no escalation after distress

- **Escalation actions:** CONTINUE and OFFER_RESTRUCTURING (`src/vaani/safety/actions.py`).
- **After the latch:** in DISTRESS_LATCH and HANDOFF the typed action sets hold only SLOW_EMPATHISE and HAND_OFF.

| Check | Inputs | Escalation actions after distress | Source |
|---|---|---|---|
| Exhaustive check, live configuration | 486,000 single steps; 20,736 four-step sequences | 0 | The team lead's live-configuration check (figures supplied for this document; not saved to a file) |
| Fuzz, fixed seed 0 | 1,000 sequences | 0 | `docs/DEMO.md` D6-3; runs on demo page 8, "Check it yourself" |
| Exhaustive check in the test suite (the test configurations) | 993,600 single-step cases; 30,000 length-4 sequences | 0 (the test fails on any) | `tests/test_model_check.py`, counts quoted in `docs/DEMO.md` |

## Limitations

- **Language and region.** There is no evaluation on an Indian language or on Indian English, so no region or language gap can be reported.
- **Annotation.** There is no self-recorded set. The annotation protocol (`docs/ANNOTATION_PROTOCOL.md`) was therefore not applied, and there is no inter-annotator agreement.
- **Stretch metrics.** There is no commitment-credibility score and no PTP metric (stretch).
