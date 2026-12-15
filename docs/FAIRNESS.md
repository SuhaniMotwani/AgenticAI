# Fairness (task A3)

Tables copied verbatim from `results/reports/fairness_test.md`, written by `scripts/fairness.py` from the cached TEST predictions `outputs/a2/predictions_test.csv.gz` (from `scripts/evaluate.py --partition test --final`, run once). Do not edit the numbers by hand; re-run the script. Definitions: `src/vaani/eval/fairness.py`.

PROVISIONAL: acted speech, few speakers, clip level. Source: `outputs/a2/predictions_test.csv.gz` (TEST predictions cached by scripts/evaluate.py, run once); no model loaded, no audio read, TEST not scored again. Model: main (run1b). Distress labels are a PROXY; ONE threshold 0.5804 chosen on clean VALIDATION, applied unchanged. 95% speaker-bootstrap CIs (1000 resamples, seed 1234). Groups with fewer than 5 speakers: "insufficient data".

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

Gaps: first group minus second, 95% CI from one speaker bootstrap over both groups; "CI includes 0" is stated, nothing else is concluded. Codec condition: each condition on its own usable clips (the same 17 speakers), so its resamples are paired by speaker.

| Gap | Condition | UAR gap | CI includes 0 | Recall gap | CI includes 0 | FA gap | CI includes 0 |
|---|---|---|---|---|---|---|---|
| gender: female minus male | clean | 0.066 [-0.045 to 0.186] | yes | 0.190 [0.038 to 0.363] | no | -0.019 [-0.132 to 0.092] | yes |
| corpus: RAVDESS minus CREMA-D | clean | insufficient data | - | insufficient data | - | insufficient data | - |
| codec condition: telephony minus clean | both | -0.090 [-0.143 to -0.033] | no | -0.206 [-0.275 to -0.119] | no | -0.002 [-0.034 to 0.032] | yes |
| age band: 30-49 minus <30 | clean | 0.063 [-0.052 to 0.198] | yes | 0.115 [-0.027 to 0.281] | yes | 0.002 [-0.136 to 0.130] | yes |
| age band: >=50 minus <30 | clean | insufficient data | - | insufficient data | - | insufficient data | - |
| age band: >=50 minus 30-49 | clean | insufficient data | - | insufficient data | - | insufficient data | - |

Largest gap in distress recall (missed distress is the dangerous error): codec condition, telephony minus clean (both): -0.206 [-0.275 to -0.119]; the CI does not include 0.
## Limits

1. Few speakers: 17 test speakers in all (8 female, 9 male; age bands 6, 6 and 1; RAVDESS 4), so the intervals are wide, several groups are "insufficient data", and a CI that includes 0 does not show that there is no gap.
2. Acted emotion: actors performing emotions in short, fixed sentences, not real collection calls; distress labels are a proxy derived from acted categories, and telephony is simulated.
3. Two corpora only (CREMA-D, RAVDESS), both English; no Indian English, Hindi or other languages, so the region/language group is not attempted.
4. Gender is the binary female/male label in the corpus metadata only; no other gender categories are present, so they are not covered.
5. No skin-tone or accent data: the cached predictions carry only gender, age band, corpus and condition, so no skin-tone or accent groups are reported.
