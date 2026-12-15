# Content invariance (task A5-lite)

Tables copied verbatim from `results/reports/content_invariance.md` (a copy of `outputs/a5/content_invariance.md`, written by `scripts/content_invariance.py` from the cached TEST predictions and the TRAIN split labels). Do not edit the numbers by hand; re-run the script. Definitions: `src/vaani/eval/content_invariance.py`.

PROVISIONAL: acted speech, few speakers, clip level. Source: `outputs/a2/predictions_test.csv.gz` (TEST predictions cached by scripts/evaluate.py, run once) and the TRAIN split labels; no audio, no model, no embedding probe. Clips: the main model's clean TEST clips with a trained-state label (776 clips, 17 speakers). 95% speaker-bootstrap CIs (1000 resamples, seed 1234).

(a) Text-only baseline: the sentence id is the only input (one-hot, 14 values; CREMA-D and RAVDESS kept separate); logistic regression, C 1 fixed, class_weight balanced; fitted on 4019 TRAIN clips.

| Model (same TEST clips) | UAR (4 trained states) [95% CI] |
|---|---|
| text-only baseline (sentence id) | 0.273 [0.266 to 0.279] |
| main model (run1b, voice) | 0.805 [0.749 to 0.861] |
| chance | 0.250 |

TEST clips by sentence and true state:

| Sentence | calm | stressed | angry | distressed | total |
|---|---|---|---|---|---|
| cremad:DFA | 13 | 13 | 13 | 12 | 51 |
| cremad:IEO | 13 | 37 | 39 | 33 | 122 |
| cremad:IOM | 13 | 13 | 13 | 13 | 52 |
| cremad:ITH | 13 | 12 | 13 | 12 | 50 |
| cremad:ITS | 13 | 13 | 13 | 13 | 52 |
| cremad:IWL | 13 | 13 | 13 | 13 | 52 |
| cremad:IWW | 13 | 13 | 13 | 13 | 52 |
| cremad:MTI | 12 | 12 | 12 | 12 | 48 |
| cremad:TAI | 13 | 12 | 13 | 13 | 51 |
| cremad:TIE | 13 | 13 | 13 | 13 | 52 |
| cremad:TSI | 13 | 13 | 13 | 13 | 52 |
| cremad:WSI | 13 | 13 | 13 | 12 | 51 |
| ravdess:dogs | 7 | 15 | 16 | 10 | 48 |
| ravdess:kids | 3 | 15 | 16 | 9 | 43 |

(b) Main model UAR per CREMA-D sentence (TEST, clean):

| Sentence | UAR |
|---|---|
| cremad:DFA | 0.864 |
| cremad:IEO | 0.737 |
| cremad:IOM | 0.827 |
| cremad:ITH | 0.758 |
| cremad:ITS | 0.808 |
| cremad:IWL | 0.885 |
| cremad:IWW | 0.788 |
| cremad:MTI | 0.771 |
| cremad:TAI | 0.761 |
| cremad:TIE | 0.769 |
| cremad:TSI | 0.827 |
| cremad:WSI | 0.766 |

Across CREMA-D sentences: min 0.737, max 0.885, standard deviation 0.044 (population, ddof 0).

Matched pairs: same speaker, same sentence, different true states.

| Groups (speaker x sentence) | Pairs | Speakers | Main model: fraction of pairs with different predicted states [95% CI] | Text-only baseline: same fraction |
|---|---|---|---|---|
| 163 | 1644 | 17 | 0.876 [0.840 to 0.908] | 0.000 |

## What the numbers show

1. On the same 776 clean TEST clips, the sentence id alone gives a UAR of 0.273 [0.266 to 0.279] (chance 0.250); the main model, from the voice, gives 0.805 [0.749 to 0.861].
2. In TEST, every sentence (12 CREMA-D, 2 RAVDESS) occurs with all four trained states (table above).
3. The main model's UAR per CREMA-D sentence ranges from 0.737 to 0.885, with a standard deviation of 0.044.
4. Across 1644 pairs of clips with the same speaker and sentence but different true states, the main model's predicted states differ in 0.876 [0.840 to 0.908] of pairs; the text-only baseline's predictions never differ (0.000).
