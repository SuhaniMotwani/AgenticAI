# Self-recorded pilot: summary (aggregates only)

Pilot, acted speech, Indian-English speakers, n=4 speakers, 7 clips. Not tuned on; not a test-set result; intervals are not meaningful at this size.

Source: one run of `scripts/pilot_eval.py` on 7 clips (output kept locally in the git-ignored `outputs/pilot/`). Checkpoint sha256 (first 12): fee062aa4946. The audio, the per-clip table and the name-to-ID map are not in the repository.

## Collection and annotation protocol

- **Consent.** Each speaker read and wrote a consent line: the recording is used only for this hackathon project, will not be shared or uploaded, and can be deleted on request. Speakers have anonymised IDs (S101 to S104). The name-to-ID list is kept offline.
- **Recording.** One sentence, the same every time: "I will check my account and call you back tomorrow, I promise." Spoken in four states (calm, stressed, angry, distressed), on a phone, in a quiet room. Files named `self_recorded_<ID>_<state>.wav`.
- **Self-label.** The state each speaker intended.
- **Second label.** One person who was not the speaker listened to shuffled, renamed copies and chose one of the four states. One rater only.
- **Scoring.** The same inference path as the demo's WAV upload; the clip's prediction is the argmax of the mean state probability over its voiced windows, over the four trained states.

## Results

| Item | Value |
|---|---|
| Clips / speakers | 7 / 4 |
| Scored / unscored clips | 7 / 0 |
| Accuracy vs self-label | 0.429 |
| UAR vs self-label (chance 0.250) | 0.375 |
| Agreement, self-label vs rater | 7 of 7 clips (100%) |
| Krippendorff's alpha (nominal), self-label vs rater | 1.000 (one rater; not a validated protocol) |

Confusion matrix (rows: self-label; columns: predicted):

| self-label | calm | stressed | angry | distressed |
|---|---|---|---|---|
| calm | 0 | 0 | 2 | 0 |
| stressed | 0 | 1 | 1 | 0 |
| angry | 0 | 0 | 2 | 0 |
| distressed | 0 | 0 | 1 | 0 |

## Reading

The model called 5 of 7 clips angry, including both calm clips and the distressed clip. This indicates a domain gap between studio acted speech (CREMA-D, RAVDESS) and phone-recorded speech. No setting, threshold or normalisation was changed in response. Seven clips do not support a language or region fairness gap, and no such gap is claimed.
