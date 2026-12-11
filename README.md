# VAANI-Safe

**Listening to how it is said, not what is said, and never pushing a borrower in distress.**

A content-blind acoustic engine that estimates a borrower's affective state from voice alone,
feeding a verifiably safe decision layer for debt-collection calls.
Built for the **Perfios x IIT Bombay Techfest Hackathon**, Theme 1 (Debt Collections),
Problem 1: *Paralinguistic State Detection from Voice, Not Transcript*.

> **Status:** Round 2 build in progress. Items marked `[TODO]` are filled in as they are completed.
> Numbers in this README come only from `results/` and are reproducible with the scripts listed below.

---

## What it does

Given an audio file or live microphone input, VAANI-Safe produces, once per second:

- **Arousal** and **valence**, each in [-1, +1]
- A **discrete state per turn**: calm, stressed, angry, evasive, distressed, resigned, cooperative (some may be merged; see `docs/DATA.md`)
- A calibrated **distress probability**
- A recommended **action**: continue · slow down and empathise · offer restructuring · hand off to a human
- Plain-language **reason codes** (for example "pitch variance up, rate down, pauses up") and an audit log
- *(Stretch)* a commitment-credibility score (0–1) for promise-to-pay segments; agent-conduct monitoring

## Why it is different

1. **Content invariance by design:** Whisper/ASR is never in the live path. Adversarial training removes word, speaker/gender/age and codec information; a supervised-contrastive loss over matched-text sets makes the sentence irrelevant.
2. **Prosody-transplant test:** a WORLD vocoder moves the pitch, energy and timing contour of an emotional clip onto a neutral clip with different words; predictions should follow the donor prosody.
3. **Within-call baselining:** each caller is compared to their own baseline instead of a global (demographically biased) normalisation.
4. **Safety verified, not asserted:** a one-way state machine in which, after distress is detected, the action type contains no escalation member. Checked by exhaustive model-checking and Hypothesis property-based fuzzing.

## Architecture (short)

```
audio → channel split → VAD → 3 s windows / 1 s hop
      → [WavLM-Base+ layers 3–8, int8 ONNX]  +  [eGeMAPS via openSMILE]
      → within-call baselining → fusion
      → arousal · valence · 7 states · distress probability
      → safety FSM: NORMAL → CAUTION → DISTRESS_LATCH → HANDOFF
      → action + reason codes + audit log → UI
```
Full details are in the technical report (architecture section).

## Repository layout

```
configs/    YAML configs (data, model, training, telephony, safety)
data/       git-ignored: raw, processed, simulated, self_recorded; splits/ holds frozen split CSVs (IDs only)
docs/       DATA.md, ANNOTATION_PROTOCOL.md, RESULTS_TABLE.md, DEVIATIONS_FROM_ABSTRACT.md
notebooks/  Kaggle notebooks (outputs cleared)
scripts/    one script per task: data, splits, telephony, train, evaluate, export, demo, reproduce
src/vaani/  audio · features · models · training · safety · streaming · eval · app
tests/      safety model-check, fuzzing, splits, windowing, metrics
results/    summary tables and figures
```

## Setup  `[TODO: confirm after first install]`

Requirements: Python 3.10 or 3.11, ffmpeg (and optionally sox), a laptop CPU for the demo; a GPU (for example Kaggle) for training.

1. Create and activate a virtual environment.
2. Install dependencies from `requirements.txt`.
3. Confirm ffmpeg is on your PATH.
4. Obtain data (see **Data**) and place it under `data/raw/`. Data is **not** included in this repository.
5. Obtain the trained model files (see **Models**) and place them in `models/`.

## Run the demo  `[TODO: fill exact commands]`

- **From a file:** `[TODO: script + example]`
- **Live microphone:** `[TODO: script + example]`
- The demo shows the live arousal/valence track, state per turn, distress alert, recommended action and reason codes, and includes a matched-text pair.
- Audio is processed in memory and is not stored.

## Reproduce the results  `[TODO]`

Each row of the results table has a script that regenerates it:

| Metric | Script | Output |
|---|---|---|
| M1/M2 CCC (arousal/valence) | `[TODO]` | `results/tables/...` |
| M3 UAR | `[TODO]` | |
| M4 content invariance + prosody transplant | `[TODO]` | |
| M5 distress recall @ stated false-alarm rate | `[TODO]` | |
| M6 fairness gaps | `[TODO]` | |
| M7 latency | `[TODO]` | |
| M8 PTP vs transcript-only baseline (stretch) | `[TODO]` or "not attempted" | |

Run the safety proofs: `[TODO: test command]` (model-check + Hypothesis fuzzing).

## Results  `[TODO]`

See `docs/RESULTS_TABLE.md`. Labels marked **derived**, **proxy** or **simulated** are not human ground truth and must be read as such.

## Data

Datasets are never committed. Sources, licences and how each is used are listed in [`docs/DATA.md`](docs/DATA.md).
Self-recorded Indian English / Hindi role-played calls were recorded only with written consent, use anonymised speaker IDs, and are not distributed.

## Models

Trained weights are not stored in this repository. Download link: `[TODO]`.

## Responsible design

- **Distress means protection and human handoff, never intensified pressure.** After distress is latched no escalation action exists in the code.
- **DPDP Act 2023 measures:** in-memory processing, no raw-audio retention, consent notice, audit log without audio, purpose limitation. This project is a prototype, not legal advice or a compliance certificate.
- **Fairness:** metrics reported by gender, age band and language/region; subgroup attributes are used only for reporting and adversarial de-biasing, never as inference inputs.
- **Advisory only:** outputs support a human agent and are never used to apply pressure.

## Limitations

Mostly acted public speech; no validation on real collection calls; Indian-language evidence is small; distress and valence/arousal labels may be proxy/derived; the within-call baseline can be unreliable if a call starts in distress or anger (the system then falls back to the safe branch). See the technical report.

## Contributing / team workflow

Version control is handled manually by team members. AI coding assistants were used for development under human review and never ran version-control commands; declared tools are listed in [`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md).

## Team

`[TODO: names and roles]`

## Acknowledgements and citations

`[TODO: cite every dataset, model and library used, with licences, e.g. WavLM, openSMILE/eGeMAPS, WORLD vocoder, CREMA-D, RAVDESS, MELD, TESS, EmoV-DB]`

## Licence

`[TODO: team decides; check dataset licences (many are non-commercial) before choosing]`