# VAANI-Safe

**Listening to how it is said, not what is said, and never pushing a borrower in distress.**

During a debt-collection call, VAANI-Safe estimates the borrower's affective state from the sound of their voice alone, once per second. It uses no transcript and no words. Its outputs are:
- an arousal track and a valence track, each in [-1, +1];
- a discrete state;
- a distress probability.

A one-way safety state machine turns these into one recommended action for the human agent: continue, slow down and empathise, offer restructuring, or hand off to a human.

It was built for the **Perfios x IIT Bombay Techfest Hackathon 2026**, Theme 1 (Debt Collections), Problem 1: *Paralinguistic State Detection from Voice, Not Transcript* (`docs/reference/PROBLEM_1_BRIEF.md`).

> Every number in this README names the file it comes from. Labels marked **derived**, **proxy** or **simulated** are not human ground truth (`docs/DEVIATIONS_FROM_ABSTRACT.md`). The repository is private until final submission.

## What makes it different

- **Content-blind acoustics.** The model hears only the sound of the voice: a frozen WavLM-Base+ and 90 eGeMAPS prosodic features. No ASR or Whisper runs at inference. On the same test clips, a model that knows the exact sentence scores 0.273 UAR, near chance. The voice model scores 0.805 (`results/reports/content_invariance.md`).
- **A safety rule enforced by types and checked exhaustively.** Each state has its own typed action enum. Once distress is latched, no escalation action exists in the code. An exhaustive check of the live configuration and a 1,000-sequence fuzz found 0 escalations after distress (`docs/RESULTS_TABLE.md` section 10).
- **Honest held-out evaluation.** Speakers are split before modelling. The TEST split was scored once, against baselines B0, B1 and B1b, clean and over a simulated phone line. A matched-text content test is included.
- **Real-time on a laptop CPU.** Each update takes under 0.4 s against a 500 ms budget: a laptop latency check had a p95 of 326 ms and a max of 374 ms over 186 updates (`docs/RESULTS_TABLE.md` section 8).
- **Try to break it, live.** Demo page 8 lets you ask the safety layer for a forbidden action on a fresh state machine and run 1,000 random sequences. It reports the refusal and "violations found: 0".
- **Honest provenance on every screen.** A stamp says whether the real model, a replay or SAMPLE DATA is behind the page, so sample data is never shown as live.
- **A consented self-recorded pilot.** Four speakers recorded one sentence in the four trained states on phones; a blind rater labelled the clips and the script reports accuracy, a confusion matrix and Krippendorff's alpha. It is reported as a pilot (7 clips) and shows a phone-recording domain gap (`results/reports/pilot_selfrec_summary.md`).
- **Call-level calibration.** Thresholds set on short clips fail on whole calls: a 5% per-window false-alarm rate gives about 68% false latches over 22 windows (1 - 0.95^22). The live thresholds (0.72 and 0.85) are set at the call level on validation.

## Results snapshot

Main model (run1b), TEST split (17 held-out speakers), scored once, per clip, 95% speaker-bootstrap CIs.

| Metric | Our value | Baseline | Source |
|---|---|---|---|
| UAR, 4 trained states, clean | 0.805 [0.749-0.861] | B1 eGeMAPS + LR 0.658; B0 0.250 | `results/reports/eval_test.txt` Table 1 |
| UAR, simulated telephony | 0.715 [0.641-0.795] | B1b (telephony-augmented) 0.549 | `results/reports/eval_test.txt` Table 1 |
| CCC arousal / valence, clean (derived labels) | 0.664 / 0.375 | Mean predictor 0 | `results/reports/eval_test.txt` Table 2 |
| Content invariance: UAR on the same 776 clips | 0.805 (voice) | 0.273 (text only: sentence id) | `results/reports/content_invariance.md` |
| Same speaker, same sentence, different state: pairs told apart | 0.876 [0.840 to 0.908] | 0.000 (text only) | `results/reports/content_invariance.md` |
| Distress recall (proxy) at threshold 0.5804, clean | 0.854 at a false-alarm rate of 0.118 | n/a | `results/reports/eval_test.txt` Table 3 |
| Self-recorded Indian-English pilot, UAR (acted, phone-recorded; pilot only) | 0.375 (accuracy 0.429; 7 clips, 4 consenting speakers) | Chance 0.250 | `results/reports/pilot_selfrec_summary.md` |
| Latency per update, p95 / max (laptop CPU) | 326 ms / 374 ms | Budget 500 ms | Laptop latency check (186 updates), `docs/RESULTS_TABLE.md` section 8 |
| Escalation actions after distress | 0 | n/a | `docs/RESULTS_TABLE.md` section 10 |

**Self-recorded pilot.** Four consenting speakers (IDs S101 to S104, Indian English, acted) each said "I will check my account and call you back tomorrow, I promise" in calm, stressed, angry and distressed on a phone. One second person labelled shuffled copies blind from the four states and matched the speaker's intended label on 7 of 7 clips (Krippendorff's alpha 1.000; one rater, so not a validated protocol). The model's UAR is 0.375 and it called 5 of 7 clips angry, a domain gap between studio acted speech and phone recordings. Nothing was tuned on these clips and 7 clips support no interval. The audio is not in the repository (consent); `scripts/pilot_eval.py` reproduces the figures from a folder of such recordings and a labels file (`--dry-run` checks the files first). Source: `results/reports/pilot_selfrec_summary.md`.

Every success metric of the brief, in the brief's format (metric, value, test set, baseline), is in **`docs/RESULTS_TABLE.md`**. The fairness breakdown is in `docs/FAIRNESS.md`.

## How it works

```mermaid
flowchart LR
    A["Audio in<br/>file · microphone · browser mic · WAV upload"] --> B["16 kHz borrower channel<br/>VAD · 3 s windows, 1 s hop"]
    B --> C["Branch A<br/>WavLM-Base+ layers 3-8, frozen"]
    B --> D["Branch B<br/>90 eGeMAPS deviations from<br/>TRAIN population statistics"]
    C --> E["Fusion heads<br/>arousal · valence · 7 states (4 trained) · distress"]
    D --> E
    E --> F["EMA smoothing<br/>alpha 0.3"]
    F --> G["Safety state machine<br/>typed actions · reason codes"]
    G --> H["Audit log<br/>no audio"]
    G --> I["Local web page<br/>127.0.0.1, server-sent events"]
```

No ASR or Whisper runs anywhere at inference. Sources: `configs/model.yaml`, `configs/safety.yaml`.

```mermaid
stateDiagram-v2
    direction LR
    [*] --> NORMAL
    NORMAL --> CAUTION: smoothed distress >= 0.72
    NORMAL --> DISTRESS_LATCH: smoothed distress >= 0.85 or vulnerability flag
    CAUTION --> DISTRESS_LATCH: smoothed distress >= 0.85 or vulnerability flag
    DISTRESS_LATCH --> HANDOFF: 5 s after the latch
    note right of NORMAL: CONTINUE, SLOW_EMPATHISE
    note right of CAUTION: SLOW_EMPATHISE, OFFER_RESTRUCTURING
    note right of DISTRESS_LATCH: SLOW_EMPATHISE, HAND_OFF
    note right of HANDOFF: HAND_OFF
```

**How the safety machine works**
- **Allowed actions.** The notes on the diagram show the actions allowed in each state (`src/vaani/safety/actions.py` `ACTIONS_BY_STATE`).
- **No step down after the latch.** There is no transition down from DISTRESS_LATCH or HANDOFF. CAUTION does not relax either in the live configuration (`configs/safety.yaml` `caution_relax.enabled: false`).
- **Config only narrows.** Configuration can narrow the allowed actions but never add one.
- **Fail closed.** Low confidence, clipping, dropout, NaN or missing input put an update on the safe branch. The safe branch never lowers the state, but a rising distress signal still latches there.

**The seven states.** The brief's seven states are calm, stressed, angry, evasive, distressed, resigned and cooperative. All seven have a head. Four are trained: calm, stressed, angry and distressed. Evasive, resigned and cooperative have no public training data, so the page marks them "no training data". The mapping is in `docs/DEVIATIONS_FROM_ABSTRACT.md`.

## Quickstart (Windows, PowerShell, Python 3.11)

```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\run_demo.py
```

Then open `http://127.0.0.1:8765/`.

- **Environment check:** `.venv\Scripts\python scripts\check_env.py --profile laptop`.
- **Tests:** run the full suite with `.venv\Scripts\python -m pytest`. Run the safety proofs only with `.venv\Scripts\python -m pytest tests\test_model_check.py tests\test_fuzz.py tests\test_safety_fsm.py tests\test_safety_actions.py`.
- **Requirements files:**
  - `requirements.txt` is the laptop set: inference, the demo and the tests. It contains no ASR.
  - `requirements-offline.txt` is for training and evaluation on Kaggle. It holds Whisper, offline only; never install it in the demo environment.
- **ffmpeg** is needed only for the telephony simulation.
- **Exact versions used:** `requirements-lock.txt` (created with `.venv\Scripts\python -m pip freeze`).

## Live demo

- **Live checking, no flags:** `.venv\Scripts\python scripts\run_demo.py`, then open `http://127.0.0.1:8765/`. It needs a checkpoint (`--checkpoint`, else `models/release/`, else `models/checkpoints/run1b/seed_42/`, a folder holding `best.pt`) and the population statistics file named in `configs/model.yaml` (`baselining.population_stats_path`). Both found: the real engine with the browser microphone and WAV upload and the safety probe on; nothing is recorded. Either missing: the SAMPLE DATA fixture, with one line naming the missing file. WavLM (`microsoft/wavlm-base-plus`) must be cached once with internet on: the demo never downloads it. On a new machine run once `.venv\Scripts\python -c "from transformers import WavLMModel; WavLMModel.from_pretrained('microsoft/wavlm-base-plus')"`, then restart; if it is not cached, the no-flag start shows SAMPLE DATA and prints this command. Release weights: trained on CREMA-D (ODbL 1.0 + DbCL 1.0) and RAVDESS (CC BY-NC-SA 4.0), non-commercial research use, share-alike. Commands with an explicit `--source` are unchanged; details in `docs/DEMO.md`.
- **From a file** (played in real time): `.venv\Scripts\python scripts\run_demo.py --source engine --audio <call.wav> --checkpoint models\release --model-input population`
- **Matched-text pair** (two clips of the same sentence): add `--audio-b <second.wav>` to the line above.
- **Live microphone** (needs `sounddevice` and an input device): `.venv\Scripts\python scripts\run_demo.py --source engine --live --checkpoint models\release --model-input population`
- **Replay of a recorded session** (no model): `.venv\Scripts\python scripts\run_demo.py --source replay --session logs\demo_sessions\<name>.jsonl`
- **SAMPLE DATA fixture** (no model, synthetic scores): `.venv\Scripts\python scripts\run_demo.py --source fixture`
- **Optional flags:**
  - `--safety-probe` adds the "Try to break the safety rule" panel;
  - `--browser-input` adds the browser microphone and WAV upload;
  - `--error-page` keeps the page up with the reason when a source cannot start;
  - `--port N` changes the port.
- Audio is processed in memory and is not stored. `--record` saves only the update stream (scores, states, actions), never audio, and is refused with `--browser-input`.

**The demo page.** It is one full-screen page per section, with a page rail. Use the arrow keys, the wheel or a swipe to move between pages.

| Page | What it shows |
|---|---|
| 1 Live call | The source stamp and a latency gauge against 500 ms. A scrolling roll of the arousal, valence and distress traces. The state ribbon and a plain-language caption. The safety strip: state staircase, current action, reason codes, agent guidance, and the actions that are locked out. |
| 2 Voice map | The arousal-valence plane with a 20 s trail |
| 3 Audit trail | The current action card and the latest audit entries, each with its reason codes |
| 4 Under the hood | Stage timings, the update log, raw JSON, time per update against 500 ms, and the top feature deviations |
| 5 Same-sentence pair | Two clips of the same sentence, identified by sentence id only, scored side by side. "Try it yourself" lets you read one fixed sentence in two voices. |
| 6 Ethics | How distress becomes a human handoff, the live "Right now" state, and the ethics and fairness note |
| 7 Scope | What is done and what is not attempted (`demo/scope.json`), the limits, and a legend |
| 8 Check it yourself | Try to break the safety rule on a fresh state machine, with a 1,000-sequence fuzz. Also: what is stored, and the evidence file (`demo/evidence.json`). |

The stage checklist is `docs/DEMO_RUNBOOK.md`. Routes, the update schema and the page details are in `docs/DEMO.md`.

## Reproduce every reported number

These commands need the datasets in `data/raw/` and the trained checkpoints in `models/checkpoints/`. Neither is in the repository (`docs/DATA.md`). The flags below were read from each script's `argparse`.

| Number | Command | Output file (copy in `results/reports/`) |
|---|---|---|
| Validation UAR, CCC, distress, baselines, ablations | `.venv\Scripts\python scripts\evaluate.py` | `outputs/a2/eval_val.txt` → `results/reports/eval_val.txt` |
| TEST UAR, CCC, distress, confusion matrices, coverage | `.venv\Scripts\python scripts\evaluate.py --partition test --final` | `outputs/a2/eval_test.txt` → `results/reports/eval_test.txt` |
| Fairness by gender, age band, corpus and condition | `.venv\Scripts\python scripts\fairness.py` | `outputs/a3/fairness_test.md` → `results/reports/fairness_test.md` |
| Content invariance (text-only baseline, per sentence, matched pairs) | `.venv\Scripts\python scripts\content_invariance.py` | `outputs/a5/content_invariance.md` → `results/reports/content_invariance.md` |
| Live thresholds, from validation joined calls | `.venv\Scripts\python scripts\diagnose_demo_calls.py --settings population --out outputs\d4c\pop.json`, then `.venv\Scripts\python scripts\calibrate_joined_calls.py outputs\d4c\pop.json` | Printed proposal → `results/reports/joined_calibration_proposal.txt` |
| Call-level TEST check | `.venv\Scripts\python scripts\diagnose_demo_calls.py --heldout --splits test --settings population --out <file>.json` | `results/reports/test_heldout.json` |
| Escalation check and fuzz | `.venv\Scripts\python -m pytest tests\test_model_check.py tests\test_fuzz.py`; also demo page 8 | Test output |
| Latency per update | `.venv\Scripts\python scripts\measure_latency.py --audio <call.wav> --out results\<name>` | The reported latency figures are in `docs/RESULTS_TABLE.md` section 8 |
| Self-recorded pilot (needs your own consented recordings named `self_recorded_S101_calm.wav` etc. and a labels CSV with `file,speaker_id,self_label,rater_label`) | `.venv\Scripts\python scripts\pilot_eval.py --audio-dir <folder> --labels <labels.csv> --out-dir outputs\pilot` (add `--dry-run` to check the files first) | The pilot figures in `results/reports/pilot_selfrec_summary.md`; audio is not in the repository |

**Notes on the inputs**
- `fairness.py` and `content_invariance.py` read the TEST prediction cache that the TEST run writes (`outputs/a2/predictions_test.csv.gz`). They load no model and do not score TEST again.
- Bootstrap settings default to 1000 resamples with seed 1234 (`--n-boot`, `--seed`).

**The one-time test lock.**
- `evaluate.py --partition test --final` writes `outputs/test_used.json` and refuses a second TEST run unless `--allow-repeat` is given; it then prints a warning.
- Every setting was chosen on VALIDATION before that single run.
- The lock is a local file (`outputs/` is git-ignored), so it is not in a clone. The reported TEST numbers are from the one original run, kept in `results/reports/`, which is tracked.

## Minimum Viable map

| Minimum Viable item (brief) | Where it lives |
|---|---|
| A working system that takes an audio file or live microphone input and outputs a time-resolved arousal/valence track and a discrete state per turn | `scripts/run_demo.py` (`--audio`, `--live`, browser microphone and WAV upload); streaming engine in `src/vaani/streaming/`: one update per second with arousal, valence, state and distress, plus per-turn aggregates; demo pages 1 and 2 |
| A distress alert with a human-handoff trigger, and a decision-layer action (continue, slow down and empathise, offer a restructuring option, or hand off to a human agent) | Safety state machine, typed actions, reason codes and audit log in `src/vaani/safety/`; thresholds in `configs/safety.yaml`; demo pages 1, 3 and 6 |
| Evaluation with CCC and UAR on a speaker-independent held-out set, the content-invariance test and a fairness breakdown | `scripts/evaluate.py`, `scripts/content_invariance.py`, `scripts/fairness.py`; frozen speaker-independent splits in `data/splits/`; results in `docs/RESULTS_TABLE.md` and `docs/FAIRNESS.md` |

## Responsible design

- **Protection, never pressure.** Distress leads to slowing down and a human handoff. After the latch, the code has no escalation action to choose (`src/vaani/safety/actions.py`). Tests check this exhaustively and by fuzzing (`tests/test_model_check.py`, `tests/test_fuzz.py`).
- **DPDP Act 2023 principles.**
  - Purpose limitation: the outputs only guide how the human agent treats the borrower.
  - Data minimisation: no words are processed and no transcript is made.
  - Storage limitation: audio is processed in memory and never retained.
  - Security: the server binds to 127.0.0.1 only.
  - Transparency: demo page 8 shows what is stored (`demo/what_is_stored.json`).

  This is a prototype, not legal advice or a compliance certificate.
- **Audit trail.** Every decision is logged with its state, action and reason codes. The log holds no audio (`src/vaani/safety/audit_log.py`, `src/vaani/safety/reason_codes.py`).
- **Human oversight.**
  - The system is advisory: a human agent makes every decision.
  - The safety layer, the thresholds and the configs are human-owned and human-reviewed.
  - Every assumption is logged in `docs/ASSUMPTIONS.md`.

## Datasets, models and tools

| Dataset | Licence | Citation | Used for |
|---|---|---|---|
| CREMA-D | ODbL 1.0 (database) + DbCL 1.0 (contents) | Cao, Cooper, Keutmann, Gur, Nenkova and Verma (2014), "CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset", IEEE Transactions on Affective Computing 5(4): 377-390 | train / val / test, speaker-independent |
| RAVDESS (speech) | CC BY-NC-SA 4.0 | Livingstone and Russo (2018), PLoS ONE 13(5): e0196391 | train / val / test, speaker-independent |
| Self-recorded pilot (4 speakers, 7 clips) | Written informed consent; anonymised IDs; audio not in the repository | Team recordings | Evaluation only; never used for training or tuning |

- **No dataset audio and no pilot audio is in this repository.** The register, label mapping and splits are in `docs/DATA.md`.
- **Pretrained model and features:**
  - WavLM-Base+ (`microsoft/wavlm-base-plus`; Chen et al. (2022), IEEE Journal of Selected Topics in Signal Processing 16(6): 1505-1518);
  - eGeMAPS via openSMILE (Eyben et al. (2016), IEEE Transactions on Affective Computing 7(2): 190-202).
- **Open-source libraries:** PyTorch, Hugging Face Transformers, openSMILE and Hypothesis.
- **Tools declared** (`docs/ASSUMPTIONS.md` section 2):
  - Antigravity (AI coding assistant, paid) and its underlying AI model(s) were used to write and review code and docs under human review;
  - Claude (Anthropic's AI assistant, paid) was used for planning, review and writing support;
  - Kaggle GPU notebooks were used for training and offline evaluation.

  Neither is used at inference. The inference system runs from this repository with no closed API.
- **Originality.** The solution code is original. It uses public datasets and pretrained models under their licences.

**Release weights**
- `models/release/best.pt` is the evaluated main model, run1b. Its SHA-256 starts `fee062aa4946`, as recorded in `results/reports/eval_test.txt`.
- It was trained on CREMA-D and RAVDESS. Use it for non-commercial research only, and share alike.
- WavLM-Base+ is not in the repository; it is loaded from the local Hugging Face cache.

## Repository map

```
configs/          YAML configs (data, model, train, telephony, safety, streaming, eval); human-owned values
data/             git-ignored except data/processed/population_stats_train.json; splits/ holds the frozen split CSVs (IDs only)
demo/             the demo page (demo/web/), scenes, scope, agent guidance, ethics note, what is stored, evidence
docs/             RESULTS_TABLE, FAIRNESS, CONTENT_INVARIANCE, DATA, ASSUMPTIONS, DEVIATIONS_FROM_ABSTRACT, DEMO, DEMO_RUNBOOK, SUBMISSION_CHECKLIST
models/           git-ignored except models/release/best.pt
results/reports/  tracked copies of every evaluation, fairness and content-invariance report
outputs/          git-ignored: local run outputs and the one-time TEST lock (outputs/test_used.json)
scripts/          one script per task: data, splits, labels, statistics, train, evaluate, fairness, content invariance, calibrate, demo
src/vaani/        audio, features, models, training, safety, streaming, eval, demo
tests/            safety model check and fuzzing, splits, engine, demo, evaluation
```

**Training (offline, Kaggle GPU).** First run `scripts/make_splits.py`, `scripts/apply_labels.py` and `scripts/compute_population_stats.py`. Then run `scripts/train.py --run-name <name>`; `--tiny` is a CPU smoke test. The ablation flags are `--no-adversaries`, `--no-contrastive` and `--branch` (`src/vaani/training/train.py` `parse_args`).

## Team and licence

- **Team:** Team Solitary. Team leader: Suhani Motwani. Version control is handled by hand. AI coding assistants were used under human review.
- **Licence:** there is no LICENSE file; the repository is private until final submission. The dataset licences above (non-commercial and share-alike for RAVDESS) constrain the licence of the weights: they are offered for non-commercial research use, share-alike.