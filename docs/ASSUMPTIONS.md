# ASSUMPTIONS.md — assumptions and declared tools

Official rule: where something is unspecified, make a reasonable assumption and state it in the report. Log each assumption here the moment it is made; the report copies from this file.

## 1. Assumptions
| # | Date | Assumption | Why it was needed | Effect on results/claims |
|---|---|---|---|---|
| A1 | | Public emotional-speech corpora (acted) stand in for real collection calls | No real data allowed or provided | Real-call performance unvalidated |
| A2 | | Arousal/valence for category-only corpora are derived from a documented mapping | IEMOCAP/MSP-Podcast not available in time | A/V CCC on those corpora is "derived" |
| A3 | | "Distress" is defined from proxies and role-played hardship calls | No public distress ground truth | Distress metrics are "proxy" |
| A4 | | Telephony is simulated (8 kHz, 300–3,400 Hz, codec, noise) | No real telephony audio | Real lines may differ |
| A5 | | PTP outcomes (stretch) are simulated | No real payment outcomes | Stretch result is indicative only |
| A6 | | Borrower and agent are on separate channels in demo calls | Diarisation out of scope | Mono calls not supported unless stated |
| A7 | 2026-12-12 | Streaming engine: mono input is treated as borrower-only (no agent channel; turns split by borrower silence gaps alone) | No diarisation (see A6) | Turn boundaries on mono calls are approximate; agent speech on a mono line would be scored as borrower |
| A8 | 2026-12-12 | Streaming engine: silence, bad audio and any per-update error send the FSM its safe-branch input (protective action, state never lowered) | Fail-closed rule (PROJECT_GUIDE 3.4, P5.3) | While the borrower is silent the recommended action in NORMAL is SLOW_EMPATHISE, not CONTINUE |
| A9 | 2026-12-12 | The FSM receives the smoothed per-update distress probability; per-turn aggregates are reported alongside, not fed to the FSM | safety.yaml says the FSM gets the "already-smoothed probability"; a latch must not wait for a turn to end | Turn-level state is for the UI/report only (human may change this) |
| A10 | 2026-12-12 | VAD is a placeholder energy threshold (audio/vad.py) until Silero/webrtcvad is chosen | Neither is installed or decided | VAD quality unvalidated; threshold is a config value (null) |
| A11 | 2026-12-12 | Reason codes use only features on the caller's own baseline (not missing, not on population fallback) | reason_codes.py describes deviations from the caller's baseline | No reason codes during roughly the first min_voiced_s of voiced speech |
| A12 | 2026-12-12 | Recording script uses the brief's seven state names (configs/states_mapping.yaml target_states is still null); "distressed" means financial hardship only | Names needed before target_states is set | If states are merged/renamed later, the script and its test must be updated (the test checks against the config once it is set) |
| A13 | 2026-12-12 | Metadata table (scripts/build_metadata.py): loaders run strict; files the loaders report as errors or reject are left out of the table and only counted; flagged clips stay in with flags joined by " \| "; state and split stay empty until P1.3/P1.4; gender and age are summarised per speaker | P1.2 asks for one table with no silent exclusion of flagged clips and no guessed labels or splits | An undocumented file name stops the build (exit 1); exclusion of flagged clips must be a later, documented rule |
| A14 | 2026-12-12 | Labelled table (scripts/apply_labels.py): label_type_arousal/valence = "derived" and label_type_distress = "proxy" on every row, also where distress is masked (its distress_available is false); label_type_state = "mapped" where a state exists, empty where masked (P1.3 follow-up: the state is a mapped acted-emotion category, not a human-rated state) | P1.3 asks for these exact columns | Reports must not present state results as agreement with human-rated states |
| A15 | 2026-12-12 | Splits (scripts/make_splits.py): largest remainder is applied per stratum (gender), so totals are sums of strata (RAVDESS 12+12 -> 16/4/4, not 17/4/3); ties go train, val, test; one numpy generator per dataset seeded with data.yaml seed; every flagged clip is excluded; a speaker whose clips are all excluded is in no partition; split files this run would not replace (stale) block writing even with --force; missing gender is its own stratum value | P1.4 asks for stratified largest-remainder counts and all-or-nothing writes | Partition totals can differ by a speaker or two from the unstratified rule; a stale file must be removed by hand |
| A16 | 2026-12-12 | Training pipeline (training/pipeline.py): inverse-frequency class weights w_s = N / (K n_s) on TRAIN only (uncovered states 1.0); run seed must be one of train.yaml seeds; train clips with no state (never yielded by the matched-text sampler) are added in extra seeded batches of batch_size so their A/V/distress losses count; a padded tail window covers the end of a clip; non_real = label_type != "real"; codec adversary target only for augmented clips; waveforms read from the raw dataset folder and resampled in memory (no processed-audio column exists) | P1.x pipeline prompt; existing sampler and cache cannot be changed | Weight scale, extra batches and the codec class list are open to review |
| A17 | 2026-12-13 | Training Branch B (src/vaani/training/feature_provider.py) is computed per window with a FRESH within-call baseline, i.e. the population-statistics fallback (as for the first scored window of a live call); unvoiced / no-audio windows get z = 0, missing = 1, voiced = 0; padded windows are analysed on their real samples only; the inference audio-quality gate is not applied | One training window cannot complete the ~10 s warm-up; safety.yaml audio_quality values are human-owned and null | The model never sees caller-baselined deviations during training, while inference uses them after min_voiced_s of voiced speech (train/inference mismatch to evaluate); population statistics are from TRAIN clean audio only |
| A18 | | [add more] | | |

## 2. Declared tools (paid, closed, or AI-assisted)
| Tool | Used for | In the core solution at inference? |
|---|---|---|
| Antigravity + underlying AI model(s) | Writing/reviewing code and docs during development | No |
| [add any other paid/closed API, e.g. for data generation] | | No |

Open-source components used (cite in the report): WavLM, openSMILE/eGeMAPS, Whisper (offline only), WORLD/pyworld, ONNX Runtime, Hypothesis, etc.
