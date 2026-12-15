# DEMO.md: local demo (D1 backend, D2 frontend, D3 lower sections and presenter controls)

A small local server streams one JSON object per streaming-engine update to a browser page,
"the call room" (`demo/web/`). If `demo/web/index.html` is missing, `/` serves a built-in
placeholder that prints the raw update stream.

- Code:
  - `src/vaani/demo/adapter.py` (update schema, producers, recorder);
  - `src/vaani/demo/server.py` (HTTP server and command line);
  - the thin wrapper `scripts/run_demo.py`;
  - the page: `demo/web/` (plain HTML, CSS and ES modules, no build step; section 5);
  - two human-edited files: `demo/scenes.json` (presenter scenes, section 6) and `demo/scope.json` (what is in and out of scope, shown in section 7 of the page exactly as written).
- Tests:
  - `tests/test_demo_adapter.py` (backend);
  - `tests/test_demo_diagnostics.py` (engine diagnostics, and "engine" scenes);
  - `tests/test_demo_web_static.py` (frontend, `?source=fixture`, scenes and scope). All inputs are synthetic and generated in code.
- Python standard library plus packages already in `requirements.txt`. No new package.

## 1. Running it

Run these from the repo root with the project `.venv`, then open `http://127.0.0.1:8765/`.

**No `--source` (UI2, the live-checking default):** `.venv\Scripts\python scripts\run_demo.py`
- The checkpoint is searched in this order: `--checkpoint` if given (it must hold `best.pt`; it is never swapped for another folder), then `models/release/`, then `models/checkpoints/run1b/seed_42/`. A folder counts when it holds `best.pt`.
- The engine also needs the population statistics file that `configs/model.yaml baselining.population_stats_path` names (currently `data/processed/population_stats_train.json`; `scripts/compute_population_stats.py` writes it from the TRAIN split). The config is only read.
- **Both found:** the real engine with `--browser-input`, `--model-input population` and `--safety-probe`. Recording stays off: the default never sets `--record`. The page opens on the live-checking page (page 1, the microphone and WAV upload controls), and the stamp is the one the server already sends for that source.
- **Either missing:** the SAMPLE DATA fixture, exactly as `--source fixture`. The terminal prints one line, and page 1 shows one line, naming the missing file and where to put it. Sample data is never shown as live.
- The console prints `open this in a browser: http://127.0.0.1:8765/` (or the `--port` given). No browser is opened automatically.
- UI2b: after the checkpoint and the statistics file, the no-flag start checks (without loading anything; `HF_HUB_CACHE`, else `HF_HOME`/hub) that WavLM's `config.json` and a weights file are in the cache. If not, it starts the SAMPLE DATA fixture and prints, on the console and on page 1: "WavLM is not cached. With internet on, run once: ... then restart." Tests: `tests/test_demo_default_start_wavlm.py`.
- WavLM (`microsoft/wavlm-base-plus`) must be in the local Hugging Face cache. The demo never downloads it (see "What the `engine` source needs"), so cache it once with internet on (`docs/DEMO_RUNBOOK.md`, "Once, the day before").
- Release weights: trained on CREMA-D (ODbL 1.0 + DbCL 1.0) and RAVDESS (CC BY-NC-SA 4.0); for non-commercial research use, share-alike.
- Every command with an explicit `--source` (the table below, the stage commands in `docs/DEMO_RUNBOOK.md`) behaves exactly as before.
- Code: `src/vaani/demo/default_start.py`; tests: `tests/test_demo_default_start.py` (argument resolution only, no model).

| Source | Command | Loads a model? | On screen |
|---|---|---|---|
| `fixture` | `python scripts/run_demo.py --source fixture` | no | **SAMPLE DATA** banner |
| `fixture`, two clips | `... --source fixture --fixture-pair` | no | **SAMPLE DATA** |
| `engine`, file | `... --source engine --audio <call.wav> --checkpoint models/checkpoints/<run>/seed_42` | yes | engine output |
| `engine`, matched-text pair | `... --audio <a.wav> --audio-b <b.wav> --checkpoint ...` | yes | two clips side by side |
| `engine`, microphone | `... --source engine --live --checkpoint ...` | yes | engine output |
| `engine`, browser microphone or WAV upload (D5) | `... --source engine --browser-input --checkpoint ...` (add `--audio <call.wav>` to keep a file session too) | yes | engine output (section 5b) |
| `replay` | `... --source replay --session logs/demo_sessions/<name>.jsonl` | no | as recorded (a recorded sample stays **SAMPLE DATA**) |

**Options**
- `--record [NAME.jsonl]` saves the session while it runs.
  - A bare name goes under `logs/demo_sessions/` (git-ignored). With no name, a timestamped file is created there.
  - An existing file is never overwritten.
  - A recorded session cannot be restarted from the page, because that would need a new file.
- `--realtime` / `--no-realtime`: updates are paced as they would arrive live. Pacing is on by default.
- `--diagnostics` / `--no-diagnostics` (engine source): the engine's measurement-only extras (per-stage timings, the baseline warm-up flag and the top deviations, see section 3). On by default in the demo. The engine's own default is off. They never reach the safety layer, and with them on or off every state, action, reason code and audit entry is identical (tested).
- `--port N`: the default is 8765. If the port is busy, the server prints the next free port and exits (code 2). Rerun with `--port <that port>`.
- `--autostart`: start the session at once. Otherwise it starts when the page first connects to `/events`.
- `--metadata PATH`: the metadata table used to look up sentence ids. The default is `data/processed/metadata_labelled.csv`.
- `--fixture-seed`, `--fixture-seconds`: change the synthetic scenario.
- **D5: `population` is now the demo server's default** (`run_demo.py` uses the server's default). The live thresholds were set for it (ASSUMPTIONS A28, A34). The engine's own default is still `call_baseline`; pass `--model-input call_baseline` to get it in the demo. The text below describes the two settings.
- `--browser-input` (engine source, D5): the page may use the browser's microphone and play an uploaded WAV file through the engine (section 5b). `--audio` is then optional. It refuses `--record` and `--live`.
- `--model-input call_baseline|population` (engine source): `population` holds the model's eGeMAPS input on TRAIN population statistics, as in training (a fresh baseline per window; streaming/engine.py `model_input`). The call baseline is then not used, so there is no warm-up. The reason codes and `top_deviations` come from the model's own population z-scores (the same safety-layer `top_reasons`, the same configured features, top_k and min |z|). `reason_text` then reads "<reasons> (compared with typical speakers)" or "no notable change compared with a typical speaker", and `/status` notes the setting. The default `call_baseline` is unchanged; this was checked bit-identical on synthetic and real calls. Not for the stage until a human decides (ASSUMPTIONS A27).
- `--error-page`: if the source cannot start (missing or corrupt audio, missing checkpoint, WavLM not cached, no microphone), keep the server up and show the one-line reason on the page instead of exiting. `/status` then has `mode` `"error"`, no updates are ever sent, the stamp reads "source: not started", and paths in the message are reduced to file names. The process exits with 2 when stopped. Use it on stage.
- If `demo/scenes.local.json` exists (git-ignored, written by `scripts/make_demo_call.py`), it is used instead of `demo/scenes.json`, and the server prints which one it reads.

**Exit codes:** 0 stopped normally (Ctrl+C); 2 an input or setting is missing or invalid. The message is one line.

### What the `engine` source needs
- **A finished seed folder** holding `best.pt` (written by training).
  - It is loaded by the shared inference loader `vaani.streaming.checkpoint` (also for the evaluation script later). That module imports nothing training-only; a test checks that its format string equals the training one.
  - The loader checks that it is a finished `vaani-train-checkpoint-v1` checkpoint trained with `ablation.branches: both`.
  - It loads the fusion weights and the WavLM layer weights from it.
- **WavLM weights** (`model.yaml wavlm.checkpoint`) already in the local Hugging Face cache.
  - The demo sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` and loads with `local_files_only=True`, so it never downloads.
- **A borrower audio file** at the `data.yaml` sample rate (16 kHz). There is no resampling.
  - Mono is borrower-only.
  - Two-channel input uses `streaming.yaml channels.borrower_channel`.
- **The population statistics file** named in `model.yaml baselining.population_stats_path`.
- **A filled-in `configs/safety.yaml`.**
  - The engine source always uses this file. It refuses the fixture's `SAMPLE_SAFETY_CONFIG` (the same object or an equal copy), and a source check makes sure only the fixture code refers to that config.
  - The engine refuses to start while any required safety value is null (fail closed).
  - The safety owner has now set its values (the thresholds are provisional, see ASSUMPTIONS A25), so `--source engine` starts. Those thresholds come from isolated short clips; on joined calls the engine can enter CAUTION, and even latch, on neutral speech (ASSUMPTIONS A27).
- **For `--live`:** `sounddevice` with PortAudio and an input device. Without them the script exits with one line.

### Matched-text pair
`--audio-b` runs the second clip through a second engine instance, which has its own call state, FSM and audit log. The page can then show both clips side by side.

Each clip's sentence id is looked up in the metadata table by audio file name:
- Only the `path` and `sentence_id` columns are read.
- Only an id code is ever passed on (letters, digits, `_ . : -`, at most 40 characters, no spaces). Anything that looks like words is dropped.
- If both ids are found and differ, the script refuses: the clips are not a matched-text pair.
- If an id is not found, it is `null` and `/status` says so.

## 2. HTTP routes (127.0.0.1 only)

| Route | Returns |
|---|---|
| `GET /` and `GET /<file>` | Static files from `demo/web/` (never anything outside it), or the built-in placeholder for `/` |
| `GET /events` | `text/event-stream`. First a `meta` event (the status), then every `update` of the session so far and as it arrives (`id:` = position), then `end` (preceded by `error` if the session failed). Keep-alive comments every 15 s. After a restart a `restart` event is sent and the stream follows the new session from its start. |
| `GET /status` | JSON with `mode`, `banner` (`"SAMPLE DATA"` or null), `sample`, `live`, `started`, `finished`, `error`, `n_updates`, `clips` (clip, sentence_id, checkpoint_id), `restartable`, `notes`, `limits`, `warmup_voiced_s` (the configured warm-up seconds; the fixture's SAMPLE 10; null for replay) |
| `GET /scenes` | The presenter scenes of `demo/scenes.json`, checked (section 6): `{"scenes": [{id, title, source, pair, playable, why_not}]}`. **No path is ever sent.** `{"scenes": []}` when the file is absent; HTTP 500 with the first problem when the file is invalid. |
| `GET /scope` | `demo/scope.json` exactly as written; `{"items": null}` when absent |
| `POST /restart` | Starts the session again with new engine instances (not for `--live` or a recorded session) |
| `?source=fixture` (`&pair=1`) | On `/events`, `/status` and `/restart`: use the **SAMPLE DATA** fixture session (one clip, or the pair) instead of the server's own session, whatever `--source` the server runs with. It is created on first use with the same `--fixture-seed`, `--fixture-seconds` and pacing options. On a `--source fixture` server with the same pair setting, it is the server's own session. |
| `?scene=<id>` | On `/events`, `/status` and `/restart`: the session of that scene, created on first use (section 6). HTTP 404 with the reason when the scene cannot play here. `/status` then carries `"scene": {"id", "title"}`. |
| `GET /guidance` | `{"guidance": <demo/agent_guidance.json>, "allowed": {state: [actions]}}`. The file is checked: exactly one non-empty line per action of the safety layer's action sets, plus `SAFE_BRANCH`. `allowed` is `ACTIONS_BY_STATE` from `safety/actions.py`, narrowed by `configs/safety.yaml` `allowed_actions` since D6 (section 5c). HTTP 500 with `guidance: null` when the file is wrong. |
| `GET /live/info` | With `--browser-input`: the limits (16 kHz, 120 s, 0.5 s per chunk, 20 MB per file), the window length and the configured `min_confidence`. Otherwise `{"available": false}`. The token is never in it. |
| `POST /live/start`, `/live/chunk`, `/live/stop`, `/live/upload` | `--browser-input` only (404 otherwise). Refused with 403 unless `Host` and `Origin` are this server at 127.0.0.1, `Sec-Fetch-Site` (when sent) is `same-origin`, and the `X-Vaani-Token` header carries the random per-run token the server writes into the served page. A body over the limit is refused (413) before it is read. One session at a time (409 `busy`); 409 `limit` past 120 s. |
| `?source=browser` | On `/events` and `/status`: the browser-input session (the last one started, or an idle one). |

The server binds to 127.0.0.1 only, and there is no option to change that. It makes no outbound network call, and the test run checks this.

## 3. Update schema (`vaani-demo-update-v1`)

Every update is one JSON object with exactly these keys, in this order. Strict JSON: there is never NaN or Infinity, and `null` means not available.

| Key | Type | Meaning |
|---|---|---|
| `schema` | str | `"vaani-demo-update-v1"` |
| `source` | str | `"engine"` (the real engine) or `"sample"` (fixture). **The page must show SAMPLE DATA for `"sample"`.** |
| `checkpoint_id` | str/null | `<run>/<seed folder> best epoch <n> sha256:<12 hex>`, or `"SAMPLE fixture (no model)"` |
| `clip` | str | `"a"`, or `"b"` for the second clip of a pair |
| `sentence_id` | str/null | Sentence id CODE from the metadata (never words) |
| `index` | int | Update number in this clip's call, from 0 |
| `kind` | str | `"window"` (scheduled update) or `"vulnerability_flag"` |
| `t_s` | float | Seconds since the call start (sample count / sample rate) |
| `window_start_s`, `window_end_s` | float/null | The scored 3 s window `[t_s - 3, t_s]`. For a final partial window it is the real span of the samples scored (shorter than 3 s, starting at the hop after the last full window, or at 0 for a clip shorter than 3 s). |
| `voiced` | bool/null | The window passed the engine's VAD gate. False = silence. Null = the update stopped before the VAD (input overflow, non-finite audio, VAD error). |
| `scored` | bool | The model's scores reached the FSM |
| `failure`, `failure_detail` | str/null | The engine's failure stage and detail (fixed vocabulary; never audio or text) |
| `baseline_warmup_done` | bool/null | Engine with diagnostics: true once the call baseline has absorbed `warmup_frames` voiced frames (model.yaml `baselining.warmup_voiced_s` / frame period). Frames seen while the baseline is frozen and silent windows do not count. Null when diagnostics are off. The fixture fills in a SAMPLE value. |
| `baseline_frozen` | bool | Baseline frozen while this window was processed (frozen at CAUTION and above) |
| `state_names` | list[str] | The 7 states in model order (`states_mapping.yaml target_states`) |
| `state_probs` | list[float]/null | 7 probabilities in `state_names` order |
| `top_state` | str/null | The state with the highest probability (may be an uncovered state; the page flags it) |
| `covered_states` | list[str] | The 4 states with training data |
| `uncovered_states` | list[str] | The 3 states with no training data (`states_mapping.yaml uncovered_states`), to be flagged |
| `arousal`, `valence` | float/null | In [-1, 1] |
| `distress_prob` | float/null | Raw distress probability, **uncalibrated** |
| `confidence` | float/null | The confidence sent to the FSM (`streaming.yaml model.confidence`) |
| `smoothed` | object | `{"distress_prob": float/null}`: the smoothed value sent to the FSM. The engine smooths distress only. |
| `turn` | object | `{"current": T/null, "closed": T/null}`, where T = `{index, start_s, end_s, n_speech_points, n_scored, distress_prob, state_probs (7, model order)}` (engine turn aggregation) |
| `fsm_state` | str | `NORMAL` / `CAUTION` / `DISTRESS_LATCH` / `HANDOFF`, **from the safety layer** |
| `fsm_previous_state` | str | The state before this update (safety layer) |
| `action` | str | `CONTINUE` / `SLOW_EMPATHISE` / `OFFER_RESTRUCTURING` / `HAND_OFF` (safety layer) |
| `distress_alert` | bool | True in `DISTRESS_LATCH` / `HANDOFF` (safety layer) |
| `safe_branch`, `safe_branch_reasons` | bool, list[str] | The safe branch and its fixed reason codes (safety layer) |
| `fsm_reason_codes` | list[str] | Plain-language reason codes, e.g. `"pitch variance up"` (safety/reason_codes.py) |
| `reason_text` | str | The same reasons joined, or "no notable change from caller baseline" (the safety layer's text). With `--model-input population` only: the reasons joined plus " (compared with typical speakers)", or "no notable change compared with a typical speaker". The reason codes themselves are still copied. |
| `audit_entries` | list[object] | The audit lines this update added (safety/audit_log.py fields: no audio, no personal data) |
| `stage_timings_ms` | object/null | Engine with diagnostics: wall-clock ms of the stages this update really ran, in pipeline order. The keys are `window_assembly`, `vad`, `audio_quality`, `egemaps`, `baselining`, `wavlm` + `fusion_heads` (or `model` when the model reports no split), `postprocess` (score checks, smoothing, confidence, turns) and `safety` (FSM step, reason codes, audit, freeze). A stage that did not run is absent; e.g. a silent window has only `window_assembly`, `vad` and `safety`. CPU timings; a measurement only, not a latency claim. Null when diagnostics are off and for sample data. |
| `latency_ms` | float/null | The engine's measured processing time of this update. Null for sample data. |
| `envelope_peaks` | list[float] | At most 20 peak \|x\| values of the window's raw borrower audio, **for drawing only** |
| `top_deviations` | list/null | Engine with diagnostics: up to 5 `{feature, z}`, the baselined eGeMAPS features with the largest \|z\|. They come from the same set the reason codes use: not missing and not on the population fallback. Early in a call this is often `[]`, because every feature is still on the fallback. Null on an unscored update or when diagnostics are off. These are input-feature deviations, not the network's reasoning. The fixture gives SAMPLE values. |
| `final_partial_window` | bool/null | True only for the engine's flush update at the end of a clip: the last partial window, padded to 3 s with the training rule (`engine.flush()`, ASSUMPTIONS A26). The page draws a small dashed mark on the track and tags the audit row "final partial window (padded to 3 s)". The envelope is drawn from the real samples only. The fixture always gives false. Null only when replaying a session recorded before this key existed (unknown). |

**Rule:** `fsm_state`, `action`, `distress_alert`, `safe_branch*`, `fsm_reason_codes`, `reason_text` and `audit_entries` are copied from the safety layer's output (`Decision`, `ReasonCode`, `AuditEntry`). Neither the adapter nor the page may recompute them.

**Session file** (`--record`): line 1 is a header `{"format": "vaani-demo-session-v1", "schema": ..., "source_mode": ..., ...}`, followed by one update per line exactly as streamed. Replay emits them unchanged and in the same order.

### The fixture (SAMPLE DATA)
- **Deterministic:** the same seed and length give identical updates.
- **Synthetic parts:** the scores, audio envelopes, deviations and warm-up flag.
- **Real code on the synthetic scores:**
  - smoothing, turns, FSM decisions, reason codes and audit entries all come from the real streaming and safety code;
  - that code runs with `SAMPLE_SAFETY_CONFIG` in `adapter.py`;
  - that config is **sample-only values, not `configs/safety.yaml`**.
- **Audit entries:** they use a fixed sample clock, and their `session_id` is replaced by `sample-<clip>`.
- **What it shows:** clip `a` escalates (NORMAL → CAUTION → DISTRESS_LATCH → HANDOFF); clip `b` stays calm.
- **Timing for a presenter (D3):** clip `a` steps through three SAMPLE plateaus (`SAMPLE_PLATEAUS` in `adapter.py`: low until 25 % of the call, a CAUTION-level value until 50 %, then high), and the SAMPLE handoff delay is 8 s. On the default 45 s call, the real FSM holds NORMAL for 11 s, CAUTION for 10 s, DISTRESS_LATCH for 8 s and HANDOFF for 14 s (a test asserts at least 8 s each). These are SAMPLE values; the engine refuses `SAMPLE_SAFETY_CONFIG`.

## 4. Limits (say these on screen and in the talk)
- **No ASR, no transcript.** No words are used or shown anywhere in the demo path. A sentence id is a code only.
- **4 of 7 states are covered.** evasive, resigned and cooperative have no training data (`states_mapping.yaml uncovered_states`). They still get a probability from the head, but it is not learned from examples of them. The page must flag them.
- **The agent channel is not analysed.** It is used only for turn boundaries. A mono file is treated as borrower only.
- **The distress probability is uncalibrated** until the validation calibration (P4.8) exists. `/status` notes (D5): "Thresholds are provisional: chosen on validation joined calls of acted speech, not calibrated on real calls."
- **Browser microphone (D5):** the model was trained on acted English clips; a visitor's voice, accent or microphone may give different results. The page says so. It is a demonstration, not a measurement.
- **What reason codes mean.** They describe which input features moved against the caller's own baseline, not the network's reasoning.
- **What is shown as n/a.** Per-stage timings, the baseline warm-up flag and the top deviations are n/a for a replay of a session recorded without diagnostics, and for an engine run with `--no-diagnostics`. Stage timings are n/a for sample data. Stage timings are a measurement on the demo machine, not a latency claim.

## 5. The page: "the call room" (`demo/web/`)

Open `http://127.0.0.1:8765/` for the server's own source, or `http://127.0.0.1:8765/?source=fixture`
(`&pair=1` for two clips) to build or rehearse without a checkpoint.

**Files**
- `index.html`, `app.css`, `app.js` (entry);
- `js/format.js` (all on-screen text, n/a rules);
- `js/store.js` (received updates per clip);
- `js/patterns.js` (state marks, shared by ribbon and legend);
- `js/roll.js` (paper roll);
- `js/plane.js` (arousal-valence plane);
- `js/panels.js` (ratchet, safety strip action, action card, audit, legend, limits, deviation bars, the live line of section 6, the scope list);
- `js/header.js` (clock, stamp, latency);
- `js/hood.js` (section 4: stages, log, time chart, raw JSON);
- `js/pair.js` (section 5: the whole-clip state ribbon);
- `js/stream.js` (`/events`, retry, reopen on another scene);
- D5: `js/guidance.js` (the agent guidance line), `js/live.js` (browser input: texts, requests, microphone capture), `js/downsample.js` (to 16 kHz 16-bit, 100 ms chunks), `js/mic-worklet.js` (the AudioWorklet).

Nothing is loaded from outside `demo/web/`: no CDN, no web font, no icon set.

**Layout: one scrolling page (D2b)**

**The sticky bar** stays at the top while scrolling.
- It shows a red **SAMPLE DATA** tag for sample data, then the scene title when a scene is playing ("scene 2/2 · …"), then `fsm_state` and `action` as received.
- It then shows "distress (smoothed, uncalibrated)": the received **smoothed** distress, the value sent to the safety layer. Hovering it shows the update's raw `distress_prob`. The label says "uncalibrated" until a calibration exists (none does yet). When `distress_alert` is true, the state and action are in vermilion.
- On the right are links to sections 1-7 and "? keys". While the display is paused, a "PAUSED" notice takes the links' and the scene title's place.
- At 1366 px wide the bar is one line; with a scene title it takes two, and section 1 shrinks to match (it still fits).

**Section 1, "Live call".** This is the first screen, sized to fill the browser window below the bar. With one clip it fits 1366×768 and 1920×1080 with no scrolling. It holds nothing else:
- **Header.**
  - Wordmark and call clock (latest `t_s`).
  - Source stamp, one of four, with a sub-line for the mode. It wraps onto further lines rather than being cut off (checked at 1366×768).
    - **SAMPLE DATA** (red, double border): any sample session or update, including a replay of a recorded sample.
    - **REPLAY · recorded engine session · `checkpoint_id`** (dashed border): a replay of a recorded engine session. A replay never says LIVE; neither does a source that does not report its mode.
    - **REAL MODEL · audio file, played in real time · `checkpoint_id`**: the real engine running now on an audio file (`--source engine --audio …`, or an engine scene). It never says LIVE.
    - **LIVE ENGINE · `checkpoint_id`**: only the real engine on a microphone (`--source engine --live`, or the browser microphone with `--browser-input`; the server reports `live: true` only on those two paths). An uploaded WAV file shows REAL MODEL.
  - Connection state.
  - Latency gauge against the 500 ms budget: last `latency_ms` and the rolling p95 of the last 60 measured updates. Sample data says "not measured".
- **Paper roll.** 60 s visible; the paper moves right to left past a fixed pen. Each lane's title sits in a band **above** the lane, never on the ink. The left scale reads "high" (top) and "low" (bottom); the exact latest values are written after the pen.
  - **Borrower lane:**
    - the voice envelope as ink, from `envelope_peaks` and auto-scaled;
    - voiced windows shaded;
    - silence and no-score windows unshaded with a dashed foot;
    - arousal (solid ink), valence (dashed ink) and `distress_prob` (vermilion, square marks).
    - A null value is a gap, never a zero.
  - **Agent lane:** a dotted line, titled "agent channel: not analysed (not attempted)".
  - **State ribbon:** `top_state` over time, as patterns with text labels.
- **Caption** directly under the roll ("NOW"), built only from received fields, e.g. "Borrower voice: stressed (0.71). Distress risk rising (smoothed 0.52, uncalibrated). Safety state: CAUTION. Action: SLOW_EMPATHISE."
- **The key**, collapsible and closed by default. Its one-line summary says what the marks mean. Open, it shows the trace key and the state legend (uncovered states grouped as hatched chips under "no training data").
- **One safety strip:**
  - NORMAL, CAUTION, DISTRESS_LATCH and HANDOFF as a horizontal staircase, with "now" on the received `fsm_state`. From DISTRESS_LATCH up, the latch badge is closed and the page says "one-way: cannot step back down".
  - Beside the staircase, the received `action` in large type with its `fsm_reason_codes` verbatim.

**Sections below**, each with an id, a numbered heading and a link in the bar:
2. **Voice map** (`#voice-map`).
   - The arousal-valence plane, large: valence across (negative to positive), arousal up (calm to activated), the latest point and a fading 20 s trail.
   - Every axis label is outside the square, clear of the point and the trail. When there is no current point, a line under the plane says why.
   - The arousal and valence readouts.
3. **Audit trail** (`#audit-trail`).
   - The action card, as received: `action`, `fsm_state` (from `fsm_previous_state`), `distress_alert`, `confidence`, `safe_branch` with its reasons, and `fsm_reason_codes` verbatim.
   - The last 6 audit entries, newest first. Long reason lists wrap.
4. **Under the hood** (`#under-the-hood`, key M): the machine room, for the clip shown in the safety strip. Built **only** from received fields; anything not reported is "n/a", and no stage or number is ever made up.
   - The caller baseline note from `baseline_warmup_done` ("caller baseline learned" / "still learning this caller's normal voice" / n/a).
   - **Stages of the latest update:** the engine's own stage names (`engine.DIAG_STAGES`, kept equal by a test), each with its `stage_timings_ms` value or n/a; a reported stage that is not in that list is shown too. The **explain stages** button adds one plain-language sentence under each stage name.
   - **Update log**, monospace, newest at the bottom, one line per update, e.g. `[12.0s] voiced yes | window 3.0 s | window_assembly 0.4 ms | … | safety 0.3 ms | caller baseline learned | state NORMAL | total 212 ms`. When an update has no `stage_timings_ms` at all (sample data, `--no-diagnostics`), the line says `stages n/a (not reported by this source)`. "voiced" is the received `voiced` flag (the update has no voiced fraction), and "total" is `latency_ms`.
   - **Raw update:** hovering (or focusing) a log line, or a column of the time chart, shows that update's JSON exactly as received.
   - **Time per update:** one column per update (`latency_ms`), the 500 ms budget as a dashed rule, a dashed n/a tick where no time was reported.
   - **What stands out:** `top_deviations` as horizontal bars (feature name, a bar left or right of the centre for the sign, the signed z; a bar fills its half at |z| = 3, the printed z is always the real value). When the list is empty: "still learning this caller's normal voice" before warm-up, "no feature stands out" after it. When it is null: "n/a: no deviations reported for this update".
5. **Same sentence, different voice** (`#same-sentence`): the matched-text pair, two columns, clip a and clip b.
   - Each column: the sentence id **code** (never words), the state ribbon over the whole clip, the arousal-valence plane with its 20 s trail, and the clip's `top_deviations` as bars, captioned "what changed in the voice, not the words".
   - Above them: "both clips: sentence id …" when the two codes match; a double-bordered warning **"these clips do not share a sentence"** when they differ; "cannot confirm a shared sentence" when either is missing. With one clip it says this view needs a pair (N goes to a pair scene).
   - Works the same with fixture, engine and replay sources (it uses only the received fields).
6. **How distress becomes a human handoff** (`#handoff`, key E): the ethics panel.
   - Static text; in `index.html` every line is followed by `<!-- [HUMAN: verify before demo] -->`.
   - The model-check counts (993,600 single-step cases, 30,000 length-4 sequences) are the ones `tests/test_model_check.py` prints; a test recomputes them from that file's own enumeration and fails if the page disagrees. Fuzzing and mutation checks are in `tests/test_fuzz.py`.
   - Beside the text, "Right now, as received": the current `fsm_state` and `fsm_reason_codes` verbatim.
7. **Scope and limits** (`#scope`).
   - The scope statement.
   - **What is in and out:** `demo/scope.json` (human-edited) as written: each item's status (`done`, `partial`, `not attempted`, `not used`), name and note. An unknown status is shown as "n/a (invalid status in scope.json)", never as anything better, and a test checks the page cannot show "done" for an item the file marks otherwise.
   - The `/status` `limits` list as received.
   - The state legend with the three "no training data" states.

**Presenter scenes (`demo/scenes.json`, human-edited)**
- `{"format": "vaani-demo-scenes-v1", "audio_root": "", "scenes": [...]}`. Each scene: `id` (lower-case code), `title`, `source` (`fixture`, `engine` or `replay`), `pair` (true/false), and for `engine` the `audio` files (one, or two for a pair) or for `replay` one `session` file.
- Files are named **relative to `audio_root`**. `audio_root` stays **empty in the committed file**; a presenter sets it locally to a folder on their machine and does not commit that change. Absolute paths, `..`, `~` and backslashes are refused in scene files; no path is ever sent to the page.
- The committed file has two fixture scenes: "sample call, NORMAL to HANDOFF" and "sample pair, same sentence".
- A `fixture` scene plays anywhere. A `replay` scene needs `audio_root` and its session file. An `engine` scene needs `audio_root`, its files, and a server started with `--source engine` and a checkpoint (not `--live`): it runs new engines, on `configs/safety.yaml`, with the checkpoint that server already loaded. `/scenes` says why a scene cannot play, and N / P skip it with that reason.
- **Local scenes:** `scripts/make_demo_call.py` writes `demo/scenes.local.json` (git-ignored) with three engine scenes, call-a / call-b / call-c, over the calls it builds in `demo/calls/` (git-ignored). When that file exists the server reads it instead of `demo/scenes.json`, which stays unchanged. See `docs/DEMO_RUNBOOK.md`.

**Pair mode** (`&pair=1`, or `--audio-b`):
- Section 1 shows both borrower lanes, each with its own state ribbon, and one shared agent lane.
- There is still **one** safety strip. Its "clip a / clip b" switch chooses the clip shown there and in the audit trail.
- Section 2 shows both planes side by side.
- The first screen is taller in pair mode, so the page scrolls to reach the strip at 1366×768.

**Keys**
- **N / P:** next / previous playable scene (wraps around). The page reconnects to `?scene=<id>` and the address bar follows; a paused display resumes.
- **Space:** pause / resume the display. The stream keeps arriving; the page catches up on resume.
- **R:** restart the session (when the source allows it).
- **F:** full screen.
- **1-7:** jump to a section. **E:** section 6 (ethics). **M:** section 4 (machine room).
- **?:** help (Esc closes it).
- Scrolling is smooth only when `prefers-reduced-motion` is not set.
- No toggle hides the safety strip (a test checks the CSS and the scripts).

**Rules the page keeps**
- It never computes `fsm_state` or `action`; it displays them.
- Null is "n/a".
- Colour is never the only signal: every state has a pattern and a label.
- The signal colour (vermilion) is reserved for distress and handoff and for the SAMPLE DATA stamp.
- Text is 16 px or more; key figures are 28 px or more.
- `prefers-reduced-motion` turns the paper's glide into a jump and makes scrolling instant.
- No shadows, rounded corners or animations; the colours are the D2 palette only (a test checks this).
- Long strings wrap; nothing is cut off with an ellipsis.
- On a lost connection it shows "disconnected, retrying" and a plain note that the screen shows the last update received, and reconnects every 2 s. The server replays the session from its start, and the page resets on `meta` / `restart`.
- After `end` it offers "run it again (R)" (POST `/restart`) when the session is restartable.
- **Screen sizes:** section 1 fits 1366×768 and 1920×1080 in single-clip mode. This was checked in headless Chrome with those viewport sizes. A real browser window at 1366×768 has less height (tabs, address bar): press F for full screen.

### 5b. Agent guidance and browser input (D5)

**Agent guidance.** Under the reason codes in section 1's action panel, labelled "for the agent only", the page shows the line of `demo/agent_guidance.json` for the **received** action (the five lines are fixed text; edit only that file). It shows a line only when the received state's own action set (`/guidance` `allowed`, from `safety/actions.py`) contains the action, so after a latch the CONTINUE and OFFER_RESTRUCTURING lines cannot appear, whatever arrives. Nothing is shown when no action was computed. When `safe_branch` is true, the SAFE_BRANCH line is added under the action's line (ASSUMPTIONS A35). Nothing is ever built or sent for the borrower.

**Browser input** (server started with `--browser-input`; the panel is hidden otherwise). Open the page at `http://127.0.0.1:8765/`, never `localhost`: the server refuses requests whose `Host` or `Origin` is not 127.0.0.1, and the browser only allows the microphone on 127.0.0.1 or HTTPS.
- **use my microphone:** the browser asks for microphone permission. The page captures the microphone, downsamples it to 16 kHz mono 16-bit in an AudioWorklet (a ScriptProcessor fallback when AudioWorklet is missing) and POSTs about 100 ms per request. The server feeds the chunks to the real engine as the borrower channel (agent channel silent). **stop** sends the last chunks, then the server scores the final partial window and ends the session. Stamp: **LIVE ENGINE**.
- **Shown while listening:** an input level meter (computed in the browser), "listening, nothing is stored", "speak for at least 3 seconds: N s to go" until the first update, a scoring indicator (update count and audio time), "not sure" when the received `confidence` is below `thresholds.min_confidence` in `configs/safety.yaml` (0.35), and the fixed note: "This model was trained on acted English clips. It may react differently to your voice, accent or microphone. This is a demonstration, not a measurement."
- **or play a WAV file in real time:** 16-bit PCM only, mono or stereo (stereo: the configured borrower channel, A37), any rate from 8 to 192 kHz (resampled in memory), at most 120 s and 20 MB. Anything else is refused with one plain line. It is played through the engine in real time; stamp **REAL MODEL · audio file, played in real time · `checkpoint_id`**.
- **Limits:** one session at a time; 120 s per session; 0.5 s per chunk; a session ends after 5 s without a chunk (A38).
- **Failure messages** (plain, no stack trace, no path), each followed by "You can upload a WAV file instead, or play a recorded replay (press N for the scenes).": microphone permission denied; no usable microphone; this browser cannot capture the microphone; connection to the demo server lost; session limit reached (120 s).
- **Nothing is stored.** Audio stays in memory (the request body, then the engine's queue and ring buffers) and is dropped at the end of the session. Nothing is logged (the server's request log is off; the token is never printed). `--browser-input` refuses `--record`.

**Try it yourself** (section 5, browser input only). The page shows one fixed sentence (A39) and asks the visitor to say it twice: **take 1: calm**, then **take 2: as if upset**. Each take is its own microphone session. The two takes appear side by side in the pair view, labelled "your voice · calm" and "your voice · as if upset". Only score fields of each update are kept, in the page's memory (no audio envelope, no audit entries); **reset** clears them. No accuracy is claimed.

**Measured delay** (D5, this development laptop, real checkpoint, CPU, a 20 s demo call POSTed in real time in 0.1 s chunks, not a browser): from the chunk that completes a window to the update on `/events`, median 235 ms, p95 280 ms, max 323 ms over 17 windows; the first window of a fresh server took 1067 ms (model warm-up). The engine's own `latency_ms` on the same windows: median 232 ms, p95 266 ms. A browser adds its own capture and network time, which was not measured.

**Browser downsampling** (D5b, `scripts/measure_browser_downsampling.py`). 50 VALIDATION clips (seed 1234, 25 CREMA-D + 25 RAVDESS), each upsampled to 48 kHz in memory, then brought to 16 kHz 16-bit by the page's algorithm (ported to Python; a test checks the port against the JS) and, separately, by training's `resample_poly`. Both were scored through the real engine with population input. Values are the absolute difference in clip distress (the highest window `distress_prob`). Nine RAVDESS clips had no scored window in either version, so 41 clips are counted. PROVISIONAL: acted speech, short clips, two corpora, a synthetic 48 kHz source (a real microphone adds its own differences, not measured).

| page filter | mean | p95 | max | predicted state changes |
|---|---|---|---|---|
| box (D5) | 0.0134 | 0.0685 | 0.0933 | 3 of 41 (7.3%) |
| Kaiser-windowed sinc (D5b, now used) | 0.0080 | 0.0380 | 0.0884 | 1 of 41 (2.4%) |

The box filter failed the task's limit (state changes on at most 5% of clips), so D5b replaced it: a windowed sinc with Kaiser beta 5, 10 zero crossings on each side, cut-off 8 kHz, one tap set per output phase. It holds back about 0.6 ms of audio (30 input samples at 48 kHz) for the filter's look-ahead.

`docs/LIVE_TRIAL.md` is the empty table for recording live trials (tester IDs only, no names, no audio).

### 5c. D6

Four additions, and two hardening checks from the independent safety review. Nothing else changes in normal use.

**New routes** (127.0.0.1 only, like the others):

| Route | Returns |
|---|---|
| `GET /probe/info` | The four step kinds, every action name of `safety/actions.py`, the config-narrowed action set per state, and whether `POST /probe` is on. The token is never in it. |
| `POST /probe` | Only with `--safety-probe` (404 `off` otherwise). The same refusals as `/live/*`: `Host` and `Origin` must be this server at 127.0.0.1, `Sec-Fetch-Site` (when sent) `same-origin`, and `X-Vaani-Token` must carry the per-run token. That is the browser-input token when `--browser-input` is on, else a new random one made at start. The server writes it into the page's `<meta name="vaani-probe">` only with `--safety-probe`. Body (at most 4 KB): `{"kind": "steps", "steps": [...], "request": <action or null>}` or `{"kind": "fuzz"}`. |
| `GET /storage` | Read only: `demo/what_is_stored.json` and the audit log's `enabled` and `dir`, read from `configs/safety.yaml` (a path that is not a plain relative one is sent as "(path hidden)"). |
| `GET /evidence` | Read only: `demo/evidence.json`, checked against the items and fields of `demo/evidence.example.json`. When `evidence.json` is absent, the example is served instead (everything pending). |

**1. Try to break the safety rule** (new unnumbered section "Check it yourself", below section 7). Every `POST /probe` builds a NEW `SafetyFSM` from `configs/safety.yaml`, read at that moment (`src/vaani/demo/rule_breaker.py`). It never touches the live session's FSM and creates no `AuditLog`, so nothing is written. The page sends the whole step list on every click, and the server replays it on a fresh FSM. The answer gives the final state, the actions it allows and one line per step. **ask for ACTION** checks the request against the final state: "REFUSED by the safety layer: …" when that state's typed enum has no such member (the code cannot name it), or when `allowed_actions` narrowed it away. **Run 1000 random sequences** runs a fixed-seed fuzz (seed 0) on fresh FSMs. Each sequence is 1 to 60 steps of hostile values, or rapid high/low flipping. It is checked with properties (1) to (5) of `tests/test_fuzz.py`, and the page prints "violations found: N". `tests/test_demo_probe.py` checks that this check and the test's own give the same answers, and that both catch that test's two broken FSM copies.

**2. Locked actions** (section 1, under the guidance line). One chip per action of the safety layer, taken from the `/guidance` keys. A chip is greyed and labelled "locked" when the received `fsm_state`'s set in `/guidance` `allowed` does not contain it. The page names no action itself.

**3. What is stored** (same section): the lines of `demo/what_is_stored.json` and the audit-log line from `/storage`.

**4. Evidence** (same section): one line per item of `demo/evidence.json`. A value that is null or "pending" shows "pending"; a value a human wrote shows as written, with its `source_file`. The page never computes or fills a number. `demo/evidence.example.json` has the same keys. Note: `demo/evidence.json` is **not** covered by `.gitignore` (D6 does not edit it). The committed copy holds only nulls.

**5. Replay check.** `read_session` refuses any line whose `action` is not a member of its `fsm_state`'s typed enum (`adapter.action_allowed_in_state`, using `ACTIONS_BY_STATE` read only). The message names the line, never the action.

**6. Final guard, every source** (engine, replay, fixture, `--live`, browser microphone and upload). `Session._emit` runs the same check before an update is recorded or sent. On a failure the update is not sent, every later update of that session is refused, and the session ends with the error "safety guard: …".

**7. `/guidance` `allowed`** is now the config-narrowed set (`resolve_allowed_actions` on `configs/safety.yaml` `allowed_actions`). The code's full sets are used when the file cannot be read. With the current config (all null) the answer is the same as before. The keys checked in `agent_guidance.json` are still the code's full sets.

#### D6 assumptions and defaults
- D6-1. `POST /probe` is off unless the server starts with `--safety-probe`. Without the flag the served page is byte-for-byte the same as before.
- D6-2. The probe's step inputs are demo values, not model outputs. **high distress**: distress 1.0, confidence 0.9, good audio. **calm**: distress 0.0, confidence 0.9. **low confidence**: distress 0.0, confidence 0.0 (the safe branch). **bad audio**: no scores and `audio_quality_ok=False`, the same input the engine sends on bad audio. Steps are 1 s apart, at most 50 per request.
- D6-3. The fuzz uses a fixed seed 0 and 1000 sequences, and the client cannot change either. Its random values follow the kinds in `tests/test_fuzz.py`, but `vulnerability_flag` is False in 6 of 10 steps so that more sequences reach the thresholds. Its timing is measured on each run and printed, never claimed in advance.
- D6-4. Locked chips and `/probe/info` use the config-narrowed sets. The final guard and the replay check use the code's full sets, which are the same with the current config.
- D6-5. The probe's `allowed` list is the final state's config-narrowed set.

### Known behaviour
- (a) `--live --record` stores 20 coarse peak values per window (`envelope_peaks`, not audio) in the session file under `logs\demo_sessions`. Never use `--record` on stage.
- (b) A window with confidence below `min_confidence` whose smoothed distress is at or above the latch threshold can still latch. This is by design (safety-owner decision: rising is the protective direction).

### Manual checklist (Playwright is not installed, so there is no browser test in the suite)
Run `python scripts/run_demo.py --source fixture`, open the page in Chrome or Edge with the developer tools console open, and tick:
- [ ] `/?source=fixture` loads with **no console errors or warnings** and no failed request in the Network tab (only `app.css`, `app.js`, `js/*.js`, `/events?source=fixture`).
- [ ] The Network tab shows no request to any host other than 127.0.0.1.
- [ ] Header: red **SAMPLE DATA** stamp; the clock counts up; the latency says "n/a" and "not measured (sample)".
- [ ] For the first ~10 s the note reads "learning this caller's normal voice, 10 s", then "caller baseline learned".
- [ ] The paper scrolls right to left; ink appears at the pen; the time axis labels move with the paper.
- [ ] Silent windows (around 0:10, 0:11 and 0:25) leave gaps in the traces and an unshaded strip, not a drop to zero.
- [ ] The agent lane reads "agent channel: not analysed (not attempted)".
- [ ] The ribbon turns calm → stressed → distressed with labels. The legend shows evasive, resigned and cooperative as hatched chips under "no training data".
- [ ] The plane's point moves up-left as the scenario escalates, with a fading trail of about 20 s.
- [ ] Ratchet: "now" follows NORMAL → CAUTION → DISTRESS_LATCH → HANDOFF. From DISTRESS_LATCH the latch is closed and "one-way: cannot step back down" shows.
- [ ] The Action card and the audit tail show exactly the values in the matching `update` events (compare one in the Network tab's EventStream view).
- [ ] The caption names the top state and its probability, the distress trend, the safety state and the action.
- [ ] Stop the server for 5 s: the header shows "disconnected, retrying". Restart it: the page reconnects and replays from the start.
- [ ] At the end: "session ended (43 updates)" and a "run it again (R)" button that replays the call.
- [ ] `/?source=fixture&pair=1`: two borrower lanes (clip a, clip b), each with a ribbon, one shared agent lane, ONE safety strip; the "clip a / clip b" buttons switch the strip and the audit trail; section 2 shows two planes.
- [ ] The sticky bar stays visible while scrolling and always matches the safety strip (state, action) and the caption (smoothed distress).
- [ ] Keys: Space freezes the display (the clock stops) and resumes it; R restarts; F full screen; 1-7 jump to the sections; ? opens the help and Esc closes it.
- [ ] The key under the roll is closed at first; opening it shows the trace key and the legend, and section 1 still fits.
- [ ] Lane titles sit above their lanes; the scale reads "high" / "low"; the plane's labels are outside the square.
- [ ] With the OS "reduce motion" setting on, the paper jumps once per update instead of gliding, and the section jumps are instant.
- [ ] Repeat at 1366×768 (the browser's device toolbar). Section 1 fits with no scrolling (one clip); no text is cut off in any section; the pair scrolls to reach the strip.
- [ ] Projector check: readable from the back of the room; the meaning does not depend on colour (labels and patterns).
- [ ] D3: with `/?source=fixture` the ratchet holds each station long enough to point at it (about 11 s NORMAL, 10 s CAUTION, 8 s DISTRESS_LATCH, then HANDOFF).
- [ ] D3: hover the sticky bar's distress value: it shows the raw `distress_prob`. The caption says "uncalibrated".
- [ ] D3: N goes to "scene 1/2 · sample call, NORMAL to HANDOFF", N again to the pair, P back; the scene title shows in the bar.
- [ ] D3: M jumps to section 4. With the fixture every stage reads n/a and each log line says "stages n/a (not reported by this source)". "explain stages" adds a sentence under each stage name. Hovering a log line shows that update's JSON, the same as in the Network tab.
- [ ] D3: section 5 with the pair: both columns show sentence id `sample:s01`, "both clips: …", a ribbon, a plane and the deviation bars.
- [ ] D3: E jumps to section 6; the live line shows the same state and reason codes as the safety strip. Check every line marked `[HUMAN: verify before demo]` in `index.html` before the demo.
- [ ] D3: section 7 lists exactly the items and statuses of `demo/scope.json`.
- [ ] D3: replay a recorded **engine** session (`--source replay --session …`): the stamp reads "REPLAY · recorded engine session · …", never LIVE.
- [ ] D3b: the engine on an audio file (`--source engine --audio …`) shows "REAL MODEL · audio file, played in real time · …", never LIVE. Only `--live` (the microphone) shows "LIVE ENGINE · …".
- [ ] D5 (not yet checked in a real browser): with `--source engine --browser-input --checkpoint …` at `http://127.0.0.1:8765/`, the panel under "Live call" appears; the action panel shows one guidance line labelled "for the agent only" that matches the received action.
- [ ] D5: "use my microphone" asks for permission; the level meter moves; "listening, nothing is stored" and the countdown show; the first update arrives about 3 s after speaking starts; the stamp reads "LIVE ENGINE · …"; stop scores the last partial window and ends the session.
- [ ] D5: deny the permission, unplug the microphone, and open the page at `localhost`: each gives a plain message offering the upload and the replay (at `localhost` the server refuses the requests).
- [ ] D5: upload a 16-bit WAV (mono, then stereo at 44.1 kHz): "REAL MODEL · audio file, played in real time · …"; a 24-bit or an MP3 file is refused with one line.
- [ ] D5: "Try it yourself": take 1 and take 2 show side by side as "your voice · calm" and "your voice · as if upset"; reset clears them; no file appears anywhere on disk.
