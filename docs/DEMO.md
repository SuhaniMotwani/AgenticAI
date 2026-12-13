# DEMO.md: local demo (D1 backend, D2 frontend)

A small local server streams one JSON object per streaming-engine update to a browser page,
"the call room" (`demo/web/`). If `demo/web/index.html` is missing, `/` serves a built-in
placeholder that prints the raw update stream.

- Code:
  - `src/vaani/demo/adapter.py` (update schema, producers, recorder);
  - `src/vaani/demo/server.py` (HTTP server and command line);
  - the thin wrapper `scripts/run_demo.py`;
  - the page: `demo/web/` (plain HTML, CSS and ES modules, no build step; section 5).
- Tests:
  - `tests/test_demo_adapter.py` (backend);
  - `tests/test_demo_web_static.py` (frontend, plus `?source=fixture`). All inputs are synthetic and generated in code.
- Python standard library plus packages already in `requirements.txt`. No new package.

## 1. Running it

Run these from the repo root with the project `.venv`, then open `http://127.0.0.1:8765/`.

| Source | Command | Loads a model? | On screen |
|---|---|---|---|
| `fixture` | `python scripts/run_demo.py --source fixture` | no | **SAMPLE DATA** banner |
| `fixture`, two clips | `... --source fixture --fixture-pair` | no | **SAMPLE DATA** |
| `engine`, file | `... --source engine --audio <call.wav> --checkpoint models/checkpoints/<run>/seed_42` | yes | engine output |
| `engine`, matched-text pair | `... --audio <a.wav> --audio-b <b.wav> --checkpoint ...` | yes | two clips side by side |
| `engine`, microphone | `... --source engine --live --checkpoint ...` | yes | engine output |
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
  - **Today every value there is null**, so `--source engine` stops with the safety layer's own message, before any model is loaded.
  - Use `fixture` or `replay` until the safety owner fills the file in.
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
| `GET /scenes` | The contents of `demo/scenes.json` if it exists, else `{"scenes": []}` |
| `POST /restart` | Starts the session again with new engine instances (not for `--live` or a recorded session) |
| `?source=fixture` (`&pair=1`) | On `/events`, `/status` and `/restart`: use the **SAMPLE DATA** fixture session (one clip, or the pair) instead of the server's own session, whatever `--source` the server runs with. It is created on first use with the same `--fixture-seed`, `--fixture-seconds` and pacing options. On a `--source fixture` server with the same pair setting, it is the server's own session. |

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
| `window_start_s`, `window_end_s` | float/null | The scored 3 s window `[t_s - 3, t_s]` |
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
| `reason_text` | str | The same reasons joined, or "no notable change from caller baseline" |
| `audit_entries` | list[object] | The audit lines this update added (safety/audit_log.py fields: no audio, no personal data) |
| `stage_timings_ms` | object/null | Engine with diagnostics: wall-clock ms of the stages this update really ran, in pipeline order. The keys are `window_assembly`, `vad`, `audio_quality`, `egemaps`, `baselining`, `wavlm` + `fusion_heads` (or `model` when the model reports no split), `postprocess` (score checks, smoothing, confidence, turns) and `safety` (FSM step, reason codes, audit, freeze). A stage that did not run is absent; e.g. a silent window has only `window_assembly`, `vad` and `safety`. CPU timings; a measurement only, not a latency claim. Null when diagnostics are off and for sample data. |
| `latency_ms` | float/null | The engine's measured processing time of this update. Null for sample data. |
| `envelope_peaks` | list[float] | At most 20 peak \|x\| values of the window's raw borrower audio, **for drawing only** |
| `top_deviations` | list/null | Engine with diagnostics: up to 5 `{feature, z}`, the baselined eGeMAPS features with the largest \|z\|. They come from the same set the reason codes use: not missing and not on the population fallback. Early in a call this is often `[]`, because every feature is still on the fallback. Null on an unscored update or when diagnostics are off. These are input-feature deviations, not the network's reasoning. The fixture gives SAMPLE values. |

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

## 4. Limits (say these on screen and in the talk)
- **No ASR, no transcript.** No words are used or shown anywhere in the demo path. A sentence id is a code only.
- **4 of 7 states are covered.** evasive, resigned and cooperative have no training data (`states_mapping.yaml uncovered_states`). They still get a probability from the head, but it is not learned from examples of them. The page must flag them.
- **The agent channel is not analysed.** It is used only for turn boundaries. A mono file is treated as borrower only.
- **The distress probability is uncalibrated** until the validation calibration (P4.8) exists.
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
- `js/panels.js` (ratchet, safety strip action, action card, audit, legend, limits);
- `js/header.js` (clock, stamp, latency);
- `js/stream.js` (`/events`, retry).

Nothing is loaded from outside `demo/web/`: no CDN, no web font, no icon set.

**Layout: one scrolling page (D2b)**

**The sticky bar** stays at the top while scrolling.
- It shows a red **SAMPLE DATA** tag for sample data, then `fsm_state` and `action` as received.
- It then shows "distress (uncalibrated)": the received **smoothed** distress, the value sent to the safety layer. When `distress_alert` is true, the state and action are in vermilion.
- On the right are links to sections 1-7 and "? keys". While the display is paused, a "PAUSED" notice takes the links' place.

**Section 1, "Live call".** This is the first screen, sized to fill the browser window below the bar. With one clip it fits 1366×768 and 1920×1080 with no scrolling. It holds nothing else:
- **Header.**
  - Wordmark and call clock (latest `t_s`).
  - Source stamp: a red double-bordered **SAMPLE DATA** for any sample session or update, otherwise **LIVE ENGINE · `checkpoint_id`**, with a sub-line for the mode. The stamp wraps onto a second line rather than being cut off.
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
- **Caption** directly under the roll ("NOW"), built only from received fields, e.g. "Borrower voice: stressed (0.71). Distress risk rising (smoothed 0.52). Safety state: CAUTION. Action: SLOW_EMPATHISE."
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
4. **Under the hood** (`#under-the-hood`): a placeholder; D3 fills it.
5. **Same sentence, different voice** (`#same-sentence`): a placeholder; D3 fills it.
6. **How distress becomes a human handoff** (`#handoff`): a placeholder; D3 fills it.
7. **Scope and limits** (`#scope`).
   - The scope statement.
   - The `/status` `limits` list as received.
   - The state legend with the three "no training data" states.

**Pair mode** (`&pair=1`, or `--audio-b`):
- Section 1 shows both borrower lanes, each with its own state ribbon, and one shared agent lane.
- There is still **one** safety strip. Its "clip a / clip b" switch chooses the clip shown there and in the audit trail.
- Section 2 shows both planes side by side.
- The first screen is taller in pair mode, so the page scrolls to reach the strip at 1366×768.

**Keys**
- **Space:** pause / resume the display. The stream keeps arriving; the page catches up on resume.
- **R:** restart the session (when the source allows it).
- **F:** full screen.
- **1-7:** jump to a section.
- **?:** help (Esc closes it).
- Scrolling is smooth only when `prefers-reduced-motion` is not set.

**Rules the page keeps**
- It never computes `fsm_state` or `action`; it displays them.
- Null is "n/a".
- Colour is never the only signal: every state has a pattern and a label.
- The signal colour (vermilion) is reserved for distress and handoff and for the SAMPLE DATA stamp.
- Text is 16 px or more; key figures are 28 px or more.
- `prefers-reduced-motion` turns the paper's glide into a jump and makes scrolling instant.
- No shadows, rounded corners or animations; the colours are the D2 palette only (a test checks this).
- Long strings wrap; nothing is cut off with an ellipsis.
- On a lost connection it shows "disconnected, retrying" and reconnects. The server replays the session from its start, and the page resets on `meta` / `restart`.
- After `end` it offers "run it again (R)" (POST `/restart`) when the session is restartable.
- **Screen sizes:** section 1 fits 1366×768 and 1920×1080 in single-clip mode. This was checked in headless Chrome with those viewport sizes. A real browser window at 1366×768 has less height (tabs, address bar): press F for full screen.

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
