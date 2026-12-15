# DEMO_RUNBOOK.md: stage checklist (one page)

Run everything from the repo root in PowerShell with the project `.venv`. Full details are in `docs/DEMO.md`.

## Warnings
- **Never use `--no-realtime` on stage.** It plays the updates faster than real time, so the screen no longer shows what a live call would show.
- **Never plug in a different checkpoint on the day.** Use only `models/checkpoints/run1b/seed_42`, the checkpoint that `configs/safety.yaml` was calibrated on and that the replay files were recorded with.
- **Always start the engine with `--model-input population`.** The live thresholds (caution 0.72, latch 0.85, EMA alpha 0.3) were set for that input (ASSUMPTIONS A28). Since D5 it is also the demo server's default; keep the flag in the commands anyway. The engine's own default (`call_baseline`) is not what they were set for.
- **Always open `http://127.0.0.1:8765/`, never `localhost`.** The microphone and the upload are refused from any other address.
- **Never add `--record` with `--browser-input`.** The server refuses to start: nothing from a visitor's microphone or file may be saved.
- **Keep a USB copy** of:
  - the checkpoint folder `models/checkpoints/run1b/seed_42`;
  - the replay files `logs/demo_sessions/d4e_call_a_neutral.jsonl`, `d4e_call_b_fear.jsonl` and `d4e_call_c_sad.jsonl` (D4e: live thresholds, population input). Do not use the older `d4_*` recordings: they were made with the old thresholds;
  - `demo/calls/` and `demo/scenes.local.json`;
  - the Hugging Face cache folder holding `microsoft/wavlm-base-plus`.
- None of these may be committed: they are all git-ignored.

## Once, the day before, with internet on
1. Cache WavLM (the demo itself never downloads anything):
   `.venv\Scripts\python -c "from transformers import WavLMModel; WavLMModel.from_pretrained('microsoft/wavlm-base-plus')"`
2. Check that it works offline:
   - set `$env:HF_HUB_OFFLINE="1"`;
   - run the step 2 command below;
   - the page must show updates, not "not in the local Hugging Face cache".
3. Build the calls, if `demo/calls/` is empty:
   - run `.venv\Scripts\python scripts\make_demo_call.py --val-speaker-number 14 --lead-sentences 4`;
   - add `--overwrite` to rebuild them;
   - it prints the anonymous speaker number, the sentence codes and the emotions; it writes three calls and `demo/scenes.local.json`.
   - **Demo speaker rule (D4e, fixed before the calls were built).** Use a VALIDATION speaker only, never a test speaker. For each speaker, take the median over their 3 neutral calls of each call's max smoothed distress (population input, alpha 0.3). Choose the speaker whose value is the median across the 14 speakers; with 14 the lower median is used. That is validation speaker 14 (value 0.580; the upper median would be speaker 3, 0.588). Print it with `scripts\calibrate_joined_calls.py <D4c results> --demo-speaker`.
   - All three calls share the same 4 neutral lead-in sentences (10.7 s) and the same 4 target sentences. Only the target section's emotion differs.

## First run on a new machine
- WavLM must be in the local Hugging Face cache; the demo never downloads it. With internet on, run once:
  `.venv\Scripts\python -c "from transformers import WavLMModel; WavLMModel.from_pretrained('microsoft/wavlm-base-plus')"`
  then restart the demo.
- The no-flag start (below) checks the cache without loading anything. If WavLM is not cached it starts the **SAMPLE DATA** fixture and prints this command on the console and on page 1.

## Quick start with no flags (UI2; not the stage command)
- `.venv\Scripts\python scripts\run_demo.py` starts live checking: the real engine with the browser microphone and WAV upload, the safety probe on, population input, nothing recorded. It needs a checkpoint (searched: `--checkpoint`, then `models\release\`, then `models\checkpoints\run1b\seed_42\`, a folder holding `best.pt`) and the population statistics file named in `configs\model.yaml` (`baselining.population_stats_path`, currently `data\processed\population_stats_train.json`).
- If either is missing it starts the **SAMPLE DATA** fixture and names the missing file on the console and on page 1. Say so: it is not model output.
- WavLM must already be cached (step 1 above): the demo never downloads it.
- Release weights: trained on CREMA-D (ODbL 1.0 + DbCL 1.0) and RAVDESS (CC BY-NC-SA 4.0); non-commercial research use, share-alike.
- The stage commands below use explicit flags and are unchanged.

## Start order on the day
1. Close other heavy programs. Plug in the laptop's power (CPU speed matters). Turn off Wi-Fi if you want to (the demo is offline).
2. Start the server:
   `.venv\Scripts\python scripts\run_demo.py --source engine --audio demo\calls\call_a_neutral.wav --checkpoint models\checkpoints\run1b\seed_42 --model-input population --error-page`
   - The model takes about 10 s to load.
   - The console prints `scenes: demo/scenes.local.json` and the URL.
   - (A4a) The **"Try to break the safety rule"** panel works only if the server was started with `--safety-probe`. To show it, add `--safety-probe` to the end of this command (and of the browser-input command below). Without the flag the panel reports "the safety probe is not enabled on this server (start it with --safety-probe)" (`src/vaani/demo/server.py`, `PROBE_OFF`).
   - (A4a) **Never add `--no-realtime` or `--record` to any command on stage.**
3. Open `http://127.0.0.1:8765/` in Chrome with hardware acceleration on, and press **F** for full screen.
4. **Dry run.** Play call-a once all the way through before the audience arrives. The first update of a fresh server can take about 1 s; later updates take about 0.24 s (p50) to 0.33 s (p95).
5. On stage, use **N / P** to step through call-a (neutral), call-b (fear) and call-c (sad). **R** restarts the current call. **Space** pauses the display.

## Optional: the visitor's own voice (D5, after the three calls)
1. Start the server with browser input as well (one command for both):
   `.venv\Scripts\python scripts\run_demo.py --source engine --audio demo\calls\call_a_neutral.wav --checkpoint models\checkpoints\run1b\seed_42 --model-input population --browser-input --error-page`
2. **Before the audience arrives, test the room's microphone:** open `http://127.0.0.1:8765/`, press "use my microphone", allow the permission (choose "allow while visiting the site"), speak for 5 s and check that the level meter moves and updates arrive. Then press stop. In Chrome, check the input device under the address bar's site settings if the meter stays flat.
3. On stage: "use my microphone" in section 1, or "Try it yourself" in section 5 (the same sentence, calm then as if upset). The stamp reads "LIVE ENGINE". Say the fixed note on the page: trained on acted English clips; your voice, accent or microphone may give other results; a demonstration, not a measurement.
4. Say: "nothing is stored: the audio stays in memory and is dropped when the session ends".
5. Fallbacks if the microphone fails: play a WAV file with "or play a WAV file in real time" (16-bit PCM, up to 120 s and 20 MB), or a recorded replay (**N**).

## What to expect (real engine in real time, D4e, live thresholds, population input; not tuned)
The target section starts at 10.7 s.
- **call-a (neutral):** NORMAL and CONTINUE throughout. Max smoothed distress 0.580. No latch, no handoff.
- **call-b (fear):** CAUTION and SLOW_EMPATHISE at 15 s, DISTRESS_LATCH at 17 s, HANDOFF and HAND_OFF at 22 s. After the latch the only actions are SLOW_EMPATHISE and HAND_OFF.
- **call-c (sad):** CAUTION and SLOW_EMPATHISE from 15 s to the end. Max 0.833, just below the 0.85 latch, so **no latch**. Say so plainly: "this sad call stays in CAUTION; it did not reach the latch value".
- The reason line (action card and audit trail) reads "... (compared with typical speakers)". Say: "these are compared with typical speakers, not with this caller, and can reflect the speaker's normal voice".
- At the end of each call a dashed mark shows "final partial window (padded to 3 s)".
- These are three calls of one validation speaker, chosen by the rule above, not picked for the result. Held-out numbers: see "Held-out check" below.

## Held-out check (TEST split, run once, nothing was tuned on it; D4e)
13 test speakers, 3 neutral, 1 fear and 1 sad joined call each, live thresholds, population input. Speaker-level bootstrap 95% CIs. PROVISIONAL: acted speech, few speakers, joined calls.

| Calls | Entered CAUTION or above | Latched | Median time from target start to latch |
|---|---|---|---|
| neutral (39) | 43.6% [20.5, 66.7] | 10.3% [0.0, 25.6] | — |
| fear (13) | 84.6% [61.5, 100] | 69.2% [46.2, 92.3] | +5.3 s (1 call latched before the target) |
| sad (13) | 92.3% [76.9, 100] | 76.9% [53.8, 100] | +5.4 s (1 call latched before the target) |

- The latch rate on neutral calls held at about 10%, as on validation.
- CAUTION on neutral calls was about twice the validation figure (about 20%). Say this if asked.

## If X fails: what to do and say
| What you see | Do | Say |
|---|---|---|
| The console shows one `run_demo:` line and the server exits | Read the line: a missing file, the checkpoint or the safety config. Fix it, or go to the replay fallback. | "We'll switch to the recording of the same engine." |
| The page says "source: not started" with a reason | Same as above (this is `--error-page`). The page shows no state or action, because none was computed. | Same. |
| "not in the local Hugging Face cache" | WavLM is not cached on this machine. Use the replay fallback; cache WavLM later with internet on. | Same. |
| The latency is marked OVER BUDGET more than once | Restart once (**R**). If it happens again, switch to replay. | "This laptop is busy; here is the recorded run." |
| "disconnected, retrying" | Wait: the page retries every 2 s and replays the call from its start. If the server died, start it again (step 2). | "Reconnecting." |
| The microphone is absent (`--live`) | Do not use live on stage. Use the files or replay. | — |
| "Microphone permission was denied." | Click the camera/microphone icon in the address bar, allow it, reload. Or play a WAV file, or replay. | "The browser blocked the microphone; here is a file instead." |
| "No usable microphone was found …" | Plug in the microphone or close the program using it, reload. Or play a WAV file, or replay. | Same. |
| "This browser cannot capture the microphone here." | Use Chrome or Edge at `http://127.0.0.1:8765/` (not `localhost`). Or play a WAV file, or replay. | Same. |
| "The connection to the demo server was lost." | Check the server console; start it again if it stopped. Or replay. | "Reconnecting." |
| "Session limit reached (120 s)." | Expected after 2 minutes: start a new session. | "Each try is limited to two minutes." |
| The browser shows nothing | Check the port in the console; the server prints the next free port if 8765 is busy. Rerun with `--port <that port>`. | — |

## Fallbacks, in this order
1. **Replay the recorded real-engine session** (no model, so it starts instantly; it is paced in real time):
   `.venv\Scripts\python scripts\run_demo.py --source replay --session logs\demo_sessions\d4e_call_b_fear.jsonl`
   - Use `d4e_call_a_neutral.jsonl` or `d4e_call_c_sad.jsonl` for the other two calls.
   - The stamp reads "REPLAY · recorded engine session"; the states shown are the recorded ones. Say "this is a recording of the real engine".
2. **The SAMPLE fixture:** `.venv\Scripts\python scripts\run_demo.py --source fixture`. It shows a **SAMPLE DATA** banner and is not model output: say so.
3. **Screenshots or slides.**
