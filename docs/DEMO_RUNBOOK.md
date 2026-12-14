# DEMO_RUNBOOK.md: stage checklist (one page)

Run everything from the repo root in PowerShell with the project `.venv`. Full details are in `docs/DEMO.md`.

## Warnings
- **Never use `--no-realtime` on stage.** It plays the updates faster than real time, so the screen no longer shows what a live call would show.
- **Never plug in a different checkpoint on the day.** Use only `models/checkpoints/run1b/seed_42`, the checkpoint that `configs/safety.yaml` was calibrated on and that the replay files were recorded with.
- **Keep a USB copy** of:
  - the checkpoint folder `models/checkpoints/run1b/seed_42`;
  - the replay files `logs/demo_sessions/d4_call_c_sad.jsonl` and `d4_call_b_fear.jsonl`;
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
   - run `.venv\Scripts\python scripts\make_demo_call.py`;
   - add `--overwrite` to rebuild them;
   - it prints the speaker, the sentence codes and the emotions; it writes three calls and `demo/scenes.local.json`.

## Start order on the day
1. Close other heavy programs. Plug in the laptop's power (CPU speed matters). Turn off Wi-Fi if you want to (the demo is offline).
2. Start the server:
   `.venv\Scripts\python scripts\run_demo.py --source engine --audio demo\calls\call_a_neutral.wav --checkpoint models\checkpoints\run1b\seed_42 --error-page`
   - The model takes about 10 s to load.
   - The console prints `scenes: demo/scenes.local.json` and the URL.
3. Open `http://127.0.0.1:8765/` in Chrome with hardware acceleration on, and press **F** for full screen.
4. **Dry run.** Play call-a once all the way through before the audience arrives. The first update of a fresh server can take about 1 s; later updates take about 0.24 s (p50) to 0.33 s (p95).
5. On stage, use **N / P** to step through call-a (neutral), call-b (fear) and call-c (sad). **R** restarts the current call. **Space** pauses the display.

## What to expect (real engine, not tuned; see ASSUMPTIONS A27)
- **Current calls (D4b build: 5-sentence neutral lead-in, 14.5 s; target section from 14.5 s):**
  - All three calls enter CAUTION at 8 s and DISTRESS_LATCH at 9 s, while the speaker is still **neutral**. They then go to HANDOFF.
  - So these calls do **not** show a difference between neutral, fear and sad. Do not present them as if they do.
- **Replay files (D4 build: 4-sentence lead-in, 11.3 s):** all three calls were in CAUTION from 3 s.
  - The sad call latched at 13 s and handed off at 18 s.
  - The fear call never latched; neutral never latched.
- If you show either one, say plainly: "the thresholds were set on short single clips. On joined calls the engine can flag neutral speech; this is a known limitation."
- At the end of each call a dashed mark shows "final partial window (padded to 3 s)".

## If X fails: what to do and say
| What you see | Do | Say |
|---|---|---|
| The console shows one `run_demo:` line and the server exits | Read the line: a missing file, the checkpoint or the safety config. Fix it, or go to the replay fallback. | "We'll switch to the recording of the same engine." |
| The page says "source: not started" with a reason | Same as above (this is `--error-page`). The page shows no state or action, because none was computed. | Same. |
| "not in the local Hugging Face cache" | WavLM is not cached on this machine. Use the replay fallback; cache WavLM later with internet on. | Same. |
| The latency is marked OVER BUDGET more than once | Restart once (**R**). If it happens again, switch to replay. | "This laptop is busy; here is the recorded run." |
| "disconnected, retrying" | Wait: the page retries every 2 s and replays the call from its start. If the server died, start it again (step 2). | "Reconnecting." |
| The microphone is absent (`--live`) | Do not use live on stage. Use the files or replay. | — |
| The browser shows nothing | Check the port in the console; the server prints the next free port if 8765 is busy. Rerun with `--port <that port>`. | — |

## Fallbacks, in this order
1. **Replay the recorded real-engine session** (no model, so it starts instantly; it is paced in real time):
   `.venv\Scripts\python scripts\run_demo.py --source replay --session logs\demo_sessions\d4_call_c_sad.jsonl`
   - Use `d4_call_b_fear.jsonl` for the fear call.
   - The stamp reads "REPLAY · recorded engine session"; the states shown are the recorded ones. Say "this is a recording of the real engine".
2. **The SAMPLE fixture:** `.venv\Scripts\python scripts\run_demo.py --source fixture`. It shows a **SAMPLE DATA** banner and is not model output: say so.
3. **Screenshots or slides.**
