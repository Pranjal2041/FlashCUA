# live: real-time computer use

**v1, frozen 2026-12-17** (git tag `live-v1` here and in `wt-qwen4`): Qwen4-35B-A3B NVFP4 on one Modal B300, 1920x1088 pictures every 100 ms,
one event a program. The vLLM side is `live/vllm.patch` on top of the commit in `live/VLLM_BASE` (the same as v1 serving).

A Mac app that sees, hears and acts, and a server on one Modal B300 that decides. Talk to it; it answers with mouse and keyboard.

    MAC=pranjal-mbp live/serve.sh        start the server on the B300 closest to the Mac (~2 min) and tell the app where it is. It stops by itself after 20 minutes without the app (IDLE=), 3 hours at most (HOURS=)
    Live (in Applications on the Mac)    the panel, top right. It starts paused; play: screen and microphone go live. Esc: stop, at once, anywhere
    live/serve.sh stop                   stop the server and the GPU

The app needs Screen Recording, Accessibility and Microphone (System Settings > Privacy & Security), once. Built with `live/push_mac.sh`, then `mac/bundle.sh` there.

## What happens
- Every 100 ms the app looks at the main screen (its own panel left out) and sends what changed: exact tiles, or, when that is sooner for a large change, H.265
  from the Mac's video chip (full resolution and colour). Nothing is queued: a frame is skipped while one is still leaving.
- Server: vision runs on the newest frame; while nothing is asked for, the model also reads every frame ahead, so a sentence only has to be added to it.
- The sound goes to the server; `asr/x2` writes it down beside the model, on the same GPU, and only while there is sound. 200 ms of silence end a sentence.
- A turn: frame (+ sentence) -> a short thought (Qwen4's "low"), then one RIL program. The app runs each event at its `>` and types text as it arrives.
- Each screenshot says how long after the last action it was taken, and what was wrong with that action's program, if anything.
- The next turn uses a frame taken after the last action was carried out (`"after_action": false` in the options, `--free` in `live run`: any newest frame).
- `noop!` leaves no trace in the context, so waiting costs none. Screenshots: at 22, all but 6 are collapsed; that context is built ahead.

## Files
`server.py` engine, sessions, speech process. `session.py` the loop. `ears.py` speech and pauses. `wire.py` messages. `prompt.txt` what the model is told. `modal_live.py`, `serve.sh` start.
`net/` the connection (Rust). `mac/` the app (Swift): `Eyes` screen, `Ears` sound, `Ril` online parser, `Hands` mouse and keyboard, `Session`, `App` panel, `Stage` a window to test on.
vLLM: branch `live` in `wt-qwen4` (v1 plus vision results kept by frame name).

## Testing
- `real/bench.py`: a real Linux desktop with real apps, checked by files, addresses and forms. A check that things still work, not something to tune on. `deskbench.py`: a pretend desktop in the Mac's test window. `desklook.sh "open chrome" [--nodock]`: every
  prompt and picture the model got in one such task.
- `client.py <endpoint>`: recorded screens at 10 per second, from here.
- `mactest.sh <name> <seconds> --say "..."` or `--hear <sound file on the Mac>`: a session on the Mac's own test window, behind everything, without touching the pointer. Then
  `timeline.py .run/mac_<name>.json [.run/session_<time>/]` draws what really happened (GPU lanes if the server was started with PROFILE=1).
- `apptest.sh <sound file> <seconds>`: the app itself the same way. `mac/hidtest.sh <minutes>`: the real mouse and keyboard, once nobody has touched the Mac for a minute.
- `serve.sh push`: new `session.py`, `ears.py`, `prompt.txt`, options for the next session, without a restart.
