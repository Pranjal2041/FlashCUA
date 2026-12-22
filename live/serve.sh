#!/usr/bin/env bash
# The live server on one Modal B300 close to the app (LIVE_MODEL=inkling: Inkling 2 Small on two B300s; =deepseek: DeepSeek-V4.1-Flash-1214 on two B300s; =glimmer: Muse Glimmer 1.5).
#   live/serve.sh                    start it (about 3-4 minutes); MAC=<ut name>: measure the distance from that machine; HOURS=3 at most, and it
#                                    stops by itself once nobody was connected for IDLE=20 minutes
#   live/serve.sh push [options]     session.py, wire.py, prompt.txt and settings (JSON) for the next session, without a restart
#   live/serve.sh log | stop
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; L="$ROOT/live"; export LIVE_RUN="${LIVE_RUN:-$L/.run}"; mkdir -p "$L/.run" "$LIVE_RUN"     # LIVE_RUN=<dir>: a second server beside the first (its run id, endpoint, sessions)
export MODAL_PROFILE="${MODAL_PROFILE:-base10infra}" MODAL_ENVIRONMENT="${MODAL_ENVIRONMENT:-pranjal-base10-infra-grant}"
MODAL="$ROOT/.modal_venv/bin/modal"; PY="$ROOT/.modal_venv/bin/python"
[ -f "$L/.run/key" ] || (umask 077; "$PY" -c "import secrets; print(secrets.token_hex(12))" > "$L/.run/key"); export LIVE_KEY="$(cat "$L/.run/key")"
ctl() { "$PY" - "$@" <<'PYEOF'
import sys, json, time, modal
from pathlib import Path
import os
L = Path(sys.argv[1]); box = modal.Dict.from_name("rt-live-box"); r = (Path(os.environ["LIVE_RUN"]) / "run_id").read_text().strip(); c = box.get(f"{r}/ctl") or {}
if sys.argv[2] == "push": c.update(version=time.time(), options=json.loads(sys.argv[3]) if len(sys.argv) > 3 else c.get("options", {}), files={n: (L / n).read_text() for n in ("session.py", "wire.py", "prompt.txt", "ears.py")})
if sys.argv[2] == "stop": c["stop"] = True
if sys.argv[2] == "log": c["log"] = time.time()
box[f"{r}/ctl"] = c; print(sys.argv[2], "ok")
PYEOF
}
case "${1:-serve}" in
  serve)
    "$L/net/build.sh" -q 2>/dev/null; S="$L/.build/src"; rm -rf "$S"; mkdir -p "$S/vllm_patch"; BASE="$(cat "$ROOT/v1/VLLM_BASE")"; W="$ROOT/wt-qwen4"
    (cd "$W" && git diff --name-only --diff-filter=d "$BASE" -- vllm | tar -c -T - | tar -x -C "$S/vllm_patch"); mkdir -p "$S/q4"; cp -r "$ROOT/q4/kern" "$S/q4/kern"; rm -rf "$S/q4/kern/old" "$S/q4/kern/__pycache__"; cp -r "$ROOT/v1" "$S/v1"; rm -rf "$S/v1/".[a-z]*; mkdir "$S/ril"; cp "$ROOT"/ril/*.py "$ROOT"/ril/*.jinja "$S/ril/"
    export RUN_ID="r$(date +%m%d%H%M%S)"; echo "$RUN_ID" > "$LIVE_RUN/run_id"; rm -f "$LIVE_RUN/endpoint"
    [ -n "${MAC:-}" ] && export MAC PROBE="ut exec @$MAC LIVE_KEY=$LIVE_KEY ~/live/net/target/release/livenet"
    # --detach: a lost heartbeat of this machine must not stop the server (seen twice on 2026-12-17). It stops by itself: IDLE, HOURS
    exec "$MODAL" run --detach "$L/modal_live.py::serve" --hours "${HOURS:-3}" --idle "${IDLE:-20}" --n "${N:-$(case "${LIVE_MODEL:-}" in inkling|deepseek) echo 2 ;; *) echo 4 ;; esac)}" ;;
  push) ctl "$L" push ${2:+"$2"} ;;
  log|stop) ctl "$L" "$1" ;;
esac
