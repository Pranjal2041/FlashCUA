#!/bin/bash
# The connection alone, on the real path (about a minute of B300, no model): see hosts.py. From the Mac: MAC=pranjal-mbp ./check.sh
cd "$(dirname "$0")" && R=$(cd ../.. && pwd); ./build.sh -q; [ -n "$MAC" ] && export PROBE="ut exec @$MAC ~/live/net/target/release/livenet" SIZES='~/live/net/sizes.txt'; exec $R/.modal_venv/bin/modal run hosts.py "$@"
