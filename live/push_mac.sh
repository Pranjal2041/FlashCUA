#!/bin/bash
# Copies the app's sources to the Mac and builds them there.
cd "$(dirname "$0")"; M=${MAC:-pranjal-mbp}; T=$(mktemp -d); tar czf $T/a.tgz net/Cargo.toml net/Cargo.lock net/src net/build.sh net/sizes.txt mac/Package.swift mac/Sources $(ls -d mac/*.sh mac/*.plist 2>/dev/null); ut cp $T/a.tgz $M:/Users/pranjal/live/a.tgz > /dev/null; rm -r $T
ut exec @$M 'cd ~/live && tar xzf a.tgz && rm a.tgz && (cd net && cargo build --release 2>&1 | grep -E "^error|Finished") && cd mac && swift build -c release 2>&1 | grep -E "error|warning: unre|Compiling|Build complete" | head -40'
