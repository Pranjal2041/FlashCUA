#!/bin/bash
# Live.app from the built program, signed with the user's own identity so that the permissions given to it survive a rebuild.
cd "$(dirname "$0")"; A=Live.app; rm -rf $A; mkdir -p $A/Contents/MacOS; cp Info.plist $A/Contents/; cp .build/release/Live $A/Contents/MacOS/Live
ID=$(security find-identity -v -p codesigning | awk '/Apple Development|Developer ID/{print $2; exit}'); codesign --force --sign "${ID:--}" $A 2>&1 | grep -v replacing; codesign -dv $A 2>&1 | grep -E "Identifier|Signature" | head -2
