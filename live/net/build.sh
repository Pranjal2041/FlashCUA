#!/bin/bash
# Builds the library and the test tool; the toolchain is the project's own (.rustup, .cargo).
cd "$(dirname "$0")" && R=$(cd ../.. && pwd); export RUSTUP_HOME=$R/.rustup CARGO_HOME=$R/.cargo CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$R/.target}
PATH=$(ls -d $RUSTUP_HOME/toolchains/*/bin):$PATH cargo build --release "$@"
