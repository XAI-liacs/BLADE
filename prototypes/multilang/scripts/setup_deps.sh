#!/usr/bin/env bash
# Fetch the pinned native dependencies and build the BBOB driver (prototype).
#
#   prototypes/multilang/scripts/setup_deps.sh
#
# Everything goes to $BLADE_NATIVE_CACHE (default ~/.cache/iohblade/native).
# Needs network access once; candidate builds afterwards work offline.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE="${BLADE_NATIVE_CACHE:-$HOME/.cache/iohblade/native}"
IOH_TAG="v0.4.2"        # = ioh==0.4.2 in BBOB_SBOX's evaluation environment
EIGEN_VERSION="3.4.0"
mkdir -p "$CACHE/bin" "$CACHE/obj"

# --- IOHexperimenter (C++ core of the Python ioh package) -------------------
IOH="$CACHE/ioh-$IOH_TAG"
if [ ! -d "$IOH/include" ]; then
    git clone -q --depth 1 --branch "$IOH_TAG" \
        https://github.com/IOHprofiler/IOHexperimenter.git "$IOH"
    git -C "$IOH" submodule update -q --init --depth 1 external/fmt
fi

# --- Eigen (C++ library set) -------------------------------------------------
EIGEN="$CACHE/eigen-$EIGEN_VERSION"
if [ ! -d "$EIGEN/Eigen" ]; then
    curl -sSfL "https://gitlab.com/libeigen/eigen/-/archive/$EIGEN_VERSION/eigen-$EIGEN_VERSION.tar.gz" \
        | tar -xz -C "$CACHE"
fi

# --- Driver ------------------------------------------------------------------
CXXFLAGS=(-std=c++17 -O2 -DFMT_HEADER_ONLY -I"$IOH/include" -I"$IOH/external/fmt/include"
          -I"$IOH/src/registry" -I"$HERE/include")
if [ ! -f "$CACHE/obj/ioh_bbob.o" ]; then
    echo "Building IOH BBOB/SBOX registry (once, ~30 s)..."
    g++ "${CXXFLAGS[@]}" -c "$IOH/src/registry/bbob.cpp" -o "$CACHE/obj/ioh_bbob.o"
fi
if [ ! -f "$CACHE/bin/blade_bbob_driver" ] || \
   [ "$HERE/driver/driver.cpp" -nt "$CACHE/bin/blade_bbob_driver" ] || \
   [ "$HERE/include/blade_native.h" -nt "$CACHE/bin/blade_bbob_driver" ]; then
    echo "Building driver..."
    g++ "${CXXFLAGS[@]}" "$HERE/driver/driver.cpp" "$CACHE/obj/ioh_bbob.o" -ldl \
        -o "$CACHE/bin/blade_bbob_driver"
fi

# --- Rust library set: fetch and pre-build the crates -------------------------
RUST_WS="$CACHE/rust-workspace"
mkdir -p "$RUST_WS"
cp -r "$HERE/preludes/rust/." "$RUST_WS/"
cp "$HERE/include/blade_native.h" "$RUST_WS/" 2>/dev/null || true
if [ ! -f "$RUST_WS/src/candidate.rs" ]; then
    cp "$HERE/candidates/rust/parity.rs" "$RUST_WS/src/candidate.rs"
fi
(cd "$RUST_WS" && cargo fetch -q && cargo build -q --release)

# --- Go library set: download gonum into the module cache --------------------
GO_WS="$CACHE/go-workspace"
mkdir -p "$GO_WS"
cp -r "$HERE/preludes/go/." "$GO_WS/"
cp "$HERE/include/blade_native.h" "$GO_WS/"
if [ ! -f "$GO_WS/candidate.go" ]; then
    cp "$HERE/candidates/go/parity.go" "$GO_WS/candidate.go"
fi
# Blank imports of the allowed packages keep gonum in go.mod/go.sum (tidy)
# and pre-compile them into the Go build cache.
cat > "$GO_WS/deps.go" <<'GO'
package main

import (
	_ "gonum.org/v1/gonum/floats"
	_ "gonum.org/v1/gonum/mat"
	_ "gonum.org/v1/gonum/stat"
	_ "gonum.org/v1/gonum/stat/distuv"
)
GO
(cd "$GO_WS" && go mod tidy && go build -buildmode=c-shared -o libcandidate.so .)

echo "Native cache ready: $CACHE"
