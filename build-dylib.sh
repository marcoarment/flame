#!/bin/bash
# Builds the universal libmp3lame.dylib (x86_64 for macOS 10.12+, arm64 for 11.0+) from ./lame, as Forecast ships it.
# Needs Rust for the Velvet encoder, with both targets: rustup target add x86_64-apple-darwin aarch64-apple-darwin
# The oldest Intel system is Rust's: 10.12 since Rust 1.74. Before Velvet it was 10.11.
# Each architecture is built with LAME's own configure/make so its SIMD routines (SSE2/AVX2/AVX-512 on Intel with
# runtime dispatch, NEON on ARM) are included. The library's install name is the one Forecast loads it by, from the
# app bundle's Frameworks folder; change it with install_name_tool to use the library elsewhere.
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC="${LAME_SRC:-$ROOT/lame}"
OUT="${LAME_OUT:-$ROOT/libmp3lame.dylib}"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

build() { # arch, host triplet, min macOS
    cp -R "$SRC" "$BUILD/$1"
    cd "$BUILD/$1"
    if [ -f Makefile ]; then make distclean > /dev/null; fi   # the command-line encoder was built in ./lame
    chmod +x configure config.guess config.sub install-sh missing depcomp compile
    export MACOSX_DEPLOYMENT_TARGET="$3"   # for cargo
    CC="clang -arch $1 -mmacosx-version-min=$3" ./configure --host="$2" --enable-shared --disable-static \
        --disable-frontend --disable-decoder --disable-dependency-tracking > "$BUILD/configure-$1.log"
    make -j"$(sysctl -n hw.ncpu)" > "$BUILD/make-$1.log" 2>&1 || { tail -30 "$BUILD/make-$1.log"; exit 1; }
    cp libmp3lame/.libs/libmp3lame.0.dylib "$BUILD/libmp3lame-$1.dylib"
}
build x86_64 x86_64-apple-darwin 10.12
build arm64 aarch64-apple-darwin 11.0

lipo -create -output "$OUT" "$BUILD/libmp3lame-x86_64.dylib" "$BUILD/libmp3lame-arm64.dylib"
install_name_tool -id @executable_path/../Frameworks/libmp3lame.dylib "$OUT"
lipo -info "$OUT"
