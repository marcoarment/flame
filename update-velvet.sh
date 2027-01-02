#!/bin/sh
# Copies the sources of the Velvet MP3 encoder that FLAME contains from a checkout of
# https://github.com/marcoarment/velvet-mp3 into lame/velvet, unchanged. Code goes only in this direction:
# Velvet MP3 is public domain and was written without LAME's source, and nothing of FLAME may go into it.
#
#   ./update-velvet.sh /path/to/velvet-mp3 [commit]
set -e
here=$(cd "$(dirname "$0")" && pwd)
from=${1:?usage: update-velvet.sh CHECKOUT [COMMIT]}
commit=$(git -C "$from" rev-parse --verify "${2:-HEAD}^{commit}")
to=$here/lame/velvet
rm -rf "$to"
mkdir -p "$to"
git -C "$from" archive "$commit" Cargo.toml Cargo.lock LICENSE-0BSD LICENSE-CC0 build.rs src \
    capi/Cargo.toml capi/Cargo.lock capi/include capi/src | tar x -C "$to"
echo "$commit" > "$to/COMMIT"
echo "lame/velvet is now velvet-mp3 $commit"
