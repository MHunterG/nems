#!/bin/sh
set -eu
cd "$(dirname "$0")"

case "$*" in
    ""|--kernel) ;;
    *) echo "usage: ./formal/check.sh [--kernel]" >&2; exit 2 ;;
esac
python3 audit.py
. ./lean-env.sh
version=$(lean --version)
echo "$version"
case "$version" in
    *"version $(cut -d: -f2 lean-toolchain | sed 's/^v//'),"*) ;;
    *) echo "Run the version selected by formal/lean-toolchain using elan." >&2; exit 1 ;;
esac

# Download only the transitive closure of the Mathlib imports, once per lock.
# On subsequent builds Lake validates dependencies and reuses compiled modules.
key=$(cat lean-toolchain lake-manifest.json lakefile.toml Reference.lean NemsPiReal.lean | python3 -c \
    'import hashlib,sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())')
stamp=".lake/packages/mathlib/.lake/build/nems-$key"
if [ ! -f "$stamp" ]; then
    echo "Preparing Mathlib for the pinned project"
    MATHLIB_NO_CACHE_ON_UPDATE=1 lake exe cache get $(awk '/^import Mathlib\./ {print $2}' Reference.lean NemsPiReal.lean)
    touch "$stamp"
fi

log=$(mktemp)
trap 'rm "$log"' EXIT
if ! lake build > "$log" 2>&1; then
    cat "$log" >&2
    exit 1
fi
# Lake replays the #print output even for a cached module. Never accept a
# missing report or substitute the historical axioms.txt for the live build.
python3 audit.py --log "$log" || { cat "$log" >&2; exit 1; }
if [ "$#" -eq 0 ]; then
    echo "Rechecking exported proofs in Nanoda"
    python3 recheck.py
fi
