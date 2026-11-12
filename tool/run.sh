#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
IN_FASTA="$1"
OUT_AFA="$2"
THREADS="${3:-8}"

if [ ! -x "$DIR/msa_align" ]; then
    "$DIR/build.sh"
fi

OMP_NUM_THREADS="$THREADS" exec "$DIR/msa_align" "$IN_FASTA" "$OUT_AFA" "$THREADS"
