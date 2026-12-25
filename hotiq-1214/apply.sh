#!/usr/bin/env bash
# apply.sh <engine source vllm dir> <venv site-packages vllm dir> <backup dir>
#
# Installs the hotiq-1214 delta overlay into an engine tree that already carries the
# upstream stack (1CatRT V1 899e9ed331 + Volta sPLIt + Volta Max uPLIft + AmPLIfy kit
# PP3KIT23-over-cut). MANIFEST lines: <path relative to the vllm package> <baseline
# sha256 or NEW> <new sha256>.
#
# Order: (1) every overlay file has its new sha256; (2) BOTH trees hold the baseline
# (changed files have the baseline sha256, NEW files are absent); (3) the backup dir
# does not exist yet and receives the originals of both trees; (4) the new files are
# copied into both trees; (5) every file in both trees has its new sha256.
# Any failure in 1-3 changes nothing. rollback.sh restores the backup byte for byte.
set -euo pipefail

KIT=$(cd "$(dirname "$0")" && pwd)
MANIFEST=$KIT/MANIFEST
[ $# -eq 3 ] || { echo "usage: apply.sh <src vllm> <venv vllm> <backup dir>" >&2; exit 2; }
SRC=$(realpath "$1"); VENV=$(realpath "$2"); BACKUP=$3
FILES=$KIT/files
die() { echo "apply: REFUSED: $*" >&2; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

[ -f "$MANIFEST" ] || die "no manifest $MANIFEST"
[ "$SRC" != "$VENV" ] || die "the two trees are the same directory"
mapfile -t ROWS < <(grep -v '^#' "$MANIFEST" | grep -v '^$')
[ ${#ROWS[@]} -gt 0 ] || die "empty manifest"
echo "apply: hotiq-1214 overlay, ${#ROWS[@]} files"

# 1. the overlay's own files
for row in "${ROWS[@]}"; do
  IFS=$'\t' read -r rel base new <<<"$row"
  [ -f "$FILES/$rel" ] || die "overlay file missing: $rel"
  [ "$(sha "$FILES/$rel")" = "$new" ] || die "overlay file $rel does not have its manifest sha256"
done

# 2. both trees hold the baseline
for tree in "$SRC" "$VENV"; do
  [ -d "$tree" ] || die "no directory $tree"
  for row in "${ROWS[@]}"; do
    IFS=$'\t' read -r rel base new <<<"$row"
    if [ "$base" = NEW ]; then
      [ ! -e "$tree/$rel" ] || die "$tree/$rel exists, the overlay adds it (already applied?)"
    else
      [ -f "$tree/$rel" ] || die "$tree/$rel is missing"
      got=$(sha "$tree/$rel")
      [ "$got" = "$base" ] || die "$tree/$rel is not the baseline (sha256 $got, want $base)"
    fi
  done
done
echo "apply: both trees hold the baseline for every file"

# 3. backup
[ ! -e "$BACKUP" ] || die "backup dir $BACKUP exists; give a new one"
mkdir -p "$BACKUP/src" "$BACKUP/venv"
: > "$BACKUP/ADDED"
for row in "${ROWS[@]}"; do
  IFS=$'\t' read -r rel base new <<<"$row"
  if [ "$base" = NEW ]; then
    echo "$rel" >> "$BACKUP/ADDED"
  else
    mkdir -p "$(dirname "$BACKUP/src/$rel")" "$(dirname "$BACKUP/venv/$rel")"
    cp -p "$SRC/$rel" "$BACKUP/src/$rel"
    cp -p "$VENV/$rel" "$BACKUP/venv/$rel"
  fi
done
cp -p "$MANIFEST" "$BACKUP/MANIFEST"

# 4. copy the new files into both trees
for tree in "$SRC" "$VENV"; do
  for row in "${ROWS[@]}"; do
    IFS=$'\t' read -r rel base new <<<"$row"
    mkdir -p "$(dirname "$tree/$rel")"
    cp "$FILES/$rel" "$tree/$rel.tmp.$$"
    mv "$tree/$rel.tmp.$$" "$tree/$rel"
  done
done

# 5. verify
for tree in "$SRC" "$VENV"; do
  for row in "${ROWS[@]}"; do
    IFS=$'\t' read -r rel base new <<<"$row"
    [ "$(sha "$tree/$rel")" = "$new" ] || die "post-check failed: $tree/$rel"
  done
done
echo "apply: ${#ROWS[@]} files installed into both trees; backup at $BACKUP"
