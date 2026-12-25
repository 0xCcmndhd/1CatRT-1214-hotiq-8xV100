#!/usr/bin/env bash
# rollback.sh <engine source vllm dir> <venv site-packages vllm dir> <backup dir>
#
# Restores the tree saved by apply.sh: removes the files the overlay added and puts
# the originals back into both trees, then checks every restored file against the
# baseline sha256 in the saved MANIFEST.
set -euo pipefail

[ $# -eq 3 ] || { echo "usage: rollback.sh <src vllm> <venv vllm> <backup dir>" >&2; exit 2; }
SRC=$(realpath "$1"); VENV=$(realpath "$2"); BACKUP=$3
die() { echo "rollback: REFUSED: $*" >&2; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

[ -d "$BACKUP" ] || die "no backup dir $BACKUP"
[ -f "$BACKUP/MANIFEST" ] || die "no MANIFEST in $BACKUP"
[ -f "$BACKUP/ADDED" ] || die "no ADDED list in $BACKUP"

while IFS= read -r rel; do
  [ -n "$rel" ] || continue
  rm -f "$SRC/$rel" "$VENV/$rel"
done < "$BACKUP/ADDED"

for tree in src venv; do
  [ -d "$BACKUP/$tree" ] || continue
  (cd "$BACKUP/$tree" && find . -type f | while IFS= read -r f; do
    rel=${f#./}
    dst=$([ "$tree" = src ] && echo "$SRC" || echo "$VENV")
    mkdir -p "$(dirname "$dst/$rel")"
    cp -p "$f" "$dst/$rel"
  done)
done

# verify against the baseline hashes
while IFS=$'\t' read -r rel base new; do
  case "$rel" in \#*|"") continue;; esac
  [ "$base" = NEW ] && continue
  for tree in "$SRC" "$VENV"; do
    [ "$(sha "$tree/$rel")" = "$base" ] || die "restored $tree/$rel does not match its baseline"
  done
done < "$BACKUP/MANIFEST"
echo "rollback: restored from $BACKUP"
