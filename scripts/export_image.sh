#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
image="${1:-${VOXSTREAM_IMAGE:-voxstream:0.1.0}}"
output="${2:-$repo_root/dist/voxstream-image-amd64.tar.gz}"

mkdir -p "$(dirname -- "$output")"
tmp_output="${output}.tmp"
trap 'rm -f "$tmp_output"' EXIT

printf 'Exporting %s to %s\n' "$image" "$output"
docker save "$image" | gzip -1 > "$tmp_output"
mv "$tmp_output" "$output"
trap - EXIT

checksum="$(sha256sum "$output" | awk '{print $1}')"
printf '%s  %s\n' "$checksum" "$(basename -- "$output")" > "${output}.sha256"
printf 'Archive: %s\n' "$output"
cat "${output}.sha256"
