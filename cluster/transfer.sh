#!/usr/bin/env bash
# Run on the Mac. Use a fresh directory per rental, and leave prior backups intact.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
: "${GPU_HOST:?Set GPU_HOST to your SSH destination}"
: "${RENTAL_ID:?Set RENTAL_ID to the rental start in UTC, e.g. 20261228T090000Z}"
[[ $RENTAL_ID =~ ^[0-9]{8}T[0-9]{6}Z$ && $GPU_HOST != -* ]] || exit 2
remote="pico-$RENTAL_ID"
local_dir="artifacts/$remote"
umask 077
mkdir -p "$local_dir"
case ${1:-} in
  deploy)
    python3 cluster/package_runtime.py
    # The remote directory uses the validated local UTC timestamp.
    # shellcheck disable=SC2029
    ssh "$GPU_HOST" "umask 077 && mkdir '$remote'"
    cp artifacts/gpu-runtime.tar.gz{,.sha256} "$local_dir/"
    scp "$local_dir"/gpu-runtime.tar.gz{,.sha256} "$GPU_HOST:$remote/"
    # The remote directory uses the validated local UTC timestamp.
    # shellcheck disable=SC2029
    ssh "$GPU_HOST" "cd '$remote' && sha256sum -c gpu-runtime.tar.gz.sha256 && tar -xzf gpu-runtime.tar.gz"
    echo "Remote directory: $remote"
    ;;
  backup)
    dest=$(mktemp -d "$local_dir/backup-XXXXXX")
    scp -r "$GPU_HOST:$remote/artifacts" "$dest/"
    test -n "$(find "$dest/artifacts" -type f -size +0c -print -quit)"
    echo "Copied to $dest. Verify the evidence before release."
    ;;
  *)
    echo 'Usage: bash cluster/transfer.sh deploy|backup' >&2
    exit 2
    ;;
esac
