#!/usr/bin/env bash
set -euo pipefail

# When started as root (e.g., to remap host NAS PUID/PGID), update the aiupscale
# account and immediately drop privileges via gosu before launching the worker.
if [ "$(id -u)" -eq 0 ]; then
    TARGET_UID="${PUID:-1000}"
    TARGET_GID="${PGID:-1000}"
    if [ "$(id -g aiupscale)" != "${TARGET_GID}" ]; then
        groupmod -o -g "${TARGET_GID}" aiupscale
    fi
    if [ "$(id -u aiupscale)" != "${TARGET_UID}" ]; then
        usermod -o -u "${TARGET_UID}" aiupscale
    fi
    chown -R "${TARGET_UID}:${TARGET_GID}" \
        "${AIUPSCALE_DATA_DIR:-/data}" \
        "${AIUPSCALE_CACHE_DIR:-/cache}" 2>/dev/null || true
    exec gosu aiupscale aiupscale-worker "$@"
fi

exec aiupscale-worker "$@"
