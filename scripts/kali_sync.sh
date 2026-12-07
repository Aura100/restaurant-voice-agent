#!/usr/bin/env bash
set -euo pipefail

BRANCH="${1:-main}"
INTERVAL="${SYNC_INTERVAL_SECONDS:-5}"

echo "[kali-sync] Watching origin/${BRANCH} every ${INTERVAL}s (Ctrl+C to stop)..."

while true; do
  if git fetch origin "${BRANCH}" --quiet 2>/dev/null; then
    LOCAL_SHA="$(git rev-parse HEAD)"
    REMOTE_SHA="$(git rev-parse "origin/${BRANCH}")"
    if [[ "${LOCAL_SHA}" != "${REMOTE_SHA}" ]]; then
      echo "[kali-sync] New cloud changes detected (${REMOTE_SHA:0:7}). Pulling..."
      if git pull --ff-only origin "${BRANCH}"; then
        echo "[kali-sync] Updated cleanly to $(git log -1 --oneline)"
      else
        echo "[kali-sync] Fast-forward failed (you may have uncommitted local edits). Run 'git status'."
      fi
    fi
  fi
  sleep "${INTERVAL}"
done
