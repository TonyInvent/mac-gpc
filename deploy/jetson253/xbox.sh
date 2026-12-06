#!/usr/bin/env bash
set -euo pipefail
package=$(cd "$(dirname "$0")" && pwd)
repo="$package/MacMimic"
[[ -s "$repo/sim2real/build/jetson253/trial.sha256" ]] || {
  echo "Run bash prepare.sh with the MacMimic checkout first." >&2
  exit 1
}
exec bash "$repo/scripts/xbox300-vy050-macmimic-253.sh" "$@"
