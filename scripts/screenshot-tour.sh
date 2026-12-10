#!/usr/bin/env bash
# Screenshots of Reel Studio's screens with demo data, in a sandbox folder (the user's library, queue and
# preferences are not touched). Captures only the app's own windows.
#   scripts/screenshot-tour.sh <output-folder>
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:?output folder}"
mkdir -p "$OUT"
SANDBOX="$(mktemp -d /tmp/reel-studio-tour.XXXXXX)"
APP="$ROOT/.build/dd-app/Build/Products/Debug/Reel Studio.app"
[[ -d "$APP" ]] || { echo "Build the Debug app first (scripts/test-app.sh or xcodebuild)"; exit 1; }
"$APP/Contents/MacOS/Reel Studio" -ReelStudioSandbox "$SANDBOX" -ReelStudioDemoBackend YES -ReelStudioTour YES \
    -ApplePersistenceIgnoreState YES >"$SANDBOX/app.log" 2>&1 &
pid=$!
TOUR="$SANDBOX/tour"
deadline=$((SECONDS + 600))
while kill -0 $pid 2>/dev/null && [[ $SECONDS -lt $deadline ]]; do
  for ready in "$TOUR"/*.ready; do
    [[ -e "$ready" ]] || continue
    stem="$(basename "$ready" .ready)"
    [[ -e "$TOUR/$stem.done" ]] && continue
    wid="$(cat "$ready")"
    screencapture -x -o -l "$wid" "$OUT/phase4_${stem#*-}.png" && echo "captured $stem"
    touch "$TOUR/$stem.done"
  done
  [[ -e "$TOUR/tour.finished" ]] && break
  sleep 0.2
done
sleep 1
kill $pid 2>/dev/null || true
rm -rf "$SANDBOX"
