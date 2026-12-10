#!/usr/bin/env bash
# Hosted tests: run inside Reel Studio.app against its real embedded GenerationService (demo backend),
# including a helper crash.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
log="$ROOT/.build/test-app.log"
mkdir -p "$ROOT/.build"
"$ROOT/scripts/gen-project.sh" >/dev/null || exit 1
echo "== Reel Studio hosted tests → $log"
(cd "$ROOT" && xcodebuild test -project ReelStudio.xcodeproj -scheme ReelStudio -configuration Debug \
    -destination 'platform=macOS' -derivedDataPath "$ROOT/.build/dd-app" -skipPackagePluginValidation \
    -skipMacroValidation -parallel-testing-enabled NO REEL_STUDIO_BUILD_ID="test-$(date +%s)" "$@" >"$log" 2>&1)
rc=$?
grep -E "^(✔|✘) |error: |recorded an issue|Test run with|\\*\\* TEST" "$log" | grep -v -e "^✔ Test .* passed after" -e "\[Connection\]" | head -100
echo "   (exit $rc)"
exit $rc
