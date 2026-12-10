#!/usr/bin/env bash
# Real-weight acceptance scenarios (plan §10.2) through the app's helper, one at a time, in order.
#   scripts/acceptance.sh <output-folder> [scenario …]   (scenarios: a2 a4 a5 a3 a7 a8 a10; default all)
# Results: <output-folder>/acceptance.jsonl, clips in <output-folder>/clips, exports in <output-folder>/export.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$(cd "${1:?output folder}" 2>/dev/null && pwd || (mkdir -p "$1" && cd "$1" && pwd))"
shift
name_of() {
  case "$1" in
    a2) echo a2_rewriterPreviewAndFast4 ;;
    a4) echo a4_pauseAndResumeIsBitIdentical ;;
    a5) echo a5_helperCrashDuringDenoiseThenResume ;;
    a3) echo a3_structuredPromptCaptionsAndA9Export ;;
    a7) echo a7_simulated32GBTier ;;
    a8) echo a8_portraitOneSecond ;;
    a10) echo a10_variationReusesTextFeatures ;;
    *) echo "unknown scenario $1" >&2; exit 2 ;;
  esac
}
SCENARIOS=("$@")
[[ ${#SCENARIOS[@]} -eq 0 ]] && SCENARIOS=(a2 a4 a5 a3 a7 a8 a10)
"$ROOT/scripts/gen-project.sh" >/dev/null || exit 1
(cd "$ROOT" && xcodebuild build-for-testing -project ReelStudio.xcodeproj -scheme ReelStudio -configuration Debug \
    -destination 'platform=macOS' -derivedDataPath "$ROOT/.build/dd-app" -skipPackagePluginValidation -skipMacroValidation \
    >"$OUT/build.log" 2>&1) || { echo "build failed: $OUT/build.log"; exit 1; }
status=0
for s in "${SCENARIOS[@]}"; do
  name="$(name_of "$s")"
  echo "== $s ($name)"
  (cd "$ROOT" && TEST_RUNNER_REEL_STUDIO_ACCEPTANCE_DIR="$OUT" xcodebuild test-without-building -project ReelStudio.xcodeproj \
      -scheme ReelStudio -configuration Debug -destination 'platform=macOS' -derivedDataPath "$ROOT/.build/dd-app" \
      "-only-testing:ReelStudioHostedTests/AcceptanceTests/$name()" >"$OUT/$s.log" 2>&1)
  rc=$?
  grep -E "ACCEPTANCE|recorded an issue|✘ Test|✔ Test" "$OUT/$s.log" | grep -v "\[Connection\]" | head -20
  [[ $rc -ne 0 ]] && status=$rc
done
exit $status
