#!/usr/bin/env bash
# Unit and parity tests on the tiny fixtures (Debug). SwiftPM on the command line cannot build MLX's Metal
# shaders, so this uses xcodebuild.
#   scripts/test.sh                      # all packages (and the app-code MLX check)
#   scripts/test.sh SanaVideoMLX [args]  # one package; extra args go to xcodebuild (e.g. -only-testing:...)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ $# -eq 0 ]]; then PACKAGES=(SanaVideoMLX SanaPipeline ReelStudioKit); else PACKAGES=("$1"); shift; fi
CONFIG="${CONFIGURATION:-Debug}"
status=0
for pkg in "${PACKAGES[@]}"; do
  scheme="$pkg"
  [[ "$pkg" == SanaPipeline ]] && scheme="SanaPipeline-Package"
  [[ "$pkg" == ReelStudioKit ]] && scheme="ReelStudioKit-Package"
  log="$ROOT/.build/test-$pkg.log"
  mkdir -p "$ROOT/.build"
  echo "== $pkg ($CONFIG) → $log"
  (cd "$ROOT/Packages/$pkg" && xcodebuild test -scheme "$scheme" -destination 'platform=macOS' \
      -configuration "$CONFIG" -derivedDataPath "$ROOT/.build/dd" -skipPackagePluginValidation -skipMacroValidation -parallel-testing-enabled NO "$@" >"$log" 2>&1)
  rc=$?
  grep -E "^(✔|✘) |error: |recorded an issue|Test run with|\\*\\* TEST" "$log" | grep -v "^✔ Test .* passed after" | head -200
  echo "   $(grep -E "Test run with|tests? failed" "$log" | tail -1) (exit $rc)"
  [[ $rc -ne 0 ]] && status=$rc
done
# The app process never runs MLX: no MLX imports in the app or in ReelStudioCore (they run in the helper).
if [[ " ${PACKAGES[*]} " == *" ReelStudioKit "* ]]; then
  hits=$(grep -rlE "^import (MLX|MLXNN|MLXRandom|MLXFast|SanaVideoMLX)$" "$ROOT/App/ReelStudio" "$ROOT/Packages/ReelStudioKit/Sources/ReelStudioCore" "$ROOT/Packages/ReelStudioKit/Sources/GenerationXPC" 2>/dev/null)
  if [[ -n "$hits" ]]; then echo "✘ MLX imported in app-process code:"; echo "$hits"; status=1; else echo "✔ No MLX imports in app-process code"; fi
fi
exit $status
