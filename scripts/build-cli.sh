#!/usr/bin/env bash
# Release build of video25-cli into bin/ (with the MLX Metal library bundle next to it).
#   scripts/build-cli.sh && bin/video25-cli --help
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG="${CONFIGURATION:-Release}"
log="$ROOT/.build/build-cli.log"
mkdir -p "$ROOT/.build" "$ROOT/bin"
echo "Building video25-cli ($CONFIG) → $log"
(cd "$ROOT/Packages/SanaPipeline" && xcodebuild build -scheme video25-cli -destination 'platform=macOS' \
    -configuration "$CONFIG" -derivedDataPath "$ROOT/.build/dd" -skipPackagePluginValidation -skipMacroValidation \
    >"$log" 2>&1) || { grep -E "error:" "$log" | head -20; exit 1; }
products="$ROOT/.build/dd/Build/Products/$CONFIG"
cp "$products/video25-cli" "$ROOT/bin/"
rm -rf "$ROOT/bin/"*.bundle
for b in "$products"/*.bundle; do cp -R "$b" "$ROOT/bin/"; done
echo "OK: $ROOT/bin/video25-cli"
