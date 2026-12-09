#!/usr/bin/env bash
# Builds Reel Studio.app into bin/, signs it and checks that no model weights ended up inside.
#   scripts/build-app.sh               # Release, ad-hoc signature
#   scripts/build-app.sh --debug       # Debug build
#   scripts/build-app.sh --hardened    # with the hardened runtime
# Signing identity: REEL_STUDIO_SIGN_IDENTITY (default "-", ad hoc), e.g. a "Developer ID Application: …" name.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG=Release
HARDENED=0
for arg in "$@"; do
  case "$arg" in
    --debug) CONFIG=Debug ;;
    --hardened) HARDENED=1 ;;
    *) echo "unknown option $arg" >&2; exit 2 ;;
  esac
done
IDENTITY="${REEL_STUDIO_SIGN_IDENTITY:--}"
BUILD_ID="$(date +%Y%m%d%H%M%S)-$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo local)"
log="$ROOT/.build/build-app.log"
mkdir -p "$ROOT/.build" "$ROOT/bin"
"$ROOT/scripts/gen-project.sh" >/dev/null
echo "Building Reel Studio ($CONFIG, build $BUILD_ID) → $log"
(cd "$ROOT" && xcodebuild build -project ReelStudio.xcodeproj -scheme ReelStudio -configuration "$CONFIG" \
    -destination 'platform=macOS' -derivedDataPath "$ROOT/.build/dd-app" -skipPackagePluginValidation \
    -skipMacroValidation REEL_STUDIO_BUILD_ID="$BUILD_ID" >"$log" 2>&1) || { grep -E "error:" "$log" | head -20; exit 1; }
built="$ROOT/.build/dd-app/Build/Products/$CONFIG/Reel Studio.app"
app="$ROOT/bin/Reel Studio.app"
rm -rf "$app"
cp -R "$built" "$app"

# Never ship weights: no safetensors/gguf/npz, and no data file over 50 MB (executables are exempt: MLX is linked
# statically, which makes them about 50 MB).
bad=$(find "$app" \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.npz' \) -print)
while IFS= read -r f; do
  [[ -z "$f" ]] && continue
  file -b "$f" | grep -q "Mach-O" || bad+=$'\n'"$f"
done < <(find "$app" -type f -size +50M)
bad="$(echo "$bad" | sed '/^$/d')"
if [[ -n "$bad" ]]; then echo "✘ The app contains model weights or very large files:"; echo "$bad"; exit 1; fi
echo "✔ No model weights in the app ($(du -sh "$app" | cut -f1))"

# MLX needs its Metal library next to the helper.
xpc="$app/Contents/XPCServices/GenerationService.xpc"
if ! find "$xpc" -name 'default.metallib' | grep -q .; then echo "✘ No MLX metallib in the helper bundle"; exit 1; fi

opts=(--force --sign "$IDENTITY" --timestamp=none)
[[ $HARDENED -eq 1 ]] && opts+=(--options runtime)
# Inside out: helper first, then the app.
codesign "${opts[@]}" "$xpc"
codesign "${opts[@]}" "$app"
codesign --verify --deep --strict "$app"
echo "✔ Signed ($([[ "$IDENTITY" == "-" ]] && echo ad hoc || echo "with the configured identity")) and verified"
echo "OK: $app"
