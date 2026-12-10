#!/usr/bin/env bash
# Packages Reel Studio.app as a drag-to-Applications disk image for sharing with the team, then mounts it and checks it.
#   scripts/build-dmg.sh                 # Release build (ad hoc, via build-app.sh) → dist/Reel-Studio-<ver>-<sha>-arm64.dmg
#   scripts/build-dmg.sh --skip-build    # package the existing bin/Reel Studio.app
#   scripts/build-dmg.sh --hardened      # passed through to build-app.sh
# REEL_STUDIO_SIGN_IDENTITY (see build-app.sh) is passed through; with a real identity the DMG is signed too.
# The image is not notarised: recipients follow "Read Me First.txt" to get past Gatekeeper.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SKIP_BUILD=0
BUILD_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --skip-build) SKIP_BUILD=1 ;;
    --hardened) BUILD_ARGS+=(--hardened) ;;
    *) echo "unknown option $arg" >&2; exit 2 ;;
  esac
done
if [[ $SKIP_BUILD -eq 1 && ${#BUILD_ARGS[@]} -gt 0 ]]; then
  echo "--hardened needs a build: drop --skip-build, or run scripts/build-app.sh --hardened first" >&2; exit 2
fi
IDENTITY="${REEL_STUDIO_SIGN_IDENTITY:--}"
app="$ROOT/bin/Reel Studio.app"
readme="$ROOT/Packaging/dmg/Read Me First.txt"
log="$ROOT/.build/build-dmg.log"
mkdir -p "$ROOT/.build" "$ROOT/dist"
: >"$log"

# 1. Build (build-app.sh checks for weights, the helper's metallib, and signs and verifies the app).
if [[ $SKIP_BUILD -eq 0 ]]; then
  "$ROOT/scripts/build-app.sh" ${BUILD_ARGS[@]+"${BUILD_ARGS[@]}"}
elif [[ ! -d "$app" ]]; then
  echo "✘ $app not found: run scripts/build-app.sh first, or drop --skip-build" >&2
  exit 1
fi
[[ -f "$readme" ]] || { echo "✘ Missing $readme" >&2; exit 1; }

# 2. Check the app.
codesign --verify --deep --strict "$app"
helper="$app/Contents/XPCServices/GenerationService.xpc/Contents/MacOS/GenerationService"
for exe in "$app/Contents/MacOS/Reel Studio" "$helper"; do
  archs="$(lipo -archs "$exe")"
  [[ " $archs " == *" arm64 "* ]] || { echo "✘ $(basename "$exe") has no arm64 slice ($archs)" >&2; exit 1; }
done
plist="$app/Contents/Info.plist"
version="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$plist")"
build_id="$(/usr/libexec/PlistBuddy -c 'Print :ReelStudioBuildID' "$plist")"

# 3. Name: version, commit (+ -dirty for uncommitted changes) and architecture.
sha="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo local)"
[[ -n "$(git -C "$ROOT" status --porcelain 2>/dev/null)" ]] && sha+="-dirty"
name="Reel-Studio-$version-$sha-arm64"
dmg="$ROOT/dist/$name.dmg"
volname="Reel Studio $version"

# 4. Stage: the app, an Applications shortcut to drag it onto, and the read-me.
stage="$ROOT/.build/dmg-staging"
rm -rf "$stage"
mkdir -p "$stage"
ditto "$app" "$stage/Reel Studio.app"
ln -s /Applications "$stage/Applications"
cp "$readme" "$stage/"

# 5. Create a compressed (LZMA) read-only image.
echo "Creating $dmg → $log"
rm -f "$dmg" "$dmg.sha256"
hdiutil create -volname "$volname" -srcfolder "$stage" -fs HFS+ -format ULMO -ov "$dmg" >>"$log" 2>&1 \
  || { tail -20 "$log" >&2; exit 1; }
rm -rf "$stage"

# 6. An ad-hoc signature on a disk image does nothing, so only sign it with a real identity.
if [[ "$IDENTITY" != "-" ]]; then
  codesign --force --sign "$IDENTITY" --timestamp "$dmg"
  echo "✔ Signed the disk image with the configured identity"
fi

# 7. Verify: checksum, then mount it read-only and check what a recipient will see.
hdiutil verify "$dmg" >>"$log" 2>&1 || { tail -20 "$log" >&2; echo "✘ hdiutil verify failed" >&2; exit 1; }
mnt="$(mktemp -d "${TMPDIR:-/tmp}/reel-studio-dmg.XXXXXX")"
cleanup() { hdiutil detach "$mnt" -quiet >/dev/null 2>&1 || hdiutil detach "$mnt" -force -quiet >/dev/null 2>&1 || true; rmdir "$mnt" 2>/dev/null || true; }
trap cleanup EXIT
hdiutil attach -nobrowse -readonly -noautoopen -mountpoint "$mnt" "$dmg" >>"$log" 2>&1 \
  || { tail -20 "$log" >&2; echo "✘ Could not mount the image" >&2; exit 1; }
fail() { echo "✘ $*" >&2; exit 1; }
[[ -d "$mnt/Reel Studio.app" ]] || fail "No Reel Studio.app in the image"
[[ -L "$mnt/Applications" && "$(readlink "$mnt/Applications")" == /Applications ]] || fail "No Applications link in the image"
[[ -f "$mnt/Read Me First.txt" ]] || fail "No Read Me First.txt in the image"
codesign --verify --deep --strict "$mnt/Reel Studio.app" || fail "The app in the image fails codesign --verify"
mounted_id="$(/usr/libexec/PlistBuddy -c 'Print :ReelStudioBuildID' "$mnt/Reel Studio.app/Contents/Info.plist")"
[[ "$mounted_id" == "$build_id" ]] || fail "Build ID in the image ($mounted_id) differs from bin/ ($build_id)"
cleanup
trap - EXIT
echo "✔ Image verified: app (signature OK, build $build_id), Applications link, read-me"

# 8. Checksum next to the image (file name only, so recipients can run shasum -c).
(cd "$ROOT/dist" && shasum -a 256 "$name.dmg" >"$name.dmg.sha256")
echo "OK: $dmg ($(du -h "$dmg" | awk '{print $1}'), Reel Studio $version, build $build_id)"
echo "    $dmg.sha256"
if [[ "$IDENTITY" == "-" ]]; then
  echo "    Ad hoc and not notarised: recipients will see a Gatekeeper warning (see Read Me First.txt)."
fi
