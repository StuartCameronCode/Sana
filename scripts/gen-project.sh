#!/usr/bin/env bash
# Generates ReelStudio.xcodeproj from project.yml (the project file is not committed).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if ! command -v xcodegen >/dev/null; then
  echo "xcodegen not found: brew install xcodegen" >&2
  exit 1
fi
(cd "$ROOT" && xcodegen generate --spec project.yml --quiet)
echo "Generated $ROOT/ReelStudio.xcodeproj"
