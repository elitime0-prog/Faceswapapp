#!/usr/bin/env bash
# Build FaceSwapApp.ipa on a Mac.
#
#   ./build_ipa.sh
#       Unsigned IPA at build/FaceSwapApp-unsigned.ipa.
#       Install it with AltStore / SideStore / Sideloadly, which sign it
#       with your Apple ID (free account = 7-day signing).
#
#   TEAM_ID=ABCDE12345 ./build_ipa.sh
#       Signed IPA at build/ipa/FaceSwapApp.ipa, signed by your Xcode /
#       Apple Developer team. Find your Team ID in Xcode > Settings >
#       Accounts, or at developer.apple.com/account.
#
# First run also converts the CoreML models (needs Python 3.11; ~10 min).
# Later runs reuse FaceSwapApp/Models/*.mlmodelc.
set -euo pipefail
cd "$(dirname "$0")"

if [[ "$(uname)" != "Darwin" ]]; then
  echo "error: building an .ipa requires macOS with Xcode." >&2
  echo "On Linux/Windows, use the GitHub Actions workflow in" >&2
  echo ".github/workflows/build-ipa.yml instead (it builds on a Mac runner)." >&2
  exit 1
fi
command -v xcodebuild >/dev/null || { echo "error: Xcode not found. Install it from the App Store." >&2; exit 1; }
if ! command -v xcodegen >/dev/null; then
  echo "Installing XcodeGen…"
  brew install xcodegen
fi

# 1. Models (one-time)
if [[ ! -d FaceSwapApp/Models/SCRFD.mlmodelc \
   || ! -d FaceSwapApp/Models/ArcFace.mlmodelc \
   || ! -d FaceSwapApp/Models/inswapper_128.mlmodelc ]]; then
  echo "Converting CoreML models (one-time)…"
  python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install -r Tools/requirements.txt
  python Tools/convert_models.py
  deactivate
fi

# 2. Generate the Xcode project
xcodegen generate

# 3. Archive + package
rm -rf build/FaceSwapApp.xcarchive
if [[ -n "${TEAM_ID:-}" ]]; then
  echo "Building signed IPA for team $TEAM_ID…"
  sed -i '' "s/YOUR_TEAM_ID/$TEAM_ID/g" project.yml ExportOptions.plist
  xcodegen generate
  xcodebuild -project FaceSwapApp.xcodeproj -scheme FaceSwapApp \
    -destination 'generic/platform=iOS' \
    -configuration Release \
    -archivePath build/FaceSwapApp.xcarchive archive
  xcodebuild -exportArchive -archivePath build/FaceSwapApp.xcarchive \
    -exportPath build/ipa -exportOptionsPlist ExportOptions.plist
  echo "Done: build/ipa/FaceSwapApp.ipa"
else
  echo "Building unsigned IPA (sign it with AltStore/SideStore/Sideloadly)…"
  xcodebuild -project FaceSwapApp.xcodeproj -scheme FaceSwapApp \
    -destination 'generic/platform=iOS' \
    -configuration Release \
    -archivePath build/FaceSwapApp.xcarchive archive \
    CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO DEVELOPMENT_TEAM=""
  APP_PATH="build/FaceSwapApp.xcarchive/Products/Applications/FaceSwapApp.app"
  [[ -d "$APP_PATH" ]] || { echo "error: archived app not found at $APP_PATH" >&2; exit 1; }
  rm -rf build/Payload build/FaceSwapApp-unsigned.ipa
  mkdir -p build/Payload
  cp -R "$APP_PATH" build/Payload/
  (cd build && zip -qry FaceSwapApp-unsigned.ipa Payload)
  echo "Done: build/FaceSwapApp-unsigned.ipa"
  echo "Install it with AltStore, SideStore, or Sideloadly — they sign it with your Apple ID."
fi
