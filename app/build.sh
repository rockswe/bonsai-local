#!/bin/bash
# Builds bonsai.app: a window of its own for the page that bin/bonsai serves (see app/bonsai.swift).
#
#   app/build.sh            # builds app/build/bonsai.app
#   open app/build/bonsai.app
#
# Needs the Swift compiler of Apple's command line tools (xcode-select --install) and Python 3.11 or
# newer. Nothing is downloaded. The app is made of one program, its icon (drawn from gui/icon.svg) and
# a list that says where bonsai's folder and the Python to run it with are: this folder, and the
# python3 that is first on PATH now (or the one named in BONSAI_PYTHON).
#
# So the app runs bonsai from this folder, and it is for this Mac: move the folder and it has to be
# built again. It is signed for this Mac only ("ad hoc"). An app to hand to other people would carry
# Python, the model server and bonsai inside itself and be signed by Apple's rules.

set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
OUT="$HERE/build"
APP="$OUT/bonsai.app"
PYTHON="${BONSAI_PYTHON:-$(command -v python3 || true)}"

if [ -z "$PYTHON" ] || ! "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
  echo "bonsai needs Python 3.11 or newer, and ${PYTHON:-no python3} is not one. Name another with BONSAI_PYTHON=/path/to/python3" >&2
  exit 1
fi
PYTHON="$("$PYTHON" -c 'import sys; print(sys.executable)')"
# the folder's name with its capitals as the disk has them, whatever way the shell came here
ROOT="$("$PYTHON" -c 'import fcntl, os, sys; fd = os.open(sys.argv[1], os.O_RDONLY); print(fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).rstrip(b"\0").decode())' "$ROOT")"
HERE="$ROOT/app"
OUT="$HERE/build"
APP="$OUT/bonsai.app"
if ! command -v swiftc >/dev/null; then
  echo "The Swift compiler is missing. Install Apple's command line tools: xcode-select --install" >&2
  exit 1
fi

mkdir -p "$OUT"
rm -rf "$APP" "$OUT/bonsai.iconset"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$OUT/bonsai.iconset"

echo "compiling app/bonsai.swift"
swiftc -O -parse-as-library -framework Cocoa -framework WebKit -o "$APP/Contents/MacOS/bonsai" "$HERE/bonsai.swift"

echo "drawing the icon from gui/icon.svg"
sips -s format png "$ROOT/gui/icon.svg" --out "$OUT/icon-1024.png" >/dev/null
for size in 16 32 128 256 512; do
  sips -z "$size" "$size" "$OUT/icon-1024.png" --out "$OUT/bonsai.iconset/icon_${size}x${size}.png" >/dev/null
  sips -z "$((size * 2))" "$((size * 2))" "$OUT/icon-1024.png" --out "$OUT/bonsai.iconset/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$OUT/bonsai.iconset" -o "$APP/Contents/Resources/bonsai.icns"

# What the system reads about the app, and what the app reads about where bonsai is.
BONSAI_ROOT="$ROOT" BONSAI_PYTHON_USED="$PYTHON" "$PYTHON" - "$APP/Contents/Info.plist" <<'PLIST'
import os, plistlib, sys
root = os.environ["BONSAI_ROOT"]
sys.path.insert(0, root)
import bonsai
with open(sys.argv[1], "wb") as f:
    plistlib.dump({
        "CFBundleName": "bonsai", "CFBundleDisplayName": "bonsai", "CFBundleExecutable": "bonsai",
        "CFBundleIdentifier": "com.github.rockswe.bonsai", "CFBundlePackageType": "APPL", "CFBundleIconFile": "bonsai",
        "CFBundleShortVersionString": bonsai.__version__, "CFBundleVersion": bonsai.__version__,
        "CFBundleInfoDictionaryVersion": "6.0", "LSMinimumSystemVersion": "13.0", "NSHighResolutionCapable": True,
        "LSApplicationCategoryType": "public.app-category.productivity",
        # the page is served by bonsai on this machine, over plain http to 127.0.0.1 and to nothing else
        "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
        "NSHumanReadableCopyright": "bonsai is open source: github.com/rockswe/bonsai-local",
        "BonsaiRoot": root, "BonsaiPython": os.environ["BONSAI_PYTHON_USED"],
    }, f)
PLIST

# Signed for this Mac only: enough for it to run here, and not what another Mac would accept.
codesign --force --sign - "$APP" 2>/dev/null
echo "built $APP"
echo "  it runs bonsai from $ROOT"
echo "  with $PYTHON"
