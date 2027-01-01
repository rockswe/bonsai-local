#!/bin/bash
# Tries bonsai.app without showing it. The app is started with --check: it draws its window where
# nobody sees it, opens the page, asks the page what it shows there, measures where the window's
# three lights end, takes a picture of the page, says what it found, and ends.
#
#   app/check.sh [folder for the picture]
#
# bonsai itself is the stand-in of measure/standin.py here, so no model is loaded and nothing of your
# data is touched. What this checks is the window: that the page opens in it as the app and not as
# the prototype, that the page and the window can talk, and that the page leaves the window's lights
# their room. What only a hand can try is not checked: moving the window by its bar, the sheet for
# choosing a file, dropping a file on it, and quitting.

set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
APP="$HERE/build/bonsai.app"
[ -x "$APP/Contents/MacOS/bonsai" ] || "$HERE/build.sh"
PYTHON="$(/usr/libexec/PlistBuddy -c 'Print :BonsaiPython' "$APP/Contents/Info.plist")"
OUT="${1:-${TMPDIR:-/tmp}/bonsai-app-check}"
mkdir -p "$OUT"

REPORT="$("$APP/Contents/MacOS/bonsai" --check "$OUT/window.png" --serve "'$PYTHON' measure/standin.py" | tail -1)"
"$PYTHON" - "$REPORT" "$("$PYTHON" -c "import sys; sys.path.insert(0, '$ROOT'); import bonsai; print(bonsai.__version__)")" <<'CHECK'
import json, sys
found, version = json.loads(sys.argv[1] or "{}"), sys.argv[2]
failed = []
def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        failed.append(name)
check("the app ran to the end of its check", "error" not in found and bool(found), found.get("error", ""))
check("the page is bonsai's, as the app and not as the prototype", found.get("title") == "bonsai" and found.get("live") is True)
check("the page knows it is in the app's own window", found.get("own") is True and found.get("ownMark") == "true"
      and f"bonsai-window/{version}" in str(found.get("agent")), str(found.get("agent"))[-40:])
check("the page and the window can talk", (found.get("ping") or {}).get("window") == version, json.dumps(found.get("ping")))
check("what the window does not know it refuses", found.get("unknownRequest") == "refused")
check("the title bar is as tall as the bar the page draws", 50 <= found.get("barHeight", 0) <= 54, f"{found.get('barHeight')} points")
check("the page keeps the room of the window's three lights free", found.get("lightsKeepRoom") == "flex hidden"
      and (found.get("nameBegins") or 0) >= found.get("lightsEnd", 1e9) + 8,
      f"the lights end at {found.get('lightsEnd')}, the name begins at {found.get('nameBegins')}")
check("the keys a browser keeps for itself are offered here", found.get("newKey") == "⌘N")
reaches = found.get("pressReaches") or {}
check("a press on the page's bar reaches the page, so its buttons there work, and one on a light reaches the light",
      reaches.get("in the bar at 300") == reaches.get("in the bar at 1200") == "the page" and "Widget" in str(reaches.get("on a light")),
      json.dumps(reaches))
check("the page is laid out at the window's size and drawn", found.get("width", 0) > 600 and found.get("pictureColours", 0) >= 4,
      f"{found.get('width')} by {found.get('height')}, {found.get('pictureColours')} colours in the picture")
check("a picture of it was taken", str(found.get("picture", "")).endswith(".png"), str(found.get("picture")))
print("\n" + ("FAILED: " + "; ".join(failed) if failed else "ALL CHECKS PASSED"))
sys.exit(1 if failed else 0)
CHECK
