#!/bin/bash
# Builds the command-line program: cli/target/release/bonsai.
#
#   cli/build.sh             build it
#   cli/build.sh --install   ...and put a link to it in ~/.local/bin, so `bonsai` runs it from anywhere
#   cli/build.sh --check     ...and run its checks: the unit tests, then the program at a terminal nobody
#                            sees, with stand-ins for the model and the box (cli/check.py)
#   cli/build.sh --check-box ...and run it with the real box and hostile code (cli/check_box.py; needs Docker)
#
# Needs Rust (https://rustup.rs). The one crate it uses besides the standard library is libc.
# The build takes a few seconds and is kept to two cores, so it does not heat a machine that is
# busy with a model.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CARGO="$(command -v cargo || true)"
[ -n "$CARGO" ] || CARGO="$HOME/.cargo/bin/cargo"
if [ ! -x "$CARGO" ]; then
  echo "cargo was not found. Install Rust first: https://rustup.rs" >&2
  exit 1
fi
export PATH="$(dirname "$CARGO"):$PATH"
cd "$HERE"
nice -n 10 "$CARGO" build --release -j 2
echo "built: $HERE/target/release/bonsai"
for arg in "$@"; do
  case "$arg" in
    --check)
      nice -n 10 "$CARGO" test --release -j 2 2>&1 | grep -E "^test result|FAILED|panicked" || true
      python3 "$HERE/check.py"
      ;;
    --check-box)
      python3 "$HERE/check_box.py"
      ;;
    --install)
      mkdir -p "$HOME/.local/bin"
      ln -sf "$HERE/target/release/bonsai" "$HOME/.local/bin/bonsai"
      echo "linked: ~/.local/bin/bonsai"
      case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) echo "~/.local/bin is not on your PATH yet; add it, or call the program by its path." ;; esac
      ;;
    *) echo "build.sh takes --install, --check and --check-box" >&2; exit 2 ;;
  esac
done
