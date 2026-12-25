#!/usr/bin/env bash
# Run from any directory. Never read an answer from the terminal.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -u tools/overnight.py "$@" </dev/null
