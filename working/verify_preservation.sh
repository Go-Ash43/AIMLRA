#!/usr/bin/env bash
# Historical label accepted for compatibility; verifies this portable package, not the old installation.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/env.sh"
cd "$W/working"
"$PY" verify_bundle.py
