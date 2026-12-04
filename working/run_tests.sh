#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/env.sh"
cd "$W/working"
"$PY" -m pytest -p no:cacheprovider --rootdir="$W/extensions" -c "$W/extensions/pytest.ini" \
  --basetemp="$W/cache/pytest/extension" -q "$W/extensions/tests"
"$PY" -m pytest -c "$W/working/pytest_original.ini" --rootdir="$W/working" \
  --basetemp="$W/cache/pytest/original" -q \
  "$EDGE_SLIDE_V1/tests/test_friction_estimator.py" "$EDGE_SLIDE_V1/tests/test_mppi.py" \
  "$EDGE_SLIDE_V1/tests/test_eval_harness.py" "$EDGE_SLIDE_V1/tests/test_run_contracts.py" \
  "$EDGE_SLIDE_V1/tests/test_trained_ppo_evaluation.py"
