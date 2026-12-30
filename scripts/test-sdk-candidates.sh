#!/usr/bin/env bash
set -euo pipefail

root=$PWD
work=$(mktemp -d "${RUNNER_TEMP:?}/sdk-contracts.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
phase() {
  if [[ -n ${SDK_PHASE_LOG:-} ]]; then echo "$1" >> "$SDK_PHASE_LOG"; fi
}
case "$1" in
  python)
    python -m pip install "$2" "$3[inference,mask,qualification,dev]"
    phase dependencies
    python -m pip check
    phase startup
    cd "$work"
    yoao-plugin --help
    python -I - <<'PY'
import numpy as np
from yoao_plugin_sdk.inference import Detection, create_detection_app
from yoao_plugin_sdk.inference.runtime import versions_payload
from yoao_plugin_sdk.inference.runtime.plugin_service import install_plugin_boundary
from yoao_plugin_sdk.inference.mask_utils import mask_to_polygon

assert versions_payload('m', 'b') == {'versions': ['m'], 'backend_version': 'b'}
assert mask_to_polygon(np.zeros((8, 8), dtype=np.uint8)) == []
PY
    phase contract
    python -I -c 'from yoao.contracts.inference.plugin import parse_inference_manifest'
    python -I -m pytest --import-mode=importlib "$root/packages/python/tests" -q
    ;;
  javascript)
    npm install --ignore-scripts --no-audit --no-fund --offline --prefix "$work" "$2"
    cp packages/js/test/sdk.test.mjs "$work/"
    cd "$work"
    node --test sdk.test.mjs
    ;;
  *) echo 'Expected python or javascript' >&2; exit 2 ;;
esac
