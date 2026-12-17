#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-runtime}"
CASCADE_HOME="${CASCADE_HOME:-/opt/cascade}"
CASCADE_VENV="${CASCADE_VENV:-/opt/cascade/venv}"

PYTHONPYCACHEPREFIX=/tmp/cascade-compile-validation "${CASCADE_VENV}/bin/python" -m compileall -q \
  "${CASCADE_HOME}/layer_streaming"
"${CASCADE_VENV}/bin/cascade" --version
"${CASCADE_VENV}/bin/cascade" doctor --mode quick

if [[ "${MODE}" == "build" ]]; then
  "${CASCADE_VENV}/bin/python" -I -c 'import layer_streaming,sys; from pathlib import Path; p=Path(layer_streaming.__file__).resolve(); assert p.is_relative_to(Path(sys.prefix).resolve() / "lib"), p'
  "${CASCADE_VENV}/bin/python" -I -m pip check
  "${CASCADE_VENV}/bin/python" -m unittest tests.test_docker_contracts -v
fi
