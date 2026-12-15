#!/usr/bin/env bash
set -euo pipefail

app_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tool_dir="${PEAKSIG_TOOL_DIR:-${app_dir}/../peaksig_tool}"
python_cmd="${PEAKSIG_PYTHON:-python3.12}"

if ! command -v "${python_cmd}" >/dev/null 2>&1 || ! "${python_cmd}" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
  echo "Python 3.12 was not found. Set PEAKSIG_PYTHON or install Python 3.12." >&2
  exit 1
fi
if [[ ! -f "${tool_dir}/Cargo.toml" ]]; then
  echo "PeakSig tool repository not found at ${tool_dir}" >&2
  exit 1
fi
for option in "$@"; do
  case "${option}" in
    --output|--output=*|--registry-only|--tool-root|--tool-root=*)
      echo "Setup builds and checks the full runtime. Set PEAKSIG_DB_DIR or PEAKSIG_TOOL_DIR to move it." >&2
      exit 1
      ;;
  esac
done

tool_dir="$(cd "${tool_dir}" && pwd)"
cd "${app_dir}"
[[ -d .venv ]] || "${python_cmd}" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-app.txt
.venv/bin/python -m pip check

(cd "${tool_dir}" && cargo build --release --locked)
.venv/bin/python scripts/prepare_example_databases.py \
  --tool-root "${tool_dir}" \
  --threads "${PEAKSIG_BUILD_THREADS:-8}" "$@"
PEAKSIG_TOOL_DIR="${tool_dir}" .venv/bin/python scripts/check_example_installation.py

echo
echo "Setup complete. Start the demo with: ./run_example_site.sh"
