#!/usr/bin/env bash
set -euo pipefail

app_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tool_dir="${PEAKSIG_TOOL_DIR:-${app_dir}/../peaksig_tool}"
python_cmd="${PEAKSIG_PYTHON:-python3.12}"

if ! command -v "${python_cmd}" >/dev/null 2>&1; then
  echo "Python 3.12 was not found. Set PEAKSIG_PYTHON or install Python 3.12." >&2
  exit 1
fi
if [[ ! -f "${tool_dir}/Cargo.toml" ]]; then
  echo "PeakSig tool repository not found at ${tool_dir}" >&2
  exit 1
fi

cd "${app_dir}"
[[ -d .venv ]] || "${python_cmd}" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-app.txt

(cd "${tool_dir}" && cargo build --release --locked)
.venv/bin/python scripts/prepare_example_databases.py \
  --tool-root "${tool_dir}" \
  --threads "${PEAKSIG_BUILD_THREADS:-8}"
.venv/bin/python scripts/check_example_installation.py

echo
echo "Setup complete. Start the demo with: ./run_example_site.sh"
