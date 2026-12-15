#!/usr/bin/env bash
set -euo pipefail

app_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tool_dir="${PEAKSIG_TOOL_DIR:-${app_dir}/../peaksig_tool}"
db_dir="${PEAKSIG_DB_DIR:-${app_dir}/example_runtime/databases}"
cache_root="${TMPDIR:-/tmp}/peaksig-website-cache"

export PEAKSIG_TOOL_DIR="${tool_dir}"
export PEAKSIG_BINARY="${PEAKSIG_BINARY:-${tool_dir}/target/release/peaksig}"
export PEAKSIG_MATRIX_BINARY="${PEAKSIG_MATRIX_BINARY:-${tool_dir}/target/release/peaksig_matrix}"
export PEAKSIG_DB_DIR="${db_dir}"
export PEAKSIG_DB_REGISTRY="${PEAKSIG_DB_REGISTRY:-${db_dir}/database_registry.json}"
export PEAKSIG_MAX_THREADS="${PEAKSIG_MAX_THREADS:-8}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${cache_root}/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${cache_root}/xdg}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${cache_root}/numba}"
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}" "${NUMBA_CACHE_DIR}"

if [[ ! -x "${app_dir}/.venv/bin/python" ]]; then
  echo "Website environment is missing. Run ./setup_example_site.sh first." >&2
  exit 1
fi

"${app_dir}/.venv/bin/python" "${app_dir}/scripts/check_example_installation.py"
cd "${app_dir}"
exec "${app_dir}/.venv/bin/python" -m streamlit run "${app_dir}/app_v1.py" "$@"
