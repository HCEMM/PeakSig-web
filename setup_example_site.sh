#!/usr/bin/env bash
set -euo pipefail

app_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tool_dir="${PEAKSIG_TOOL_DIR:-${app_dir}/../peaksig_tool}"
env_dir="${app_dir}/.venv"
env_python="${env_dir}/bin/python"

is_python312() {
  command -v "$1" >/dev/null 2>&1 &&
    "$1" -I -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' >/dev/null 2>&1
}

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

if [[ ! -e "${env_dir}" && ! -L "${env_dir}" ]]; then
  python_cmd="${PEAKSIG_PYTHON:-}"
  if [[ -n "${python_cmd}" ]]; then
    if ! is_python312 "${python_cmd}"; then
      echo "PEAKSIG_PYTHON must point to a Python 3.12 executable: ${python_cmd}" >&2
      exit 1
    fi
  else
    for candidate in python3.12 python3 python; do
      if is_python312 "${candidate}"; then
        python_cmd="${candidate}"
        break
      fi
    done
  fi

  if [[ -n "${python_cmd}" ]]; then
    echo "Creating a local Python 3.12 virtual environment at ${env_dir}."
    "${python_cmd}" -m venv "${env_dir}"
  else
    conda_cmd="${CONDA_EXE:-conda}"
    if ! command -v "${conda_cmd}" >/dev/null 2>&1; then
      conda_cmd=conda
    fi
    if ! command -v "${conda_cmd}" >/dev/null 2>&1; then
      echo "Python 3.12 and Conda were not found. Install one of them, or set PEAKSIG_PYTHON to a Python 3.12 executable." >&2
      exit 1
    fi
    echo "Creating a local Python 3.12 environment with Conda at ${env_dir}."
    "${conda_cmd}" create --yes --prefix "${env_dir}" --override-channels \
      --channel conda-forge --no-default-packages 'python=3.12' pip
  fi
fi

if ! is_python312 "${env_python}"; then
  echo "The existing environment at ${env_dir} does not have a working Python 3.12. Move it aside and rerun setup." >&2
  exit 1
fi

cd "${app_dir}"
"${env_python}" -m pip install --upgrade pip
"${env_python}" -m pip install -r requirements-app.txt
"${env_python}" -m pip check

(cd "${tool_dir}" && cargo build --release --locked)
"${env_python}" scripts/prepare_example_databases.py \
  --tool-root "${tool_dir}" \
  --threads "${PEAKSIG_BUILD_THREADS:-8}" "$@"
PEAKSIG_TOOL_DIR="${tool_dir}" "${env_python}" scripts/check_example_installation.py

echo
echo "Setup complete. Start the demo with: ./run_example_site.sh"
