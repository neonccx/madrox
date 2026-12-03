#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
prefix="${MADROX_CONDA_PREFIX:-$root/.conda-env}"
conda_bin="${CONDA_EXE:-}"

if [[ ! -x "$prefix/bin/python" ]]; then
    if [[ ! -x "$conda_bin" ]]; then
        conda_bin="$(command -v conda || true)"
    fi
    if [[ ! -x "$conda_bin" ]]; then
        for path in "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda" \
                    "$HOME/anaconda3/bin/conda" /opt/anaconda3/bin/conda /opt/miniforge3/bin/conda; do
            if [[ -x "$path" ]]; then conda_bin="$path"; break; fi
        done
    fi
    if [[ ! -x "$conda_bin" ]]; then
        printf '%s\n' 'Madrox requires Conda on first launch. Install Conda, then launch again.' >&2
        exit 1
    fi
    "$conda_bin" create --yes --prefix "$prefix" python=3.12 pip
fi

python="$prefix/bin/python"
# Install the packages if this checkout has not already been linked to the environment.
if ! "$python" - "$root" 2>/dev/null <<'PY'
from pathlib import Path
import sys
import qmagent
import qcal_control

root = Path(sys.argv[1])
assert Path(qmagent.__file__).resolve().is_relative_to(root / "qcal-agent")
assert Path(qcal_control.__file__).resolve().is_relative_to(root / "qcal-control")
PY
then
    "$python" -m pip install -e "$root/qcal-agent[terminal]" -e "$root/qcal-control"
fi

case "${1:-}" in
    --setup-only) exit 0 ;;
    --cli)
        shift
        exec "$python" -m qmagent shell --lab-root "$root" "$@"
        ;;
    configure)
        exec "$python" -m qmagent "$@"
        ;;
    *)
        exec "$python" -m qmagent.studio_server --root "$root" --simulate --open-browser "$@"
        ;;
esac
