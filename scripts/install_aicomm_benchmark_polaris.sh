#!/bin/bash
# Install aicomm_benchmark on Polaris without the three problems that plain
# `pip install aicomm-benchmark` hits:
#   1. PyPI torch is a CUDA 13 build; the working Polaris env uses cu128.
#      -> install torch from the PyTorch cu128 index first.
#   2. PyPI mpi4py ships a manylinux wheel with its own bundled MPICH, not
#      Cray MPICH, so it cannot talk to the PALS launcher / Slingshot.
#      -> build mpi4py from source against Cray MPICH (PrgEnv-gnu, cc).
#   3. Install onto loaded Lustre is extremely slow (byte-compiling torch).
#      -> --no-compile; use a single pip transaction per step.
# Usage: install_aicomm_benchmark_polaris.sh <venv_dir> [checkout|pypi|git]
set -euo pipefail
VENV=$(realpath -m -- "${1:?venv dir}")
# Default to this checkout so an unreleased CLI is not taken from PyPI.
SRC=${2:-checkout}
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export https_proxy=http://proxy.alcf.anl.gov:3128 http_proxy=http://proxy.alcf.anl.gov:3128
export OMP_NUM_THREADS=1 PIP_DISABLE_PIP_VERSION_CHECK=1
#   4. `conda create` on /grand hung >4 min on overloaded polaris-login-02;
#      `python -m venv` from miniforge takes ~49 s on login-01.
#      -> plain venv, no conda solve. System /usr/bin/python3.11 is NOT usable:
#      it has no Python.h, so mpi4py cannot be built against it.
#   6. miniforge base python is 3.14; hydra-core 1.3.x crashes on 3.14
#      argparse ("ValueError: badly formed help string" on every aicomm_benchmark run).
#      -> use the Sept-2026 env's Python 3.12 (has headers) as the venv base.
# Load the site Python first, or set PYBASE explicitly.
PYBASE=${PYBASE:-$(command -v python3.12 || true)}
[ -x "$PYBASE" ] || { echo "FATAL: PYBASE=$PYBASE not found; set PYBASE to a Python 3.9-3.13 with headers"; exit 2; }
t0=$(date +%s); step(){ echo "[$(( $(date +%s)-t0 ))s] $*"; }
INC=$("$PYBASE" -c 'import sysconfig;print(sysconfig.get_paths()["include"])')
[ -f "$INC/Python.h" ] || { echo "FATAL: $PYBASE has no Python.h ($INC); mpi4py cannot build"; exit 2; }

step "create venv ($PYBASE)"
[ -x "$VENV/bin/python" ] || "$PYBASE" -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
PIP="$VENV/bin/pip"

step "torch (cu128)"
"$PIP" install -q --no-compile --index-url https://download.pytorch.org/whl/cu128 torch numpy

step "mpi4py from source against Cray MPICH"
module swap PrgEnv-nvidia PrgEnv-gnu >/dev/null 2>&1 || true
#   5. The default darshan module injects libdarshan into the cc link line,
#      and libdarshan NEEDs libmpi_gnu_123.so.12, which the upgraded Cray PE
#      no longer ships -> `ImportError: libmpi_gnu_123.so.12` at import time.
module unload darshan >/dev/null 2>&1 || true
MPICC=cc "$PIP" install -q --no-compile --no-binary=mpi4py --no-cache-dir --force-reinstall --no-deps mpi4py
SO=$(ls "$VENV"/lib/python3*/site-packages/mpi4py/MPI*.so)
if ldd "$SO" | grep -q "not found"; then ldd "$SO" | grep "not found"; echo "FATAL: mpi4py has unresolved libs"; exit 3; fi

step "aicomm_benchmark ($SRC)"
case "$SRC" in
  checkout) "$PIP" install -q --no-compile "$REPO_ROOT" ;;
  git) "$PIP" install -q --no-compile "git+https://github.com/argonne-lcf/aicomm-benchmark.git" ;;
  pypi) "$PIP" install -q --no-compile aicomm-benchmark ;;
  *) echo "Expected checkout, pypi, or git" >&2; exit 2 ;;
esac
step "verify"
"$VENV/bin/python" -I - <<'EOF'
import torch, mpi4py, aicomm_benchmark
from mpi4py import MPI
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("mpi4py", mpi4py.__version__, "|", MPI.Get_library_version().splitlines()[0][:70])
print("aicomm_benchmark", aicomm_benchmark.__file__)
EOF
# Check a supplied example config when requested. Needs a git clone for
# the example YAMLs: set AICOMM_EXAMPLE_YAML to one of them.
if [ -n "${AICOMM_EXAMPLE_YAML:-}" ]; then
  CONFIG_DIR=$(cd "$(dirname "$AICOMM_EXAMPLE_YAML")" && pwd)
  (cd /tmp && "$VENV/bin/python" -I -m aicomm_benchmark --config-path="$CONFIG_DIR" \
     --config-name="$(basename "$AICOMM_EXAMPLE_YAML" .yaml)" --cfg job) \
     || { echo "FATAL: aicomm_benchmark could not load $AICOMM_EXAMPLE_YAML"; exit 4; }
fi
step "done"
