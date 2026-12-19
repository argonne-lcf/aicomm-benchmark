#!/bin/bash -x
#PBS -A datascience_collab
#PBS -k doe
#PBS -l select=2:ncpus=208
#PBS -q debug
#PBS -l walltime=00:05:00
#PBS -l filesystems=flare
#PBS -j oe
#PBS -o /dev/null

# ============================================================================
# ENVIRONMENT SETUP
# ============================================================================
module load frameworks

# ============================================================================
# DIRECTORY SETUP
# ============================================================================
if [[ ${PBS_ENVIRONMENT:-} == PBS_BATCH && -n ${PBS_O_WORKDIR:-} ]]; then
    SCRIPT_DIR=$PBS_O_WORKDIR
else
    SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
fi
WORKDIR="$(cd "$SCRIPT_DIR/../.." && pwd)" || exit 2
cd "$WORKDIR" || exit 2

# ============================================================================
# ENVIRONMENT VARIABLES
# ============================================================================
unset PYTHONPATH
export PYTHONPATH="$WORKDIR"
export CPU_BINDING="list:4:9:14:19"
export CCL_ATL_TRANSPORT=mpi
export CCL_ATL_SHM=0
export CCL_PROCESS_LAUNCHER=pmix
export TORCH_CPP_LOG_LEVEL=error
export FI_MR_CACHE_MONITOR=userfaultfd
export CCL_KVS_MODE=mpi
export CCL_KVS_CONNECTION_TIMEOUT=600 
export PALS_PMI=pmix
export CCL_OP_SYNC=1
export CCL_ENABLE_AUTO_CACHE=0
export FI_CXI_DEFAULT_CQ_SIZE=1048576
export FI_CXI_RX_MATCH_MODE=hybrid
export FI_CXI_OFLOW_BUF_SIZE=8388608
export FI_CXI_CQ_FILL_PERCENT=30

# ============================================================================
# LOG DIRECTORY SETUP
# ============================================================================
RUN_TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
RUN_LOG_DIR="$SCRIPT_DIR/logs/run_${RUN_TIMESTAMP}"
export RUN_LOG_DIR
export TERMINAL_LOG_FILE="$RUN_LOG_DIR/terminal_output.log"
export AICOMM_LOG_DIR="$RUN_LOG_DIR"
mkdir -p "$RUN_LOG_DIR"

# ============================================================================
# JOB EXECUTION
# ============================================================================
NNODES=$(grep -c '[^[:space:]]' < "$PBS_NODEFILE") || { printf 'Invalid or empty PBS nodefile: %s\n' "$PBS_NODEFILE" >&2; exit 1; }
RANKS_PER_NODE=4
NRANKS=$(( NNODES * RANKS_PER_NODE ))

mpiexec --np ${NRANKS} \
        -ppn ${RANKS_PER_NODE} \
        --cpu-bind ${CPU_BINDING} \
        python3 -m aicomm_benchmark --config-path="$SCRIPT_DIR" --config-name=config 2>&1 | tee "$TERMINAL_LOG_FILE"

EXIT_STATUS=${PIPESTATUS[0]}
exit $EXIT_STATUS