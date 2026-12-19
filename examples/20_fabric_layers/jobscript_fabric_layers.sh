#!/bin/bash
#PBS -N fabric_layers
#PBS -A tara_deployment
#PBS -q workq
#PBS -l select=2:ngpus=4
#PBS -l walltime=00:40:00
#PBS -j oe

# ============================================================================
# Fabric layers: libfabric (FI) and NIXL, on 2 nodes.
#
#   FI    fi_info provider/domain inventory, then fi_pingpong between 2 nodes
#   NIXL  RDMA READ of a registered buffer, host DRAM and device VRAM
#
# Both are point-to-point. Output lands in one directory per run and is read
# by:  python -m aicomm_benchmark.analysis.compare_layers <dir> --ranks 2
#
# Platform notes (Tara North, and why these are not optional):
#   * PBS does not provision a Slingshot VNI the way SLURM's plugin does, so
#     every rank runs under mpiexec (PALS), which supplies one. Without it
#     fi_domain fails with "Function not implemented".
#   * FI_CXI_DISABLE_HMEM_DEV_REGISTER=1 is required for GPU memory
#     registration; without it cxil_map fails on the VRAM path.
#   * CXI supports RDMA READ but not WRITE here (fi_writedata returns -260,
#     "Flags not supported"), so the transfer direction is READ.
# ============================================================================

set -u

RESULTS="${RESULTS:-$PBS_O_WORKDIR/results_$PBS_JOBID}"
mkdir -p "$RESULTS"

# Order-preserving unique, NOT `sort -u`.
#
# PALS assigns ranks in the nodefile's natural order, so rank 0 lands on the
# FIRST LINE of $PBS_NODEFILE. `sort -u` reorders that list alphabetically,
# and PBS does not write the file sorted -- job 6935 was allocated
# [s6b1n0, s0b0n0], where sorted[0] and natural[0] are different hosts.
#
# Deriving a server address from a sorted list while launching without a
# matching --hostfile makes the client dial a node where nothing is
# listening. That produced "Connection refused" in jobs 6931/6932 and looked
# exactly like a fabric failure. Proven in job 6935: predicting sorted[0]
# refused the connection, predicting natural[0] ran at 18.8 GB/s on the same
# allocation, in the same job.
NODES=$(awk '!seen[$0]++' "$PBS_NODEFILE")
NNODES=$(echo "$NODES" | wc -l)
echo "nodes ($NNODES):"; echo "$NODES"

if [[ "$NNODES" -lt 2 ]]; then
    echo "need 2 nodes for a cross-node fabric test; got $NNODES" >&2
    exit 1
fi

# --- FI layer: inventory ----------------------------------------------------
# fi_info is not a measurement, it answers "is the CXI provider present and
# how many domains does it expose". An empty result here explains a later
# failure that would otherwise look like a performance problem.
echo "[1/3] fi_info"
fi_info -p cxi > "$RESULTS/fi_info_cxi.txt" 2>&1
FI_RC=$?
echo "  fi_info -p cxi rc=$FI_RC ($(grep -c '^provider:' "$RESULTS/fi_info_cxi.txt" 2>/dev/null) provider blocks)"

# --- FI layer: fi_pingpong --------------------------------------------------
# fi_pingpong is a 2-process server/client test, not an MPI program: the
# server is started on the first node and the client dials it by address.
echo "[2/3] fi_pingpong"
SRV=$(echo "$NODES" | head -1)
FAILED=0
if (( FI_RC != 0 )) || ! grep -q '^provider:' "$RESULTS/fi_info_cxi.txt"; then FAILED=1; fi

if command -v fi_pingpong >/dev/null 2>&1; then
    # Both peers need the same PALS step/VNI. Compute-node SSH is neither
    # required nor sufficient. Keep client and server output distinct.
    timeout -k 10 180 mpiexec -n 2 -ppn 1 --cpu-bind none bash -c '
        case ${PALS_RANKID:?missing PALS rank} in
          0) exec fi_pingpong -e rdm -p cxi -S 1048576 -I 20 -c > "$2/fi_pingpong_server.txt" ;;
          1) sleep 2; exec fi_pingpong -e rdm -p cxi -S 1048576 -I 20 -c "$1" > "$2/fi_pingpong.txt" ;;
          *) exit 2 ;;
        esac' bash "$SRV" "$RESULTS" > "$RESULTS/fi_pingpong_launch.txt" 2>&1
    RC=$?; echo "  fi_pingpong rc=$RC"
    (( RC == 0 )) || FAILED=1
else
    echo "  fi_pingpong not installed; FI layer will report as not measured"
    echo "fi_pingpong not available on this system" \
        > "$RESULTS/fi_pingpong_absent.txt"
fi

# --- NIXL layer -------------------------------------------------------------
# The repro script takes --dram/--vram and writes the bandwidth lines, the
# CXI octet deltas, and the byte-exact verdict that compare_layers reads.
echo "[3/3] NIXL"
: "${NIXL_REPRO:?set NIXL_REPRO to repro_nixl_2rank_transfer.py}"

export FI_CXI_DISABLE_HMEM_DEV_REGISTER=1

for MEM in dram cuda; do
    TAG="$MEM"; [ "$MEM" = "cuda" ] && TAG="vram"
    SYNC=$(mktemp -d "$RESULTS/sync-${TAG}.XXXXXX") || exit 1
    timeout -k 10 "${NIXL_STEP_TIMEOUT:-600}" mpiexec -n 2 -ppn 1 --cpu-bind none \
        python3 "$NIXL_REPRO" --backend LIBFABRIC --mem "$MEM" --op READ \
        --gib 0.25 --iters 5 --sync-dir "$SYNC" \
        > "$RESULTS/nixl_$TAG.txt" 2>&1
    RC=$?; LOG="$RESULTS/nixl_$TAG.txt"
    if (( RC != 0 )) || ! grep -aFq 'PASS: destination buffer is byte-exact.' "$LOG" ||
       grep -aEiq 'FAIL:|MISMATCH' "$LOG"; then
        FAILED=1; echo "  nixl $TAG failed/unverified (rc=$RC)"
    else
        echo "  nixl $TAG byte-exact PASS (rc=0)"
    fi
done

echo
echo "results: $RESULTS"
echo "compare: python -m aicomm_benchmark.analysis.compare_layers $RESULTS --ranks 2"
exit "$FAILED"
