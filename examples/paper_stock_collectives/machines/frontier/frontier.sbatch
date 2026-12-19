#!/bin/bash -l
#SBATCH -J stock-controls
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 00:15:00
# PyTorch calls the ROCm backend nccl; each rank selects its own device.
set -eo pipefail
module load rocm/7.1.1 miniforge3/23.11.0-0
set -u
# The scheduler may spool this script elsewhere. Resolve shared inputs from the submission directory.
cd "${SLURM_SUBMIT_DIR:?submit from the machine folder or paper example root}"
if [[ ! -f run-controls.sh && -f ../../run-controls.sh ]]; then cd ../..; fi
[[ -f run-controls.sh && -f configs/dispatch.yaml ]] || { printf 'Paper example root not found.\n' >&2; exit 2; }
exec bash run-controls.sh nccl "${SLURM_JOB_ID}" srun --exact --kill-on-bad-exit=1 --distribution=block:block --gpu-bind=none --gpus-per-node=8 -N1 -n4 --ntasks-per-node=4
