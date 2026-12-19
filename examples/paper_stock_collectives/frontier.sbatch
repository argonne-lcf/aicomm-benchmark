#!/bin/bash -l
#SBATCH -J stock-controls
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 00:15:00
set -eo pipefail
module load rocm/7.1.1 miniforge3/23.11.0-0
set -u
cd "${SLURM_SUBMIT_DIR:?submit from the example directory}"
exec bash run-controls.sh nccl "${SLURM_JOB_ID}" srun --exact --kill-on-bad-exit=1 --distribution=block:block --gpu-bind=none --gpus-per-node=8 -N1 -n4 --ntasks-per-node=4
