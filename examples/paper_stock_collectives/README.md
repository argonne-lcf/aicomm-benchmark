# Four-rank stock AIComm controls for the paper

These are two independent, single-node `aicomm` invocations. They need a wheel with stock `collective.payload.peer_splits` support, not a custom collective, paper driver, model or checkpoint.

| Config | What is run on ranks 0–3 |
|---|---|
| `configs/basic.yaml` | AllReduce SUM of 16,384 FP32 elements per rank (64 KiB each). This is a basic correctness control, not a traced gradient bucket. |
| `configs/dispatch.yaml` | One isolated alltoallv shape from the Frontier Qwen MoE adapter. `peer_splits[src][dst]` counts **rows**, each of 128 FP32 elements. No `count` or `buffer_size`. |

**Source:** Frontier job `6200009`, process repeat `p0`, `raw/6200009/p0/rank{0,1,2,3}.json`, `exact_descriptors[1]` (`all_to_all_single`). The matrix rows in the YAML are the four recorded `send` vectors; each column is the corresponding rank's `recv` vector. Each rank sends 128 rows, and receives 69, 139, 123 or 181 respectively. Total directed logical payload including self-sends is 262,144 bytes, not link traffic. The stock correctness check uses benchmark-generated data, not native activations. This does not replay routing/count exchange, combine, dependencies, native timing, or the full model. Keeping the matrix fixed on other machines is a placement/backend control, not a new native trace.

## Prepare and launch

Stage this directory, including `configs/`, on a filesystem visible to the compute node. Submit **from this directory**, not the repository root. Set `AICOMM_ENV` to the absolute path of a Python environment containing the installed wheel, Hydra, PyTorch for that accelerator, and `mpi4py` linked against the launcher’s site MPI. Do not use a checkout on `PYTHONPATH` or a generic CPU PyTorch/MPI wheel. For example, in an already provisioned site environment install the feature wheel with `"$AICOMM_ENV/bin/python" -m pip install --no-index --no-deps /path/to/feature-wheel.whl` (substitute the actual file). Choose your own eligible account and writable **shared** output path outside the checkout. Example submission commands, not test results:

```bash
export AICOMM_ENV=/absolute/path/to/site-env
export AICOMM_OUTPUT=/absolute/shared/path/to/stock-controls
# Set PROJECT to your site's allocation. Run only the line for that machine:
qsub -A "$PROJECT" -v AICOMM_ENV,AICOMM_OUTPUT tara.pbs
qsub -A "$PROJECT" -v AICOMM_ENV,AICOMM_OUTPUT aurora.pbs
sbatch -A "$PROJECT" --export=ALL frontier.sbatch
```

| Site | Environment and placement used by the template |
|---|---|
| Tara | PBS `workq`, Cray MPICH/PALS `mpiexec`, NVIDIA CUDA 13 + PyTorch/NCCL. Four ranks on one node. |
| Aurora | PBS `debug`, `frameworks/2026.1.0`, PALS `mpiexec`. Uses PyTorch's `xccl` backend and `ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE`; four rank-visible XPU device indices, not four ranks per tile. |
| Frontier | Slurm `batch`, ROCm 7.1.1, site Cray MPICH-compatible mpi4py, `srun`. Requests eight GPU resources on one exclusive node, launches four ranks with `--gpu-bind=none` so AIComm can select indices 0–3. PyTorch's backend name is `nccl` on ROCm (RCCL); do not substitute `rccl` as a c10d backend. |

**Aurora prerequisite:** the installed feature wheel must also admit `xccl` for exact alltoallv. A validator limited to CPU/Gloo and GPU/NCCL will reject dispatch even if the SUM control passes. Do not relabel a CPU run as XPU or bypass validation.

Module versions and launcher flags follow prior site job scripts; check availability, queue policy and the wheel environment at your site. The ranks must see at least four distinct appropriate device indices, not each see only its own accelerator as device zero. Do not change rank count without changing the routing matrix. There is no CPU fallback in these jobs.

Each invocation saves its config, `terminal.log`, and stock `results.json` under `$AICOMM_OUTPUT/<scheduler-job-id>/{basic,dispatch}/`. On Aurora the effective backend is overridden to `xccl` at launch. Each config requests one warmup and three iterations with verification on. The launcher stops on a nonzero exit or if `check-result.py` cannot confirm one measurement with four ranks, 12 successful rank-iteration checks and no skips; for dispatch it also checks the full matrix, dtype, row width, group order, receive totals and logical bytes. Keep failed logs; the launcher refuses to overwrite a previous job directory. These templates are not hardware results or performance comparisons.
