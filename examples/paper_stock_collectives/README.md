# Paper experiments: native references, registry extensions and stock controls

| Choose a machine | Scheduler and communication backend |
|---|---|
| [Tara](machines/tara/) | PBS · NVIDIA CUDA / NCCL |
| [Aurora](machines/aurora/) | PBS · Intel XPU / XCCL |
| [Frontier](machines/frontier/) | Slurm · AMD ROCm / RCCL |

For a model or communication pattern, start with the [workload references](WORKLOADS.md). The machine folders hold submission scripts; `configs/`, `drivers/` and `evidence/` are shared so that cross-machine comparisons refer to the same inputs.

**Start with [runs.csv](runs.csv)** for the ordered figure/table → operation → site/job → driver map. Its 83 rows span 72 distinct scheduler IDs, including failed prerequisites, earlier supporting experiments and post-paper controls; a row is not an independent timing sample. Figures 1–2 and Tables I–III describe design/capability rather than an allocation. For commands, required inputs and limits by family see [DRIVERS.md](DRIVERS.md).

**Source edition:** *From Gradient Buckets to Cache Transfers: Characterizing AI Application Communication with AIComm*, December 19 review package `20261219T002537Z-72d46b`. The reviewed `manuscript.pdf` and `aicomm-decision-source.zip` are identified by full SHA-256 in [bundles.csv](catalog/bundles.csv). The [manuscript text](evidence/paper-text/manuscript.tex) and all 17 included TeX fragments are supplied verbatim, including [the capability appendix](evidence/paper-text/features/features.tex), [call map](evidence/paper-text/features/call-map.tex), and typeset table bodies; this is a reading copy, not a complete LaTeX build tree. This is the Frontier-inclusive decision/confirmation edition, not the earlier operation-first manuscript. The earlier [`../13_for_paper/`](../13_for_paper/) directory is a scaling/algorithm YAML suite (sections A–F), **not** the application experiment suite here. The current paper's capability appendix inventories 19 of its config files / 210 ordered task entries at revision `59b1650efafd81183d22aae207206b51e37e5a74`; these are configuration definitions, not 210 native application measurements.

Ancillary indexes live in [`catalog/`](catalog/). In those indexes, `path` (in `sources.csv`), `local_copy`, and nonempty `local_exact_copy` are relative to this example directory, **not** to `catalog/`. In `runs.csv`, `driver_under_drivers` is relative to `drivers/`. A bare ancillary CSV name in the `evidence` column of `runs.csv` refers to the matching index in `catalog/`. Archive members, execution members and other historical source labels retain their original names. From this directory, `sha256sum -c catalog/inventory.sha256` checks the primary run map and all ancillary indexes.

| Offline index | What it contains |
|---|---|
| [paper-tables.csv](catalog/paper-tables.csv) | Every CSV member of the reviewed paper source: 47, including feature appendix, rank, descriptor, routing and aligned-sample tables. `local_copy` is always present. Large tables use gzip; row counts, original byte lengths and **uncompressed** SHA-256 are recorded. |
| [companion-tables.csv](catalog/companion-tables.csv) | 47 additional placement, TP and DDP confirmation tables, including attempts, rank mappings, per-position pairs, token timing and numerical gates, matched to their original decision/follow-up bundles. |
| [operation-atlas-runs.csv](catalog/operation-atlas-runs.csv) | 358 distinct campaign/job/repeat/config/phase/clock/path strata covering 22,276 operation-position contrasts. Source-rank labels refer to the historical companion, not local paths. |
| [aurora-sublaunches.csv](catalog/aurora-sublaunches.csv), [nixl-sources.csv](catalog/nixl-sources.csv) | Per-arm recorded exits; job-specific native source identities. No failed timing row is replaced by a surrogate. |
| [sources.csv](catalog/sources.csv), [stock-proof.csv](catalog/stock-proof.csv) | File-to-source and original/portable hashes; separate post-paper wheel and result digests for two verified CLI controls per job. |

```bash
python3 verify.py                                    # no network, scheduler, PyTorch or model needed
python3 verify.py --paper-zip /path/to/aicomm-decision-source.zip  # optional byte-for-byte coverage check
python3 verify.py --table evidence/cases/moekv/moe-splits.csv > /tmp/splits.csv
bash application-runs.sh heldout Frontier             # print only
```

To generate **ordered stock shape controls** (not the paper's extension timings), use `python3 routing-config.py heldout Frontier 6200009 0 exact > route.yaml`. Other accepted combinations are selected by recorded site, job, repeat and `exact`/`uniform`; `primary` supports exact only. Ten tasks follow the measured order count/dispatch/weight/ID/combine twice, with recorded dtypes, row widths and split matrices. Launch inside a suitable allocation from the config directory: `mpiexec -n 4 aicomm_benchmark --config-path="$PWD" --config-name=route` (use the site's rank mapping). The synthetic tagged tensors do not preserve native values or overlap. For a CPU-only functional smoke use `ccl_backend=gloo device_type=cpu memory_source=host` overrides; this does not reproduce accelerator timing.

## Two independently measured stock controls

These are two independent, single-node `aicomm_benchmark` invocations. They need a wheel with stock `collective.payload.peer_splits` support, not a custom collective, paper driver, model or checkpoint.

| Config | What is run on ranks 0–3 |
|---|---|
| `configs/basic.yaml` | AllReduce SUM of 16,384 FP32 elements per rank (64 KiB each). This is a basic correctness control, not a traced gradient bucket. |
| `configs/dispatch.yaml` | One isolated alltoallv shape from the Frontier Qwen MoE adapter. `peer_splits[src][dst]` counts **rows**, each of 128 FP32 elements. No `count` or `buffer_size`. |

**Source:** Frontier job `6200009`, process repeat `p0`, `raw/6200009/p0/rank{0,1,2,3}.json`, `exact_descriptors[1]` (`all_to_all_single`). The matrix rows in the YAML are the four recorded `send` vectors; each column is the corresponding rank's `recv` vector. Each rank sends 128 rows, and receives 69, 139, 123 or 181 respectively. Total directed logical payload including self-sends is 262,144 bytes, not link traffic. The stock correctness check uses benchmark-generated data, not native activations. This does not replay routing/count exchange, combine, dependencies, native timing, or the full model. Keeping the matrix fixed on other machines is a placement/backend control, not a new native trace.

## Prepare and launch

Stage the full paper example on a filesystem visible to the compute node. The commands below start in `examples/paper_stock_collectives/`; each machine guide also shows how to submit directly from its machine folder. Set `AICOMM_ENV` to the absolute path of a Python environment containing the installed wheel, Hydra, PyTorch for that accelerator, and `mpi4py` linked against the launcher’s site MPI. Do not use a checkout on `PYTHONPATH` or a generic CPU PyTorch/MPI wheel. For example, in an already provisioned site environment install the feature wheel with `"$AICOMM_ENV/bin/python" -m pip install --no-index --no-deps /path/to/feature-wheel.whl` (substitute the actual file). Choose your own eligible account and writable **shared** output path outside the checkout. Example submission commands, not test results:

```bash
export AICOMM_ENV=/absolute/path/to/site-env
export AICOMM_OUTPUT=/absolute/shared/path/to/stock-controls
# Set PROJECT to your site's allocation. Run only the line for that machine:
qsub -A "$PROJECT" -v AICOMM_ENV,AICOMM_OUTPUT machines/tara/tara.pbs
qsub -A "$PROJECT" -v AICOMM_ENV,AICOMM_OUTPUT machines/aurora/aurora.pbs
sbatch -A "$PROJECT" --export=ALL machines/frontier/frontier.sbatch
```

| Site | Environment and placement used by the template |
|---|---|
| Tara | PBS `workq`, Cray MPICH/PALS `mpiexec`, NVIDIA CUDA 13 + PyTorch/NCCL. Four ranks on one node. |
| Aurora | PBS `debug`, `frameworks/2026.1.0`, PALS `mpiexec`. Uses PyTorch's `xccl` backend and `ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE`; four rank-visible XPU device indices, not four ranks per tile. |
| Frontier | Slurm `batch`, ROCm 7.1.1, site Cray MPICH-compatible mpi4py, `srun`. Requests eight GPU resources on one exclusive node, launches four ranks with `--gpu-bind=none` so AIComm can select indices 0–3. PyTorch's backend name is `nccl` on ROCm (RCCL); do not substitute `rccl` as a c10d backend. |

**Aurora prerequisite:** the installed feature wheel must also admit `xccl` for exact alltoallv. A validator limited to CPU/Gloo and GPU/NCCL will reject dispatch even if the SUM control passes. Do not relabel a CPU run as XPU or bypass validation.

Module versions and launcher flags follow prior site job scripts; check availability, queue policy and the wheel environment at your site. The ranks must see at least four distinct appropriate device indices, not each see only its own accelerator as device zero. Do not change rank count without changing the routing matrix. There is no CPU fallback in these jobs.

Each invocation saves its config, `terminal.log`, and stock `results.json` under `$AICOMM_OUTPUT/<scheduler-job-id>/{basic,dispatch}/`. On Aurora the effective backend is overridden to `xccl` at launch. Each config requests one warmup and three iterations with verification on. The launcher stops on a nonzero exit or if `check-result.py` cannot confirm one measurement with four ranks, 12 successful rank-iteration checks and no skips; for dispatch it also checks the full matrix, dtype, row width, group order, receive totals and logical bytes. Keep failed logs; the launcher refuses to overwrite a previous job directory. These templates are not hardware results or performance comparisons.
