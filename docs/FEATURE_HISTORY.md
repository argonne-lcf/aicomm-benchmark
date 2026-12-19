# AIComm release notes and feature history

## Unreleased — after v0.5.2

- **Stock PyTorch `alltoallv` can replay a directed matrix of row counts.** Specify `peer_splits[src][dst]` and `row_width` instead of a buffer size. The runner verifies received elements against their expected source, destination and position. Its logical byte count includes self-sends and is not a measure of wire traffic. The [paper controls](../examples/paper_stock_collectives/) pair an isolated dispatch shape with an AllReduce SUM control, not a full-model replay. This feature landed in [PR #13](https://github.com/argonne-lcf/aicomm-benchmark/pull/13), **after** the tag; installing v0.5.2 will not enable it.
- **PBS and scaling launchers:** [PR #14](https://github.com/argonne-lcf/aicomm-benchmark/pull/14) corrected PBS nodefile entry counting and made scaling scripts use the selected Python interpreter.
- **Breaking change in 0.6.0.dev0:** install this development checkout to use `aicomm_benchmark` for both the Python import and console command. Update job scripts rather than relying on compatibility aliases. Legacy `DLCOMM_*` and `DL_COMM_*` environment settings are no longer translated. Set the matching `AICOMM_*` variable explicitly in your job script. The [repository](https://github.com/argonne-lcf/aicomm-benchmark) and distribution names remain `aicomm-benchmark`. The [published 0.5.1 release](https://pypi.org/project/aicomm-benchmark/0.5.1/) supports `python -m aicomm_benchmark`, but not the underscore console command or exact peer splits.

## Tagged history

Dates below are the dates of the tagged commits. These are Git milestones, not claims about PyPI upload dates.

| Tagged commit | What changed |
|---|---|
| [v0.5.2](https://github.com/argonne-lcf/aicomm-benchmark/tree/v0.5.2) · 2026-12-18 | Pre-PR #13 baseline. Since v0.4.2 the project had adopted the AIComm name, `aicomm-benchmark` distribution and `aicomm_benchmark` import, with compatibility aliases still present ([#9](https://github.com/argonne-lcf/aicomm-benchmark/pull/9), [#11](https://github.com/argonne-lcf/aicomm-benchmark/pull/11)). [Example 16](../examples/16_all_layers_comparison/) became a standalone Tara cross-layer runner with validation records ([#12](https://github.com/argonne-lcf/aicomm-benchmark/pull/12)). |
| [v0.4.2](https://github.com/argonne-lcf/aicomm-benchmark/tree/v0.4.2) · 2026-11-23 | Added native and example sources to the source distribution, completed the native CUDA gather path, strengthened full-output C++ verification and exposed manual NIXL progress. |
| [v0.4.1](https://github.com/argonne-lcf/aicomm-benchmark/tree/v0.4.1) · 2026-11-21 | Corrected multi-node CUDA transfer timing: take the maximum rank-local elapsed time rather than subtracting timestamps from different nodes. Added a bounded teardown barrier to keep the TCPStore host alive while peers finish. |
| [v0.4.0](https://github.com/argonne-lcf/aicomm-benchmark/tree/v0.4.0) · 2026-11-20 | Added a Polaris installer, declared the PyYAML dependency and restricted supported Python versions to 3.9–3.13. |
| [v1.0.0](https://github.com/argonne-lcf/aicomm-benchmark/tree/v1.0.0) · 2025-08-21 | Historical tag on the commit adding the original [paper scaling examples](../examples/13_for_paper/). Its [package metadata](https://github.com/argonne-lcf/aicomm-benchmark/blob/v1.0.0/pyproject.toml) says `0.3.4`. Despite its name, this tag predates the 0.4 and 0.5 series. |

## Before v0.4.0

- **June–August 2025:** YAML-driven [collective selection](https://github.com/argonne-lcf/aicomm-benchmark/commit/7c99017) and [within-node, across-node and combined groups](https://github.com/argonne-lcf/aicomm-benchmark/commit/d9c8e59) preceded the [RCCL/PyTorch and experimental JAX examples](https://github.com/argonne-lcf/aicomm-benchmark/commit/8dff82f).
- **September 2026:** [Rank-dependent verification and timing fixes](https://github.com/argonne-lcf/aicomm-benchmark/commit/2092497) made completion and correctness explicit. The runner gained [point-to-point and generated-split `alltoallv`](https://github.com/argonne-lcf/aicomm-benchmark/commit/256bd37), a [torchcomms backend](https://github.com/argonne-lcf/aicomm-benchmark/commit/2776e1d), and [cross-layer comparison](https://github.com/argonne-lcf/aicomm-benchmark/commit/6b34ee1) across framework, MPI/OSU, native collective and transfer measurements.
- **September–November 2026:** [Fabric-layer parsers](https://github.com/argonne-lcf/aicomm-benchmark/commit/1495de8), [cross-node NIXL transfers](https://github.com/argonne-lcf/aicomm-benchmark/commit/b813308) and [correctness gates for reported measurements](https://github.com/argonne-lcf/aicomm-benchmark/commit/59028cb) extended the comparison beyond framework collectives. See the [fixes and findings index](INDEX.md) for measurement caveats and job records.
