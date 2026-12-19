# Frontier paper runs

**Paper workloads:** Held-out Qwen adapter routing and a model-free SUM placement prerequisite. Neither is a Llama tensor-parallel run. See the [workload references](../../WORKLOADS.md), [driver recipes](../../DRIVERS.md) and [figure-ordered job index](../../runs.csv) (filter `site` to `Frontier`). To inspect one application recipe without launching it, run `bash ../../application-runs.sh heldout Frontier` from this folder.

**Stock controls:** [frontier.sbatch](frontier.sbatch) runs [AllReduce SUM](../../configs/basic.yaml) and [one exact dispatch shape](../../configs/dispatch.yaml), not the model workloads above. Reference stock job: `6200252`.

From this folder, with the [shared environment and output](../../README.md#prepare-and-launch) configured:

```bash
sbatch -A "$PROJECT" --export=ALL frontier.sbatch
```
