# Aurora paper runs

**Paper workloads:** DDP gradient buckets, Llama tensor parallelism, FSDP2 gathers/scatters, Qwen adapter routing and generic KV handoff (not the Tara NIXL connector). See the [workload references](../../WORKLOADS.md), [driver recipes](../../DRIVERS.md) and [figure-ordered job index](../../runs.csv) (filter `site` to `Aurora`). To inspect one application recipe without launching it, run `bash ../../application-runs.sh fsdp Aurora` from this folder.

**Stock controls:** [aurora.pbs](aurora.pbs) runs [AllReduce SUM](../../configs/basic.yaml) and [one exact dispatch shape](../../configs/dispatch.yaml), not the model workloads above. Reference stock job: `9235181`.

From this folder, with the [shared environment and output](../../README.md#prepare-and-launch) configured:

```bash
qsub -A "$PROJECT" -v AICOMM_ENV,AICOMM_OUTPUT aurora.pbs
```
