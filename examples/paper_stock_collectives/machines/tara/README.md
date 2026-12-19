# Tara — CUDA / NCCL

**Paper workloads:** DDP gradient buckets, Llama tensor-parallel inference, Qwen adapter routing, generic KV handoff and the vLLM/NIXL connector studies. See the [workload references](../../WORKLOADS.md), [driver recipes](../../DRIVERS.md) and [figure-ordered job index](../../runs.csv) (filter `site` to `Tara`). To inspect one application recipe without launching it, run `bash ../../application-runs.sh routing Tara` from this folder.

**Stock controls:** [tara.pbs](tara.pbs) runs [AllReduce SUM](../../configs/basic.yaml) and [one exact dispatch shape](../../configs/dispatch.yaml), not the model workloads above. Reference stock job: `12927`.

From this folder, with the [shared environment and output](../../README.md#prepare-and-launch) configured:

```bash
qsub -A "$PROJECT" -v AICOMM_ENV,AICOMM_OUTPUT tara.pbs
```
