# Paper experiments by workload

Use this guide to choose the application and measurement, then [DRIVERS.md](DRIVERS.md) for launch prerequisites. Sites and job IDs below refer to recorded runs; [runs.csv](runs.csv) maps each job to its configuration, evidence class and source. Figures 1–2 and Tables I–III describe the design, not measured jobs.

**Native** means the model or framework executed the operation. **Isolated** means the driver measured the communication outside the application. An isolated control can use a **stock AIComm registry** operation or a **study extension**. Neither is a whole-model CLI run. The separate [post-paper stock CLI controls](#stock-cli-controls-no-model) use generated data.

## Llama training: gradient buckets and parameter shards

The full-model DDP runs use [Meta Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) in BF16. The smaller, randomly initialized Llama configurations below test communication mechanisms, not training of that checkpoint. [PyTorch’s DDP/FSDP2 guide](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) explains why replicated gradients use SUM while sharded parameters need gathers and scatters.

| Driver family | What was compared | Recorded site/jobs and evidence |
|---|---|---|
| [`ddp`](drivers/03-ddp/) ([Aurora port](drivers/aurora/ports/full/)) | Native backward bucket timing vs isolated blocking SUM (direct/stock registry) and callback/mean extension. | Fig. 3: Tara 12461/12462; Aurora 9228693 (25 MiB), 9228927 (100 MiB). [Native timeline](evidence/cases/dense/native-timeline.csv) |
| [`cap`](drivers/10-ddp/); [`identity`](drivers/13-identity/) | Does the bucket cap shorten the native step or change the optimizer update? `cap` times default PyTorch DDP separately from its instrumented trace; `identity` compares gradient/update hashes, not latency. | Fig. 10/Table IX: Tara 12810/12876, Aurora 9234138/9234164 ([steps](evidence/ddp/steps.csv)). Fig. 13/Table X: Tara 12908, Aurora 9234441 ([pairs](evidence/decision-companions/ddpcheck/pairs.csv)). |
| [`gloo`](drivers/04-host-gloo/); [`mpi`](drivers/04-host-mpi/) | Reduced Llama, two hosts, CPU buffers. Gloo compares direct/stock blocking SUM. The MPI extension uses MPI **for the gradient payload**, not just to launch ranks. | Fig. 4: Gloo on Tara 12465/12466 and Aurora 9228651/9228693; MPI on Aurora 9232671 only. [Host results and timing boundaries](evidence/paper-text/cases/dense/dense.tex) |
| [`reduced-xpu`](drivers/aurora/ports/reduced/); [`ddp-fence`](drivers/aurora/mpi-followup/) | Reduced-model XPU backward and isolated SUM; separate output checks with/without a verification fence. Failed checks are not timing samples. | Aurora only: 9228693 (hardware context); 9228927/9232671/9232727 (correctness). [Per-launch exits](catalog/aurora-sublaunches.csv) |
| [`fsdp`](drivers/08-fsdp/) | One random FP32 Llama layer on two XPUs: native FSDP2 parameter AllGather and gradient ReduceScatter vs flat-tensor, tensor-list and stock registry controls. | Table V: Aurora 9232897 only. [Per-operation results](evidence/cases/fsdp/operation.csv) |
| [`atlas-reduced`](drivers/atlas-reduced/); [`atlas-callback`](drivers/atlas-callback/) | Earlier reduced DDP pilot and retained-layout callback diagnostic, respectively; not fresh full-model results for the figures. | Supporting atlas only: Tara 12447/12448 and 12481/12482, respectively. [Atlas run index](catalog/operation-atlas-runs.csv) |

## Llama inference: tensor-parallel prefill and cached decode

With the [Transformers tensor-parallel plan](https://huggingface.co/docs/transformers/v4.57.3/en/perf_infer_gpu_multi), each Llama layer reduces the attention output and MLP down-projection. Waiting for a SUM result is part of the native operation; timing those intervals is not the same as timing a token.

| Driver family | What was compared | Recorded site/jobs and evidence |
|---|---|---|
| [`tp`](drivers/05-tp/); [`atlas-tp`](drivers/atlas-tp/) | Isolated controls for captured prefill/decode SUMs (stock blocking vs functional wait/copy extension). `atlas-tp` uses retained layouts, not a fresh model forward. | Figs. 5–6: Tara 12453/12454/12726 (Fig. 6: 12453 vs 12726); Aurora [corrected port](drivers/aurora/followup/) 9228927 in Fig. 5 discussion. Atlas only: Tara 12479/12480. [Atlas run index](catalog/operation-atlas-runs.csv) |
| [`live`](drivers/07-live/) | Direct functional SUM/wait vs registry extensions **inside** the same pretrained forward, using real activations. | Fig. 7/Table IV: Tara 12727 only. [Phase summaries](evidence/cases/live/data/phase-summary.csv) |
| [`placement`](drivers/12-placement/); [`token`](drivers/14-token/) | Four ranks on one host vs two per host. `placement` times live SUM-to-wait; `token` also measures the whole cached-token interval. | Fig. 12: Tara 12881 local only; Aurora 9234191 failed audit, deterministic 9234230 passed ([placement results](evidence/paper-text/tp/result.tex)). Figs. 14–15: Aurora 9234401; Tara 12912 partial (no ratio), 12913 complete ([token results](evidence/paper-text/tpcheck/result.tex)). |
| [`frontier-sum`](drivers/11-frontier-sum/) | Model-free native BF16 SUM correctness prerequisite, **not** a Frontier Llama TP measurement. | Sec. VI: Frontier 6200007 only. [Frontier discussion](evidence/paper-text/moe/frontier.tex) |

## Qwen3-MoE: routing tokens to experts

The [Qwen3MoE architecture](https://huggingface.co/docs/transformers/model_doc/qwen3_moe) is configured here with **random weights, two layers and eight experts**. Its native gate chooses two experts per token; a generic Torch adapter exchanges counts, hidden rows, weights and expert IDs, then returns expert outputs. This is neither a pretrained Qwen checkpoint nor a production expert-parallel engine.

- [`routing`](drivers/08-routing/) compares direct replay with a registry extension that preserves each rank’s exact peer splits (Fig. 8/Table VI: Tara 12455/12456; [Aurora port](drivers/aurora/ports/moe/) 9228693). [`guard`](drivers/08-guard/) adds the same validation checks to direct replay in separate jobs (Tara 12463/12464; [Aurora](drivers/aurora/followup/) 9228927). [Captured split matrices](evidence/cases/moekv/moe-splits.csv).
- [`heldout`](drivers/11-routing/) changes the inputs and compares exact vs uniform peer splits at fixed sent volume. Fig. 11: Tara 12877 and Aurora 9234030 ([peer rows](evidence/moe/peers.csv)). The [Frontier driver](drivers/11-frontier/) ran as 6200009 on four distinct MI250X packages; it appears in Sec. VI, **not** Fig. 11 ([Frontier peer rows](evidence/moe/frontier-data/peers.csv)).

## Cache handoff: generic tensors vs a serving connector

- [`kv`](drivers/09-kv/) sends 64 ordered BF16 Llama key/value tensors one way for a 128- or 512-token context. The comparison uses direct send/receive and a one-way registry extension, **not** stock bidirectional sendrecv or NIXL. Fig. 9/Table VII: Tara 12459/12460; [Aurora deterministic case](drivers/aurora/mpi-followup/kv_fix/) 9232671 only for comparable timing. [Transfer positions](evidence/cases/moekv/kv-positions.csv) · [Aurora failures and controls](catalog/aurora-sublaunches.csv).
- [`prepare-nixl.py`](prepare-nixl.py) selects a [job-specific driver](drivers/09-nixl/) for **Tara only**. The [vLLM NIXL connector](https://docs.vllm.ai/en/latest/features/nixl_connector_usage) supplies native selections for Llama and the separate pretrained [Qwen3.5-0.8B hybrid model](https://huggingface.co/Qwen/Qwen3.5-0.8B). Table VIII times isolated prepared READs: direct, guarded direct and registry extension. One host: Llama 12477/12478, Qwen 12501/12502; two hosts: Llama 12509, Qwen 12511 ([READ timings](evidence/cases/moekv/nixl-read-times.csv)). Native snapshots, live handle dispatch, expiry/reuse and project lifecycle/authorization runs are **correctness only**, not READ latency ([ownership evidence](evidence/cases/moekv/nixl-ownership.csv); [sources by job](catalog/nixl-sources.csv)).

## Stock CLI controls (no model)

[FP32 SUM](configs/basic.yaml) and [one exact alltoallv dispatch shape](configs/dispatch.yaml) ran after the paper on Tara 12927, Aurora 9235181 and Frontier 6200119/6200252. The dispatch matrix comes from Frontier 6200009; the tagged payloads come from the benchmark. These runs verify stock CLI correctness, not native routing, gradients, or application latency. [Recorded wheel and result digests](catalog/stock-proof.csv).
