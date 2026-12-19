#!/usr/bin/env bash
# Launch one family inside a provisioned allocation. Default is print-only.
set -euo pipefail
D=$(cd "$(dirname "$0")/drivers" && pwd -P)
family=${1:?family name (see DRIVERS.md)}; SITE=${2:?Tara, Aurora or Frontier}; export SITE
case $SITE in Tara) KIND=cuda;; Aurora) KIND=xpu;; Frontier) KIND=cuda;; *) exit 2;; esac
export KIND TP_DEVICE=$KIND HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[[ $SITE != Aurora ]] || export ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE
V=${PYTHON_BIN:-python3}; ROOT=${OUTPUT:-/path/to/new/run}; go=${3:---print}
[[ $go == --print || $go == --run ]] || exit 2
[[ $ROOT = /* && -z ${PYTHONOPTIMIZE:-} ]] || exit 2
if [[ $go == --run ]]; then
  : "${OUTPUT:?set a fresh shared output path}"; [[ -n ${PBS_JOBID:-${SLURM_JOB_ID:-}} ]] || { printf 'An existing site allocation is required.\n' >&2; exit 2; }
  mkdir "$ROOT"  # never overwrite a result
fi
run() { printf '%q ' "$@"; printf '\n'; if [[ $go == --run ]]; then "$@"; fi; }
need() { [[ $SITE == "$1" ]] || { printf '%s requires %s\n' "$family" "$1" >&2; exit 2; }; }
site_pbs() { [[ $SITE != Frontier ]] || exit 2; }
checkpoint() {
  if [[ $go == --run ]]; then
    : "${CHECKPOINT:?path to authorized local model}"; (cd "$CHECKPOINT"; sha256sum --strict -c "$D/$1")
  fi
}
mpi() { local n=$1 ppn=$2; shift 2; run timeout -k 15s "${TIMEOUT_SECONDS:-1000}s" mpiexec -n "$n" --ppn "$ppn" --cpu-bind none "${opts[@]}" "$V" -u "$@"; }
opts=()
case $family in
 ddp)
  checkpoint checkpoint.sha256; site_pbs
  if [[ $SITE == Tara ]]; then
    [[ $go != --run || "$CHECKPOINT" -ef "$HOME/models/Meta-Llama-3.1-8B-Instruct" ]] || exit 2
    for cap in 25 100; do for r in 0 1; do mpi 4 4 "$D/03-ddp/communication_runner.py" --output-dir "$ROOT/c$cap-p$r" --bucket-cap-mb "$cap" --process-repeat "$r"; done; done
  else cap=${CAP:?25 or 100 (separate historical allocations)}; [[ $cap == 25 || $cap == 100 ]]; mpi 4 4 "$D/aurora/ports/full/communication_runner.py" --output-dir "$ROOT/c$cap" --bucket-cap-mb "$cap" --process-repeat 0; fi;;
 atlas-reduced|atlas-tp|atlas-callback) need Tara; for r in 0 1 2; do
  if [[ $family == atlas-reduced ]]; then for cap in 1 0.25; do mpi 4 4 "$D/$family/communication_runner.py" --output-dir "$ROOT/c$cap-p$r" --bucket-cap-mb "$cap" --process-repeat "$r"; done
  else mpi 4 4 "$D/$family/runner.py" --output-dir "$ROOT/p$r" --process-repeat "$r"; fi; done;;
 reduced-xpu) need Aurora; for p in 1 4; do n=4; [[ $p != 1 ]] || n=2; mpi "$n" "$p" "$D/aurora/ports/reduced/communication_runner.py" --output-dir "$ROOT/ppn$p" --bucket-cap-mb 1 --process-repeat 0; done;;
 ddp-fence) need Aurora; for r in 0 1 2 3; do for mode in failonly fence; do mpi 4 4 "$D/aurora/mpi-followup/ddp_$mode/communication_runner.py" --output-dir "$ROOT/$mode-$r" --bucket-cap-mb 0.25 --process-repeat "$r"; done; done;;
 gloo) site_pbs; for cap in 1 0.25; do for r in 0 1; do mpi 2 1 "$D/04-host-gloo/runner.py" --output-dir "$ROOT/c$cap-p$r" --cap "$cap" --repeat "$r"; done; done;;
 mpi) need Aurora; cd "$D/04-host-mpi"; for r in 0 1; do for cap in 0.25 1; do mpi 2 1 "$D/04-host-mpi/bench.py" "$cap" "$r" "$ROOT/c$cap-p$r"; done; done;;
 tp|kv|routing|guard)
  site_pbs; n=4; reps=(0 1 2); export PYTHONPATH="$D/aurora/src${PYTHONPATH:+:$PYTHONPATH}"
  case $family in
    tp) checkpoint tp-checkpoint.sha256; script=05-tp/tp_runner.py; aurora=aurora/followup/tp_runner.py;;
    kv) checkpoint checkpoint.sha256; n=2; script=09-kv/kv_runner.py; aurora=aurora/mpi-followup/kv_fix/kv_runner.py;;
    routing) script=08-routing/communication_launch.py; aurora=aurora/ports/moe/communication_launch.py;;
    guard) script=08-guard/diagnostic_launch.py; aurora=aurora/followup/diagnostic_launch.py; export PYTHONPATH="$D/aurora/ports/moe:$PYTHONPATH";;
  esac
  if [[ $SITE == Aurora ]]; then script=$aurora; reps=(0); fi
  for r in "${reps[@]}"; do if [[ $family == tp || $family == kv ]]; then mpi "$n" "$n" "$D/$script" --output-dir "$ROOT/p$r" --process-repeat "$r"; else mpi 4 4 "$D/$script" --output "$ROOT/p$r"; fi; done;;
 live) need Tara; checkpoint tp-checkpoint.sha256; [[ $go != --run || "$CHECKPOINT" -ef "$HOME/models/Meta-Llama-3.1-8B-Instruct" ]] || exit 2
  for r in 0 1; do run mkdir "$ROOT/p$r"; mpi 4 4 "$D/07-live/live.py" "$ROOT/p$r" "$r"; done;;
 fsdp) need Aurora; export OUT=$ROOT; mpi 2 2 "$D/08-fsdp/runner.py";;
 cap|identity) site_pbs; checkpoint checkpoint.sha256; [[ $SITE != Aurora ]] || opts=(env LD_PRELOAD=/usr/lib64/libcrypto.so.3)
  if [[ $family == cap ]]; then export ORDER=${ORDER:-A}; case $ORDER in A) caps=(25 100);; B) caps=(100 25);; *) exit 2;; esac
   for mode in stock trace; do for c in "${caps[@]}"; do mpi 4 4 "$D/10-ddp/runner.py" "$c" "$mode" "$ROOT/$mode-$c"; done; done
  else for trial in 25a 100a 100b 25b; do mpi 4 4 "$D/13-identity/runner.py" "${trial%?}" "$trial" "$ROOT/$trial"; done; fi;;
 heldout)
  if [[ $SITE == Frontier ]]; then
   if [[ $go == --run ]]; then scontrol show hostnames "${SLURM_JOB_NODELIST:?}" > "$ROOT/hosts.txt"; fi
   run "$V" -B "$D/11-frontier/preflight.py"
   for r in 0 1 2; do run mkdir "$ROOT/p$r"; run timeout -k 15 650 srun --exact --kill-on-bad-exit=1 --distribution=block:block -N1 -n4 --ntasks-per-node=4 --gpus-per-node=8 --gpu-bind=none "$V" -u "$D/11-frontier/src/binding.py" "$ROOT/p$r" "$r"; done
  else for r in 0 1 2; do run mkdir "$ROOT/p$r"; mpi 4 4 "$D/11-routing/study.py" "$ROOT/p$r" "$SITE" "$r"; done; fi;;
 frontier-sum) need Frontier
  if [[ $go == --run ]]; then scontrol show hostnames "${SLURM_JOB_NODELIST:?}" > "$ROOT/hosts.txt"; mapfile -t hosts < "$ROOT/hosts.txt"; [[ ${#hosts[@]} == 2 ]]; else hosts=(HOST0 HOST1); fi
  for p in 2 4; do n=2; h=${hosts[0]},${hosts[1]}; if [[ $p == 4 ]]; then n=1; h=${hosts[0]}; fi
   run mkdir "$ROOT/ppn$p"; run timeout -k 10 215 srun --exact --kill-on-bad-exit=1 --distribution=block:block -N "$n" -w "$h" -n4 --ntasks-per-node="$p" --gpus-per-node=8 --gpu-bind=none "$V" -u "$D/11-frontier-sum/torch-prereq.py" "$ROOT/ppn$p" "$p"; done;;
 placement|token) site_pbs; checkpoint tp-checkpoint.sha256
  if [[ $go == --run ]]; then mpiexec -n 2 --ppn 1 --cpu-bind none hostname > "$ROOT/hosts.txt"; mapfile -t hosts < "$ROOT/hosts.txt"; [[ ${#hosts[@]} == 2 && ${hosts[0]} != "${hosts[1]}" ]]; else hosts=(HOST0 HOST1); fi
  script=12-placement/live.py; [[ $SITE != Aurora ]] || script=12-placement/deterministic.py
  if [[ $family == token ]]; then script=14-token/live.py; if [[ $SITE == Tara ]]; then run mkdir "$ROOT/probe"; opts=(--hosts "${hosts[0]},${hosts[1]}"); mpi 4 2 "$D/14-token/probe.py" "$ROOT/probe" 29915; fi; fi
  for cell in 4.0 2.0 2.1 4.1; do p=${cell%.*}; r=${cell#*.}; h=${hosts[0]}; [[ $p != 2 ]] || h=$h,${hosts[1]}; opts=(--hosts "$h"); [[ $family != token || $p != 4 || $SITE != Tara ]] || opts+=(--single-node-vni); [[ $SITE != Aurora ]] || opts+=(env LD_PRELOAD=/usr/lib64/libcrypto.so.3); run mkdir "$ROOT/$cell"; mpi 4 "$p" "$D/$script" "$ROOT/$cell" "$r" "$p"; done;;
 *) printf 'Unknown family: %s\n' "$family" >&2; exit 2;;
esac
