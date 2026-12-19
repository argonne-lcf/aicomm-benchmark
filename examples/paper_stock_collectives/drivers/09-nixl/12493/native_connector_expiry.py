"""Authentic two-engine vLLM NixlPullConnector capture; not fidelity validation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def producer_snapshot(worker, blocks):
    import sitecustomize
    from snapshot_helpers import snapshot_blocks
    return snapshot_blocks(sitecustomize.native_caches, blocks, sitecustomize.root, 'producer')


def endpoint(role, output):
    import faulthandler
    faulthandler.enable()
    faulthandler.dump_traceback_later(240, repeat=True)
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    import torch
    path = str(Path.home() / 'models/Meta-Llama-3.1-8B-Instruct')
    llm = LLM(model=path, tokenizer=path, skip_tokenizer_init=True,
              dtype='bfloat16', tensor_parallel_size=1, enforce_eager=True,
              max_model_len=256, max_num_seqs=1, max_num_batched_tokens=256,
              gpu_memory_utilization=0.45, attention_config={'backend':'TRITON_ATTN'},
              enable_prefix_caching=False, disable_log_stats=True,
              kv_transfer_config=KVTransferConfig(kv_connector='NixlPullConnector',
                  kv_role='kv_both', engine_id='afc-'+role,
                  kv_connector_extra_config={'kv_lease_duration':2}))
    print('ENGINE_READY', role, flush=True)
    prompt=[128000]+[100+(i%50) for i in range(127)]
    metadata_path=output/'producer-metadata.json'
    if role=='producer':
        params=SamplingParams(temperature=0, max_tokens=1, ignore_eos=True,
                             extra_args={'kv_transfer_params':{'do_remote_decode':True, 'do_remote_prefill':False}})
        results=llm.generate([{'prompt_token_ids':prompt}],params,use_tqdm=False)
        assert len(results)==1
        result=results[0]
        metadata=result.kv_transfer_params
        assert metadata and metadata.get('remote_block_ids') and metadata.get('do_remote_prefill'), metadata
        snapshot = llm.collective_rpc('afc_snapshot_blocks', args=(metadata['remote_block_ids'][0],), timeout=60)
        (output/'producer-snapshot-rpc.json').write_text(json.dumps(snapshot,indent=2))
        payload={'metadata':metadata,'token_ids':list(result.outputs[0].token_ids), 'prompt':prompt}
        temp=metadata_path.with_suffix('.tmp')
        temp.write_text(json.dumps(payload,indent=2))
        temp.rename(metadata_path)
        print('PRODUCER_METADATA',json.dumps(payload),flush=True)
        deadline=time.monotonic()+480
        while not (output/'consumer-result.json').exists():
            assert time.monotonic()<deadline, 'consumer did not finish'
            time.sleep(0.2)
        # Authentic local work prompts the native engine to poll notifications; no manual cleanup.
        followup = llm.generate([{'prompt_token_ids':prompt}], SamplingParams(temperature=0, max_tokens=1, ignore_eos=True), use_tqdm=False)
        (output/'producer-followup.json').write_text(json.dumps({'token_ids': list(followup[0].outputs[0].token_ids), 'scope':'native local request prompts engine housekeeping, not timing'}, indent=2))
    else:
        deadline=time.monotonic()+480
        while not metadata_path.exists():
            assert time.monotonic()<deadline, 'producer metadata absent'
            time.sleep(0.2)
        payload=json.loads(metadata_path.read_text())
        metadata=payload['metadata']
        started=time.monotonic()
        time.sleep(6)
        (output/'expiry-delay.json').write_text(json.dumps({'lease_seconds':2,'wait_seconds':time.monotonic()-started,'scope':'real delay only; unmodified authentic metadata'}))
        params=SamplingParams(temperature=0,max_tokens=1,ignore_eos=True,
                             extra_args={'kv_transfer_params':metadata})
        results=llm.generate([{'prompt_token_ids':payload['prompt']}],params,use_tqdm=False)
        assert len(results)==1 and len(results[0].outputs[0].token_ids)==0
        assert results[0].outputs[0].finish_reason=='error', repr(results[0])
        result={'finish_reason':results[0].outputs[0].finish_reason, 'token_ids':list(results[0].outputs[0].token_ids),
                'num_cached_tokens':results[0].num_cached_tokens,
                'scope':'expired native lease control; local recompute diagnostic only; no READ payload/timing'}
        (output/'consumer-result.json').write_text(json.dumps(result,indent=2))
        print('CONSUMER_RESULT',json.dumps(result),flush=True)
    print('ENDPOINT_COMPLETE', role, flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--role',choices=['producer','consumer'])
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.role:
        endpoint(args.role,args.output)
        return
    processes=[]
    try:
        for device,role in enumerate(['producer','consumer']):
            env=os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(device),AFC_ENDPOINT=role,
                       AFC_NATIVE_TRACE=str(args.output/role),
                       VLLM_NIXL_SIDE_CHANNEL_HOST='127.0.0.1',
                       VLLM_NIXL_SIDE_CHANNEL_PORT=str(15600+device),
                       PYTHONPATH=str(Path(__file__).parent/'native_live'),
                       VLLM_RPC_BASE_PATH=env['TMPDIR']+'/'+role)
            Path(env['VLLM_RPC_BASE_PATH']).mkdir()
            log=(args.output/(role+'.log')).open('w')
            proc=subprocess.Popen([sys.executable,'-u',__file__,'--output',str(args.output),'--role',role],env=env,stdout=log,stderr=subprocess.STDOUT)
            processes.append((proc,log,role))
        deadline=time.monotonic()+720
        while any(p.poll() is None for p,_,_ in processes):
            failures=[(r,p.returncode) for p,_,r in processes if p.poll() not in (None,0)]
            assert not failures, failures
            assert time.monotonic()<deadline, 'two-engine capture timeout'
            time.sleep(1)
        assert all(p.returncode==0 for p,_,_ in processes)
        assert (args.output/'producer-metadata.json').is_file()
        assert (args.output/'consumer-result.json').is_file()
        traces=[]
        for f in args.output.glob('*/trace-*.jsonl'):
            traces.extend(json.loads(x) for x in f.read_text().splitlines())
        assert any(x['kind']=='register_native_kv' for x in traces), 'no native KV registration'
        reads=[x for x in traces if x['kind']=='make' and x['operation']=='READ']
        assert not reads, 'expired native request unexpectedly issued READ'
        assert any(x['kind']=='native_lease_check' and x['expired'] for x in traces), 'native lease did not expire'
        (args.output/'EXPIRY_COMPLETE').write_text('actual expired lease rejected before READ; no payload/timing claim\n')
    finally:
        for proc,log,_ in processes:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            log.close()


if __name__=='__main__':
    main()
