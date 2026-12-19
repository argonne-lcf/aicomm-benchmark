"""Two-host live pretrained connector correctness; intrusive, not latency/lifetime replay."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from mpi4py import MPI


def run(output):
    import torch
    import numpy as np
    from nixl._api import nixl_agent
    from nixl_read_registry import direct_read
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2
    hosts = comm.allgather(socket.gethostname())
    assert len(set(hosts)) == 2, hosts
    addresses = comm.allgather(socket.gethostbyname(socket.gethostname()))
    assert len(set(addresses)) == 2, addresses
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    agent = nixl_agent('live-prereq-'+str(rank)+'-'+str(os.getpid()))
    tensor = torch.arange(65536, device='cuda', dtype=torch.int64).to(torch.uint8) if rank == 0 else torch.zeros(65536, device='cuda', dtype=torch.uint8)
    torch.cuda.synchronize()
    registration = agent.register_memory([tensor])
    metadata = comm.allgather(agent.get_agent_metadata())
    peer = agent.add_remote_agent(metadata[1-rank])
    rows = np.asarray([[tensor.data_ptr(),65536,0,65536,1]], dtype=np.uint64)
    allrows = comm.allgather(rows.tolist())
    comm.Barrier()
    if rank == 1:
        local = agent.prep_xfer_dlist('NIXL_INIT_AGENT',rows,mem_type='VRAM')
        remote = agent.prep_xfer_dlist(peer,np.asarray(allrows[0],dtype=np.uint64),mem_type='VRAM')
        state = direct_read(agent,local,remote,[0],[0],b'live-prerequisite')
        probe_exact = state == 'DONE' and torch.equal(tensor,torch.arange(65536,device='cuda',dtype=torch.int64).to(torch.uint8))
        for h in (local,remote): agent.release_dlist_handle(h)
        notifications = []
    else:
        deadline = time.monotonic()+30
        notifications = []
        while not notifications and time.monotonic()<deadline:
            notifications = [(sender,msg.hex()) for sender,messages in agent.get_new_notifs().items() for msg in messages]
        assert len(notifications)==1 and notifications[0][1]==b'live-prerequisite'.hex()
        state = 'NOTIFIED'; probe_exact = True
    assert probe_exact
    probes = comm.allgather(dict(rank=rank,host=hosts[rank],address=addresses[rank],state=state,probe_exact=probe_exact,notifications=notifications,backends=list(agent.backends)))
    if rank == 0: (output/'probe.json').write_text(json.dumps(probes,indent=2))
    agent.deregister_memory(registration)
    del agent, tensor
    torch.cuda.empty_cache()
    comm.Barrier()
    role = ['producer','consumer'][rank]
    env = os.environ.copy()
    rpc = Path('/tmp')/('afcl-'+str(os.getpid()))
    rpc.mkdir(mode=0o700)
    env.update(CUDA_VISIBLE_DEVICES='0', AFC_ENDPOINT=role,
               AFC_NATIVE_TRACE=str(output/role), VLLM_NIXL_SIDE_CHANNEL_HOST=addresses[rank],
               VLLM_NIXL_SIDE_CHANNEL_PORT='15600',
               PYTHONPATH=str(Path(__file__).parent/'native_live'),
               VLLM_RPC_BASE_PATH=str(rpc), TMPDIR=str(rpc))
    try:
        with (output/(role+'.log')).open('w') as log:
            proc = subprocess.Popen([sys.executable,'-u',str(Path(__file__).parent/'native_connector_live.py'),'--output',str(output),'--role',role],env=env,stdout=log,stderr=subprocess.STDOUT)
            (output/('endpoint-process-'+str(rank)+'.json')).write_text(json.dumps(dict(rank=rank,host=hosts[rank],address=addresses[rank],role=role,pid=proc.pid),indent=2))
            try: code = proc.wait(timeout=650)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try: proc.wait(timeout=20)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
                raise
        assert code == 0, (role,code)
        (output/('rank-complete-'+str(rank))).write_text('COMPLETE\n')
    finally:
        __import__('shutil').rmtree(rpc,ignore_errors=True)
    comm.Barrier()
    if rank == 0:
        sys.path.insert(0,str(Path(__file__).parent/'native_live'))
        from snapshot_helpers import verify_snapshot_pair
        verification = verify_snapshot_pair(output)
        (output/'snapshot-verification.json').write_text(json.dumps(verification,indent=2))
        (output/'SNAPSHOT_COMPLETE').write_text('intrusive native selected bytes exact\n')
        (output/'CAPTURE_COMPLETE').write_text('two-host live native READ handle dispatch only\n')
    comm.Barrier()

if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--output',required=True)
    args=parser.parse_args()
    try: run(args.output)
    except BaseException:
        __import__('traceback').print_exc()
        MPI.COMM_WORLD.Abort(1)
