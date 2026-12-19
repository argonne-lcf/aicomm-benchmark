"""Frozen prior-evidence routing/descriptor identity, not a source of live routes."""
import json
from pathlib import Path

def check(r,n,ds,us):
    gold,exact,uniform=json.loads((Path(__file__).resolve().parents[1]/'reviewed/contracts.json').read_text())[r]
    def strip(t):return [{k:v for k,v in rec.items() if k!='timings'} for rec in t]
    def same(a,b):return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)
    for k,v in gold.items():
        if not same(strip(n[k]) if k=='traces' else n[k],v):raise ValueError('held-out route/profile mismatch: '+k)
    if not same(ds,exact) or not same(us,uniform):raise ValueError('held-out descriptor mismatch')
    if len(n['measured_traces'])!=6 or not all(same(strip(t),gold['traces']) for t in n['measured_traces']):raise ValueError('measured route mismatch')
