import json
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'application-fidelity-inference'))
from tp_contract import validate_trace
MODES=('native_blocking','aicomm_blocking','native_functional','aicomm_functional')
KEYS=('128-prefill','128-decode','512-prefill','512-decode')
SAMPLES=24

def order(sample):
    i=sample%4
    return list(MODES[i:]+MODES[:i])

def load_layouts(path):
    d=json.loads(Path(path).read_text())
    if d['rank']!=0 or d['world_size']!=4 or d['software']!={'torch':'2.12.0+cu130','transformers':'4.57.3'}:raise ValueError('wrong native reference')
    if set(d['templates'])!=set(KEYS):raise ValueError('wrong template keys')
    for key,layout in d['templates'].items():
        context,phase=key.split('-')
        validate_trace([dict(r,cuda_ms=1) for r in layout],4,int(context) if phase=='prefill' else 1,4096,32)
    return d['templates']

def verify_rank(d,rank,repeat,layouts):
    if d['rank']!=rank or d['process_repeat']!=repeat or d['world_size']!=4 or d['torch']!='2.12.0+cu130':raise ValueError('rank/runtime mismatch')
    if d['layouts']!=layouts or len(d['hosts'])!=4 or len(set(d['hosts']))!=1 or d['host']!=d['hosts'][rank]:raise ValueError('layout/host mismatch')
    expected=[(k,s,m) for k in KEYS for s in range(SAMPLES) for m in order(s)]
    if [(r['key'],r['sample'],r['mode']) for r in d['samples']]!=expected:raise ValueError('sample/order mismatch')
    for r in d['samples']:
        if r['warmup']!=(r['sample']<4) or r['output_equal'] is not True:raise ValueError('output/warmup failure')
        if len(r['cuda_operation_ms'])!=64 or len(r['host_operation_ms'])!=64:raise ValueError('operation count')
        values=[r['cuda_sequence_ms'],r['host_sequence_ms']]+r['cuda_operation_ms']+r['host_operation_ms']
        if any(not math.isfinite(v) or v<=0 for v in values):raise ValueError('nonfinite timing')
    return d
