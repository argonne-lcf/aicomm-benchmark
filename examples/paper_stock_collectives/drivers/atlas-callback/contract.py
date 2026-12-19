import json
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'application-fidelity-full-training'))
from communication_contract import validate_rows
MODES=('native_callback','aicomm_callback','native_blocking','aicomm_blocking')
KEYS=('25','100')
SAMPLES=24

def order(sample):
    i=sample%4
    return list(MODES[i:]+MODES[:i])

def load_layouts(path):
    d=json.loads(Path(path).read_text())
    if d['world_size']!=4 or d['parameter_count']!=8030261248 or d['software']['torch']!='2.12.0+cu130':raise ValueError('wrong reference')
    if set(d['templates'])!=set(KEYS):raise ValueError('wrong keys')
    for k,layout in d['templates'].items():
        validate_rows(layout,layout,4)
        if len(layout)!={'25':162,'100':98}[k] or sum(r['logical_bytes'] for r in layout)!=16060522496:raise ValueError('wrong buckets/bytes')
        if any(r['dtype']!='bfloat16' or r['predecessor']!=(layout[i-1]['bucket_index'] if i else None) for i,r in enumerate(layout)):raise ValueError('wrong dtype/order')
    return d['templates']

def verify_rank(d,rank,repeat,layouts):
    if d['rank']!=rank or d['process_repeat']!=repeat or d['world_size']!=4 or d['torch']!='2.12.0+cu130':raise ValueError('rank/runtime mismatch')
    if d['layouts']!=layouts or len(d['hosts'])!=4 or len(set(d['hosts']))!=1 or d['host']!=d['hosts'][rank]:raise ValueError('layout/host mismatch')
    expected=[(k,s,m) for k in KEYS for s in range(SAMPLES) for m in order(s)]
    if [(r['key'],r['sample'],r['mode']) for r in d['samples']]!=expected:raise ValueError('sample/order mismatch')
    for r in d['samples']:
        if r['warmup']!=(r['sample']<4) or r['output_equal'] is not True:raise ValueError('output/warmup failure')
        n=len(layouts[r['key']])
        if len(r['cuda_operation_ms'])!=n or len(r['host_operation_ms'])!=n:raise ValueError('operation count')
        values=[r['cuda_sequence_ms'],r['host_sequence_ms']]+r['cuda_operation_ms']+r['host_operation_ms']
        if any(not math.isfinite(v) or v<=0 for v in values):raise ValueError('nonfinite timing')
    return d
