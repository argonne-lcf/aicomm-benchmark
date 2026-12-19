#!/usr/bin/env python3
"""Render ten stock shape controls from the reviewed routing tables, not from a model."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROLES = ('count', 'dispatch', 'weight', 'ID', 'combine')
PRIMARY = ('counts', 'hidden rows', 'gate weights', 'expert IDs', 'weighted outputs')
DTYPES = ('int64', 'float32', 'float32', 'int64', 'float32')
WIDTHS = (1, 128, 1, 1, 128)


def matrices(study, site, job, group, control):
    if study == 'primary':
        if control != 'exact' or (site, job) not in {('Tara', '12455'), ('Tara', '12456'), ('Aurora', '9228693')}:
            raise ValueError('primary supports only exact matrices from a measured site/job')
        file = ROOT / 'evidence/cases/moekv/moe-splits.csv'
    else:
        if (site, job) not in {('Tara', '12877'), ('Aurora', '9234030'), ('Frontier', '6200009')}:
            raise ValueError('held-out site/job mismatch')
        file = ROOT / ('evidence/moe/frontier-data/peers.csv' if site == 'Frontier' else 'evidence/moe/peers.csv')
    with file.open() as f:
        rows = [r for r in csv.DictReader(f) if r['site'] == site and r.get('job', job) == job
                and int(r.get('group', r.get('repeat'))) == group]
    result = []
    for op in range(10):
        arm = [r for r in rows if int(r.get('index', r.get('op'))) == op]
        if study == 'primary':
            arm.sort(key=lambda r: int(r['rank']))
            if [int(r['rank']) for r in arm] != list(range(4)) or not all(r['role'] == PRIMARY[op % 5] for r in arm):
                raise ValueError('missing/duplicate native rank or wrong role')
            mat = [json.loads(r['send_rows']) for r in arm]
            if list(map(list, zip(*mat))) != [json.loads(r['recv_rows']) for r in arm]:
                raise ValueError('receive transpose mismatch')
        else:
            arm.sort(key=lambda r: (int(r['src']), int(r['dst'])))
            if [(int(r['src']), int(r['dst'])) for r in arm] != [(s,d) for s in range(4) for d in range(4)]:
                raise ValueError('missing/duplicate source-destination edge')
            if not all(r['name'] == ROLES[op % 5] and int(r['bytes_per_row']) == (8,512,4,8,512)[op % 5] for r in arm):
                raise ValueError('unexpected operation or row size')
            mat = [[int(r[f'{control}_rows']) for r in arm[i:i+4]] for i in range(0,16,4)]
        result.append(mat)
    return result


def render(study, site, job, group, control):
    import yaml

    class Indent(yaml.SafeDumper):
        def increase_indent(self, flow=False, indentless=False):
            return super().increase_indent(flow, False)

    cfg = yaml.safe_load((ROOT / 'configs/dispatch.yaml').read_text())
    template = cfg.pop('dispatch')
    cfg['order_of_run'] = []
    cfg['ccl_backend'] = 'xccl' if site == 'Aurora' else 'nccl'
    for i, mat in enumerate(matrices(study, site, job, group, control)):
        from copy import deepcopy
        task = deepcopy(template)
        name = f'layer{i//5}_{ROLES[i%5].lower()}'
        task['collective']['payload'] = dict(dtype=DTYPES[i%5], row_width=WIDTHS[i%5], peer_splits=mat)
        cfg['order_of_run'].append(name)
        cfg[name] = task
    return (f'# Stock synthetic shape controls; NOT historical timing or native replay.\n'
            f'# {study} {site} job {job} group {group}, {control} row counts.\n'
            + yaml.dump(cfg, Dumper=Indent, sort_keys=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('study', choices=['primary','heldout'])
    p.add_argument('site', choices=['Tara','Aurora','Frontier'])
    p.add_argument('job')
    p.add_argument('group', type=int)
    p.add_argument('control', choices=['exact','uniform'])
    args = p.parse_args()
    print(render(args.study,args.site,args.job,args.group,args.control), end='')
