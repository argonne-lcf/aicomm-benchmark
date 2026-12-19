#!/usr/bin/env python3
"""Offline verification/CSV reader. Optionally compare every paper table with the reviewed ZIP."""
import argparse
import ast
import csv
import gzip
import hashlib
import io
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPER = 'f08427f70fee495945814e0e84c2ec71d4ef5f95a6912016f9e91d65338c4a3f'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def rows(name):
    with (ROOT / name).open(newline='') as f:
        return list(csv.DictReader(f))


def read(r):
    path = ROOT / r['local_copy']; b = path.read_bytes()
    if path.suffix == '.gz':
        b = gzip.decompress(b)
    need(len(b) == int(r['bytes']) and digest(b) == r['sha256'], str(path))
    need(len(list(csv.DictReader(io.StringIO(b.decode())))) == int(r['data_rows']), 'row count: '+str(path))
    return b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paper-zip', type=Path)
    p.add_argument('--table', help='write one verified table to stdout by its local_copy name (including .gz if listed)')
    args = p.parse_args()
    for line in (ROOT / 'catalog/inventory.sha256').read_text().splitlines():
        expected, name = line.split(None,1); need(digest((ROOT / name).read_bytes()) == expected,name)
    tables = rows('catalog/paper-tables.csv'); extra = rows('catalog/companion-tables.csv'); sources = rows('catalog/sources.csv')
    if args.table:
        matches = [r for r in tables+extra if r['local_copy'] == args.table]
        need(len(matches)==1, 'unknown or duplicated table name'); sys.stdout.buffer.write(read(matches[0])); return
    need(len(tables)==47 and len(extra)==47 and len({r['archive_member'] for r in tables})==47,'table coverage')
    if args.paper_zip:
        need(digest(args.paper_zip.read_bytes()) == PAPER,'not the reviewed paper ZIP')
        with zipfile.ZipFile(args.paper_zip) as z:
            need({n for n in z.namelist() if n.endswith('.csv')} == {r['archive_member'] for r in tables},'missing paper table')
            for r in tables: need(z.read(r['archive_member']) == read(r),r['archive_member'])
    for r in tables+extra: read(r)
    files = {r['path'] for r in sources}
    need(len(files)==len(sources) and files == {str(f.relative_to(ROOT)) for sub in ('drivers','evidence') for f in (ROOT/sub).rglob('*') if f.is_file() and '__pycache__' not in f.parts},'file coverage')
    for r in sources:
        b=(ROOT/r['path']).read_bytes(); need(digest(b)==r['sha256'],r['path'])
        if r['path'].endswith(('.py','.py.source')): ast.parse(b, r['path'])
    atlas=rows('catalog/operation-atlas-runs.csv'); runs=rows('runs.csv'); jobs={r['job'] for r in runs} - {'none'}
    need(len(atlas)==358 and sum(int(r['positions_from_0']) for r in atlas)==22276,'atlas coverage')
    need({r['job'] for r in atlas} <= jobs,'atlas allocation missing from runs.csv')
    refs='; '.join(r['paper_location'] for r in runs)
    for i in range(3,16): need(re.search(rf'Fig {i}(?!\d)',refs) or (i in (5,6) and 'Fig 5-6' in refs),f'Fig {i}')
    for r in runs:
        path=r['driver_under_drivers']; need(path=='—' or (ROOT/'drivers'/path).exists(), path)
    for r in rows('catalog/nixl-sources.csv'):
        if r['local_exact_copy']: need(digest((ROOT/r['local_exact_copy']).read_bytes())==r['sha256'],r['execution_member'])
    print(f'PASS: {len(tables)} reviewed tables, {len(extra)} companion tables, {len(files)} source/data files; {len(runs)} catalog rows, {len(jobs)} distinct jobs; {len(atlas)} atlas strata covering 22,276 indexed contrasts. Offline evidence only.')


if __name__=='__main__':
    main()
