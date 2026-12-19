"""Check one stock results.json, never run a collective or generate a timing."""
import json
import sys
from pathlib import Path

case, path = sys.argv[1:]
record = json.loads(Path(path).read_text())
checks = record['correctness']
if len(record['measurements']) != 1:
    sys.exit(f'{case}: expected exactly one measurement in {path}; see terminal.log')
row, = record['measurements']
expected = {'basic': 'allreduce', 'dispatch': 'alltoallv'}[case]
if not (record['run']['mpi_size'] == row['group_size'] == 4
        and row['collective'] == expected and row['comm_mode'] == 'flatview'
        and checks['enabled'] is True and checks['passed'] is True
        and checks['total_checks'] == 12 and checks['total_failures'] == checks['total_skipped'] == 0):
    sys.exit(f'{case}: unexpected geometry, operation or verification counts; see {path}')
if case == 'basic' and row['buffer_bytes'] != 65536:
    sys.exit('basic: expected 65536 input bytes per rank')
if case == 'dispatch' and not (row['logical_bytes'] == 262144
                               and row['dtype'] == 'float32' and row['row_width'] == 128
                               and row['peer_splits'] == [[23, 23, 26, 56], [14, 30, 47, 37],
                                                          [27, 41, 20, 40], [5, 45, 30, 48]]
                               and row['receive_rows_by_rank'] == [69, 139, 123, 181]
                               and row['group_ranks'] == [0, 1, 2, 3]):
    sys.exit('dispatch: measurement does not match paper descriptor')
print(f'{case}: verified {expected} on four ranks (12 checks), {path}')
