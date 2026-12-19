"""Partial output from a multi-point NIXL cell is not a successful cell."""
from test_sweep_layers import SweepHarness


class TestTaraNixlSweep(SweepHarness):
    def test_partial_verdict_fails_quick_cells_and_batch_exit(self):
        self._exe(self.w / 'python_stub', '#!/bin/bash\necho "byte-exact check: PASS"\n')
        p, rows = self.sweep('nixl', nodes='2')
        status = {r['cell']: r['status'] for r in rows}
        for cell in ('READ_DRAM', 'READ_VRAM', 'MODE_prepped', 'MODE_batch', 'MODE_notif'):
            self.assertEqual(status[cell], 'failed', cell)
        self.assertNotEqual(p.returncode, 0)

    def test_default_rail_selection_warning_is_not_transfer_failure(self):
        self._exe(self.w / 'python_stub', '''#!/bin/bash
        echo 'W1219 20:21:13.612647 3341038 libfabric_rail_manager.cpp:259] Using default (all) rail selection policy for DRAM memory type due to previous errors'
        printf 'byte-exact check: PASS\\nbyte-exact check: PASS\\n'
        ''')
        _, rows = self.sweep('nixl', nodes='2')
        self.assertEqual(next(r for r in rows if r['cell'] == 'READ_DRAM')['status'], 'ok')

    def test_nixl_csv_records_launched_ranks(self):
        _, rows = self.sweep('nixl', nodes='2')
        self.assertEqual({r['ranks'] for r in rows}, {'2'})

    def test_mpi_manual_control_on_tara_sweep(self):
        self.sweep('nixl', nodes='2')
        launches = [line for line in self.log().splitlines() if line.startswith('PY ')]
        self.assertEqual(len(launches), 9)
        for line in launches:
            self.assertIn('--rendezvous mpi', line)
            self.assertIn('--progress-mode manual', line)
