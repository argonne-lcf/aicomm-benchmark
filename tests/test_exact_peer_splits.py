"""Stock, non-extension exact Alltoall(v) contract."""
import importlib.util

import pytest
from omegaconf import OmegaConf


def config():
    return OmegaConf.create({'collective_name': 'alltoallv', 'collective_op': None,
                             'iterations': 2, 'warmup_iterations': 1,
                             'payload': {'dtype': 'float32', 'row_width': 3,
                                         'peer_splits': [[0, 2], [1, 4]]}})


def test_exact_descriptor():
    assert importlib.util.find_spec('aicomm_benchmark.comm.exact_splits'), 'missing stock exact split contract'
    from aicomm_benchmark.comm.exact_splits import ExactSplits
    plan = ExactSplits.parse(config(), 2)
    assert plan.sends(1) == [1, 4]
    assert plan.receives(1) == [2, 4]
    assert plan.logical_bytes == 84


@pytest.mark.parametrize('key,value', [('peer_splits', [[True, 2], [0, 1]]),
    ('peer_splits', [[1, 2]]), ('peer_splits', [[1, -2], [1, 1]]),
    ('peer_splits', [[1.0, 2], [3, 4]]), ('peer_splits', [[1, 2], [3]]),
    ('row_width', 0), ('count', 7), ('buffer_size', '84B'), ('dtype', 'float8')])
def test_exact_rejects_invalid(key, value):
    from aicomm_benchmark.comm.exact_splits import ExactSplits
    cfg = config(); cfg.payload[key] = value
    with pytest.raises(ValueError):
        ExactSplits.parse(cfg, 2)
