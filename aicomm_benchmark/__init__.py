"""AIComm communication benchmarks."""
import os as _os
import warnings as _warnings
__version__ = "0.5.2"
# Legacy environment spellings remain accepted for the transition release.
for _key, _value in list(_os.environ.items()):
    for _prefix in ("DLCOMM_", "DL_COMM_"):
        if _key.startswith(_prefix):
            _new = "AICOMM_" + _key[len(_prefix):]
            _os.environ.setdefault(_new, _value)
            _warnings.warn(f"{_key} is deprecated; use {_new}", DeprecationWarning, stacklevel=2)
