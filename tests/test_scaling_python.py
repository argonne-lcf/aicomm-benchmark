"""Exercise interpreter selection without sourcing Aurora modules or launching ranks."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


SCALING = Path(__file__).resolve().parents[1] / "tools" / "examples_dl_scaling"


@pytest.mark.parametrize("example", ["across", "combined", "within"])
@pytest.mark.parametrize("selection", ["default", "name", "relative", "absolute", "missing", "nonexec", "directory", "empty"])
def test_scaling_python(tmp_path, example, selection):
    # Module load simulates activating a venv after the shell has started.
    bindir = tmp_path / "module env" / "bin"
    bindir.mkdir(parents=True)
    for name in ("python3", "custom-python"):
        (bindir / name).symlink_to(sys.executable)
    startup = tmp_path / "startup.sh"
    startup.write_text('source() { :; }\nmodule() { export PATH="$MODULE_BIN:$PATH"; }\n')
    # Always intercept MPI, even if the script regresses and skips module load.
    launcher = tmp_path / "mpiexec"
    launcher.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$LAUNCH_ARGS"\n')
    launcher.chmod(0o755)
    nodefile = tmp_path / "nodes"
    nodefile.write_text("test-host\n")
    args_file = tmp_path / "launch-args"
    env = dict(os.environ, PATH=f"{tmp_path}:{os.defpath}",
               BASH_ENV=str(startup), MODULE_BIN=str(bindir),
               PBS_NODEFILE=str(nodefile), LAUNCH_ARGS=str(args_file))
    env.pop("PYTHON_BIN", None)
    expected = bindir / ("python3" if selection == "default" else "custom-python")
    overrides = {"name": expected.name, "relative": str(expected.relative_to(tmp_path)),
                 "absolute": str(expected), "missing": "no-such-test-python",
                 "nonexec": str(nodefile), "directory": str(bindir), "empty": ""}
    if selection in overrides:
        env["PYTHON_BIN"] = overrides[selection]

    result = subprocess.run(["bash", str(SCALING / example / f"run_{example}.sh")],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=10)
    if selection in {"missing", "nonexec", "directory", "empty"}:
        assert result.returncode != 0
        assert "PYTHON_BIN" in result.stderr
        assert not args_file.exists()
    else:
        assert result.returncode == 0, result.stderr
        # Resolving the symlink's target would bypass the selected virtualenv.
        assert args_file.read_text().splitlines()[-2:] == [str(expected), f"{example}.py"]