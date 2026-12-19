"""Check the module, config and import path a spooled job passes to its ranks."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHERS = sorted(p.relative_to(ROOT) for p in (ROOT / "examples").rglob("jobscript*.sh")
                   if p.parent.name != "test" and p.relative_to(ROOT / "examples").parts[0].split("_")[0]
                   in {str(n) for n in (*range(1, 15), 17)})


@pytest.mark.parametrize("launcher", LAUNCHERS, ids=str)
@pytest.mark.parametrize("mode", ["PBS_BATCH", "PBS_INTERACTIVE"])
def test_spooled_job_points_to_checkout_and_existing_config(tmp_path, launcher, mode):
    checkout = tmp_path / "renamed checkout"
    example = checkout / launcher.parent
    example.mkdir(parents=True)
    (checkout / "aicomm_benchmark").symlink_to(ROOT / "aicomm_benchmark")
    for cfg in (ROOT / launcher.parent).glob("*.yaml"):
        (example / cfg.name).symlink_to(cfg)
    spool = tmp_path / "spooled-job" if mode == "PBS_BATCH" else checkout / launcher
    work = example if mode == "PBS_BATCH" else checkout
    spool.write_bytes((ROOT / launcher).read_bytes())
    nodefile = tmp_path / "nodes"
    nodefile.write_text("fake-node\n")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    capture = tmp_path / "argv.json"
    # Stand in for the scheduler and module system, not the job's path logic.
    for name in ("module", "conda", "ip", "scontrol", "python3"):
        stub = bindir / name
        stub.write_text("#!/bin/sh\nexit 0\n")
        stub.chmod(0o755)
    for name in ("mpiexec", "srun"):
        stub = bindir / name
        stub.write_text(f"#!{sys.executable}\nimport json, os, sys\n"
                        "with open(os.environ['CAPTURE'], 'w') as stream:\n"
                        "    json.dump([sys.argv[1:], os.environ.get('PYTHONPATH', '')], stream)\n")
        stub.chmod(0o755)
    result = subprocess.run(["bash", str(spool)], cwd=work, capture_output=True, text=True,
                            timeout=20, env={"HOME": str(tmp_path), "PBS_ENVIRONMENT": mode,
                            "PBS_O_WORKDIR": str(work), "PBS_NODEFILE": str(nodefile),
                            "PATH": str(bindir) + os.pathsep + os.defpath,
                            "MPIEXEC": str(bindir / "mpiexec"), "PYTHONPATH": "", "CAPTURE": str(capture)})
    assert result.returncode == 0 and capture.is_file(), result.stderr
    argv, paths = json.loads(capture.read_text())
    assert argv[argv.index("-m") + 1] == "aicomm_benchmark"
    config_dir = Path(next(a.split("=", 1)[1] for a in argv if a.startswith("--config-path=")))
    config = next(a.split("=", 1)[1] for a in argv if a.startswith("--config-name="))
    assert config_dir.resolve() == example.resolve()
    assert (config_dir / (config + ".yaml")).is_file()
    assert checkout in [Path(p).resolve() for p in paths.split(os.pathsep) if p]
