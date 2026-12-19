"""Run with the artifact's Python, from outside the source checkout."""
from importlib import metadata, resources
from pathlib import Path
import subprocess
import sys
import sysconfig
import unittest

import aicomm_benchmark


class InstalledDistributionTests(unittest.TestCase):
    def setUp(self):
        self.dist = metadata.distribution("aicomm-benchmark")

    def test_installed_namespace(self):
        self.assertEqual(self.dist.metadata["Name"], "aicomm-benchmark")
        self.assertEqual(self.dist.version, aicomm_benchmark.__version__)
        installed = Path(str(self.dist.locate_file("aicomm_benchmark/__init__.py")))
        self.assertEqual(Path(aicomm_benchmark.__file__).resolve(), installed.resolve())
        self.assertEqual(installed.parent.parent.resolve(), Path(sysconfig.get_path("purelib")).resolve())
        self.assertEqual((self.dist.read_text("top_level.txt") or "").splitlines(), ["aicomm_benchmark"])

    def test_packaged_resources(self):
        root = resources.files("aicomm_benchmark")
        for name in ("config/config.yaml", "config/config_spec.json", "ccl/ccl_bench.cpp",
                     "ccl/ccl_correctness.hpp", "transfer/pci_fixed.cpp", "transfer/pci_fixed_cuda.cu"):
            with self.subTest(resource=name):
                self.assertTrue(root.joinpath(*name.split("/")).is_file())

    def test_console_and_module(self):
        scripts = [ep.name for ep in self.dist.entry_points if ep.group == "console_scripts"]
        self.assertCountEqual(scripts, ["aicomm_benchmark", "aicomm-benchmark"])
        bin_dir = Path(sysconfig.get_path("scripts"))
        for name in scripts:
            self.check_config_dump([str(bin_dir / name)])
        self.check_config_dump([sys.executable, "-m", "aicomm_benchmark"])

    def check_config_dump(self, prefix):
        with self.subTest(command=prefix):
            result = subprocess.run([*prefix, "--cfg", "job"], capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("framework: pytorch", result.stdout)


if __name__ == "__main__":
    unittest.main()
