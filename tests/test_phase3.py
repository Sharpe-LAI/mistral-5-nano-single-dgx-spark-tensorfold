"""Offline GB10 phase 3 launch and non-interactive regression tests."""
import os
from pathlib import Path
import pty
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def run(root, *cmd, stdin=None, **flags):
    env = dict(PATH=os.environ["PATH"], HOME=str(root), **flags)
    return subprocess.run(cmd, cwd=root, env=env, stdin=stdin, text=True,
                          capture_output=True, timeout=10)


class Phase3(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copy(ROOT / "start.sh", self.root)
        shutil.copytree(ROOT / "scripts", self.root / "scripts")

    def test_terminal_first_start(self):
        # A real terminal without DRY_RUN used to invoke the interactive wizard.
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        wizard = self.root / "scripts/check_memory.py"
        wizard.write_text("open('wizard-ran', 'w').close()\n")
        result = run(self.root, "./start.sh", stdin=slave, HOST="127.0.0.1", PARALLEL="0")
        self.assertIn("PARALLEL must be", result.stderr)
        self.assertFalse((self.root / "wizard-ran").exists())
        self.assertFalse((self.root / "model-config.env").exists())
        config = self.root / ".env"
        config.write_text("PARALLEL=2\n")
        result = run(self.root, "./start.sh", stdin=slave, DRY_RUN="1")
        self.assertIn("--parallel 2", result.stdout)
        self.assertEqual(config.read_text(), "PARALLEL=2\n")

    def test_flags(self):
        result = run(self.root, "./start.sh", DRY_RUN="1", GB10_PHASE3="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        for word in ("-gb10-p3-v1", "TC_GDP=1", "TC_MOE=1", "MX8_GDP=1", "MX8_TRUNK=0"):
            self.assertIn(word, result.stdout)
        for opts in (dict(TF_NEMOCHONK_TC_MOE="1"), dict(GB10_PHASE3="1", TF_SM="120"),
                     dict(GB10_PHASE3="1", TF_NEMOCHONK_MX8_GDP="0")):
            self.assertNotEqual(run(self.root, "./start.sh", DRY_RUN="1", **opts).returncode, 0)

    def test_profiles(self):
        result = run(self.root, "scripts/compare-phase3.sh", DRY_RUN="1")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(result.stdout.count("-gb10-p3-v1"), 4)
        self.assertEqual(result.stdout.count("TC_GDP=1"), 2)
        self.assertEqual(result.stdout.count("TC_MOE=1"), 2)
        self.assertNotIn("-gb10-p3-v1", result.stdout.split("Testing Stock")[-1])

    def test_failure_does_not_benchmark_bad_profile_or_skip_stock(self):
        def stub(name, text):
            path = self.root / name
            path.write_text("#!/bin/bash\n" + text)
            path.chmod(0o755)
        stub("scripts/prepare.sh", "exit 0")
        stub("start.sh", 'echo "restart $GB10_PHASE3"')
        stub("docker", 'exit "${MOCK_FAIL:-0}"')
        stub("python3", '''if [[ "$1" == tools/check.py && "$TF_NEMOCHONK_TC_GDP$TF_NEMOCHONK_TC_MOE" == 10 ]]; then
  echo "greedy failed" >&2
  exit 1
fi
if [[ "$1" == tools/rounds.py ]]; then echo "benchmark $GB10_PHASE3"; fi
''')
        driver = self.root / "scripts/compare-phase3.sh"
        driver.write_text(driver.read_text().replace("set -euo pipefail", 'set -euo pipefail\nexport PATH="$PWD:$PATH"'))
        result = run(self.root, "scripts/compare-phase3.sh")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("greedy failed", result.stdout)
        self.assertEqual(result.stdout.count("benchmark 1"), 3)
        self.assertIn("benchmark 0", result.stdout)
        early = run(self.root, "scripts/compare-phase3.sh", MOCK_FAIL="1")
        self.assertNotEqual(early.returncode, 0)
        self.assertNotIn("restart", early.stdout)
