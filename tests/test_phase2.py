"""Offline launcher checks. No Docker or GPU is needed."""
import os
from pathlib import Path
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]


def dry_run(*cmd, **flags):
    env = dict(PATH=os.environ["PATH"], HOME=os.environ["HOME"], DRY_RUN="1",
               MODEL_CONFIG="/dev/null", **flags)
    return subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True)


class Phase2(unittest.TestCase):
    def test_isolated_image_and_precision(self):
        stock = dry_run("./start.sh")
        self.assertEqual(stock.returncode, 0)
        self.assertNotIn("-gb10-p2", stock.stdout)
        self.assertNotIn("MX8_", stock.stdout)
        result = dry_run("./start.sh", GB10_PHASE2="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("-gb10-p2-v1", result.stdout)
        for key in ("GDP", "TRUNK", "HEAD"):
            self.assertIn(f"TF_NEMOCHONK_MX8_{key}=0", result.stdout)
        self.assertIn("TF_NEMOCHONK_SPARSE_W2=1", result.stdout)
        self.assertIn("TF_NEMOCHONK_DECODE_OVERLAP=1", result.stdout)

    def test_combined(self):
        result = dry_run("./start.sh", GB10_PHASE2="1", DRAFTS="dflash2", DF2_TUNE="1",
                         TF_NEMOCHONK_MX8_HEAD="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("-df2-v1-gb10-p2-v1", result.stdout)
        self.assertIn("TF_NEMOCHONK_DF2_MAX_NODES=3", result.stdout)
        self.assertIn("TF_NEMOCHONK_MX8_HEAD=1", result.stdout)
        self.assertIn("lossy", result.stderr)

    def test_invalid_or_inactive(self):
        for opts in (dict(GB10_PHASE2="2"), dict(TF_NEMOCHONK_MX8_TRUNK="1"),
                     dict(GB10_PHASE2="1", TF_NEMOCHONK_DECODE_OVERLAP="2")):
            self.assertNotEqual(dry_run("./start.sh", **opts).returncode, 0)

    def test_matrix(self):
        for args, count in [((), 5), (("--mx8",), 9)]:
            run = dry_run("scripts/compare-phase2.sh", *args, DRAFTS="mtp")
            self.assertEqual(run.returncode, 0, run.stderr)
            sections = run.stdout.split("## mtp · ")[1:]
            self.assertEqual(len(sections), count)
            self.assertTrue(sections[-1].startswith("Stock"))
            self.assertNotIn("-gb10-p2-v1", sections[-1])
            self.assertNotIn("--drafter", run.stdout)
            self.assertEqual(run.stdout.count("TF_NEMOCHONK_MX8_GDP=1"), 2 if args else 0)
