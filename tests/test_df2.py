import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rounds


class Tuning(unittest.TestCase):
    def launch(self, **kw):
        env = dict(HOME=os.environ["HOME"], PATH=os.environ["PATH"], MODEL_CONFIG="/dev/null",
                   DRY_RUN="1", DRAFTS="dflash2", **kw)
        return subprocess.run(["./start.sh"], cwd=ROOT, env=env, text=True, capture_output=True)

    def test_isolation(self):
        default = self.launch()
        self.assertEqual(default.returncode, 0, default.stderr)
        self.assertNotIn("-df2-v1", default.stdout)
        tuned = self.launch(DF2_TUNE="1")
        self.assertEqual(tuned.returncode, 0, tuned.stderr)
        for item in ("-df2-v1", "DF2_MAX_NODES=3", "DF2_SHORTLIST_VOCAB=32768", "--drafter"):
            self.assertIn(item, tuned.stdout)

    def test_invalid(self):
        for opts in (dict(TF_NEMOCHONK_DF2_MAX_NODES="16"), dict(TF_NEMOCHONK_DF2_SHORTLIST_VOCAB="1")):
            self.assertNotEqual(self.launch(DF2_TUNE="1", **opts).returncode, 0)

    def test_delta(self):
        before = dict.fromkeys(rounds.FIELDS, 7)
        data = [2592, 88.485745, 1218, 6803, 1363, 1]
        after = rounds.parse("\n".join(f"tensorfold:{k} {7 + v}" for k, v in zip(rounds.FIELDS, data)))
        self.assertEqual([round(x, 2) for x in rounds.measure(before, after)],
                         [2592, 29.29, 2.13, 72.65, 20.04])
        after["request_latency_seconds_count"] += 1
        with self.assertRaises(ValueError):
            rounds.measure(before, after)
