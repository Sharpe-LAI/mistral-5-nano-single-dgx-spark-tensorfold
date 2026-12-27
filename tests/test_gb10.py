"""Exercise the production launcher and image selection without a GPU."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PROFILE = "bf16-3n-64k-topk"
BASE = "tensorfold-nemochonk:main-dcb3079-sm121"
TREE = BASE + "-gb10-p4-v1"


class GB10(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.config = self.home / "config.env"
        self.env = dict(PATH=f"{self.home}:{os.environ['PATH']}", HOME=str(self.home),
                        MODEL_CONFIG=str(self.config), DRY_RUN="1")

    def invoke(self, *args, **env):
        return subprocess.run(args, cwd=ROOT, env={**self.env, **env}, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=15)

    def launch(self, *args, **env):
        run = self.invoke("./start.sh", "restart", *args, **env)
        self.assertEqual(run.returncode, 0, run.stderr)
        return shlex.split(run.stdout.split("[dry-run]")[-1])

    def test_default_and_example_match_phase7(self):
        for config in (self.config, ROOT / "model-config.env.example"):
            cmd = self.launch(MODEL_CONFIG=str(config))
            self.assertIn(TREE, cmd)
            for flag in ("MTP=1", "MTP_NODES=3", "MTP_DEPTH=3", "MTP_VOCAB=65536", "GRAPHS=1",
                         "SHORTLIST=1", "GPU_TOPK=1", "DECODE_OVERLAP=1", "SPARSE_W2=0",
                         "MX8_GDP=0", "MX8_TRUNK=0", "MX8_HEAD=0"):
                self.assertIn("TF_NEMOCHONK_" + flag, cmd)
            for option, expected in (("--parallel", "1"), ("--temperature", "1.0"), ("--top-p", "1.0"),
                                     ("--top-k", "20"), ("--prompt-cache-gib", "16"),
                                     ("--reasoning-effort", "high")):
                self.assertEqual(cmd[cmd.index(option) + 1], expected)
            self.assertIn("--thinking", cmd)
        self.assertFalse(self.config.exists())

    def test_config_precedence_and_legacy_images(self):
        original = "TOP_K=0\nPROMPT_CACHE_GIB=8\n"
        self.config.write_text(original)
        cmd = self.launch()
        self.assertIn(TREE, cmd)
        self.assertEqual(cmd[cmd.index("--top-k") + 1], "0")
        cmd = self.launch(TOP_K="20", IMAGE=TREE)
        self.assertIn(TREE, cmd)
        self.assertEqual(cmd[cmd.index("--top-k") + 1], "20")
        self.assertEqual(cmd[cmd.index("--prompt-cache-gib") + 1], "8")
        self.assertEqual(self.config.read_text(), original)
        self.assertIn("custom:v1", self.launch(IMAGE="custom:v1"))
        self.assertIn("custom:v1-gb10-p4-v1", self.launch(IMAGE="custom:v1", GB10_PROFILE=PROFILE))
        self.assertIn(BASE, self.launch(GB10_PROFILE="stock", IMAGE=TREE))

    def test_stock_fallback_and_invalid_profile(self):
        for env in (dict(GB10_PROFILE="stock"), dict(PARALLEL="2"), dict(DRAFTS="0"),
                    dict(DRAFTS="dflash2"), dict(TF_SM="120"), dict(TF_REF="custom"),
                    dict(TF_NEMOCHONK_MTP="0"), dict(TF_NEMOCHONK_SHORTLIST="0")):
            with self.subTest(env=env):
                cmd = self.launch(**env)
                self.assertNotIn("-gb10-p4-v1", " ".join(cmd))
                self.assertNotIn("TF_NEMOCHONK_GPU_TOPK=1", cmd)
                self.assertEqual(cmd[cmd.index("--top-k") + 1], "0")
        self.assertIn("--no-drafts", self.launch(DRAFTS="0"))
        self.assertIn("--drafter", self.launch(DRAFTS="dflash2"))
        for args in (("--parallel", "2"), ("--parallel=4",), ("--no-drafts",), ("--drafter", "/model")):
            self.assertIn(BASE, self.launch(*args))
        self.assertIn(TREE, self.launch("--parallel", "1"))
        self.assertNotEqual(self.invoke("./start.sh", GB10_PROFILE="unknown").returncode, 0)
        self.assertNotEqual(self.invoke("./start.sh", GB10_PROFILE=PROFILE, PARALLEL="2").returncode, 0)

    def test_prepare_requires_both_patches_and_reuses_compatible_image(self):
        docker = self.home / "docker"
        docker.write_text("""#!/usr/bin/env bash
case "$*" in
  *tf.ref*) echo dcb30798b53d3b49da5f5bf829f9460ad80c9dcc ;;
  *tf.sm*) echo 121 ;;
  *tf.gb10_phase4*) echo "$TREE_LABEL" ;;
  *tf.gb10_phase2*) echo "$OVERLAP_LABEL" ;;
  build*) echo "$@" ;;
  *) exit 1 ;;
esac
""")
        docker.chmod(0o755)
        for tree, overlap in (("1", "1"), ("1", "0"), ("0", "0")):
            run = self.invoke("./scripts/prepare.sh", "--image-only", TREE_LABEL=tree, OVERLAP_LABEL=overlap)
            self.assertEqual(run.returncode, 0, run.stderr)
            if tree == overlap == "1":
                self.assertIn("already built", run.stdout)
                self.assertNotIn("--build-arg", run.stdout)
            else:
                self.assertIn("--build-arg GB10_TREE_MTP=1", run.stdout)
                self.assertIn("-t " + TREE, run.stdout)
        run = self.invoke("./scripts/prepare.sh", "--image-only", GB10_PROFILE="stock", TREE_LABEL="")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("already built", run.stdout)
