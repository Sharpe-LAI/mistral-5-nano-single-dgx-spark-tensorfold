#!/usr/bin/env python3
"""Offline checks that do not require Docker, a GPU, or model downloads."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class RepositoryTests(unittest.TestCase):
    def test_required_files(self) -> None:
        required = [
            "Dockerfile",
            "README.md",
            "model-config.env.example",
            "start.sh",
            "stop.sh",
            "status.sh",
            "scripts/config.sh",
            "scripts/prepare.sh",
            "tools/smoke.py",
            "tools/check.py",
        ]
        for name in required:
            self.assertTrue((ROOT / name).is_file(), name)

    def test_shell_syntax(self) -> None:
        scripts = [
            "start.sh",
            "stop.sh",
            "status.sh",
            "scripts/config.sh",
            "scripts/prepare.sh",
        ]
        for name in scripts:
            with self.subTest(script=name):
                subprocess.run(["bash", "-n", str(ROOT / name)], check=True)

    def test_python_syntax(self) -> None:
        for name in ["tools/smoke.py", "tools/check.py", "tests/test_repo.py"]:
            with self.subTest(script=name):
                source = (ROOT / name).read_text(encoding="utf-8")
                compile(source, name, "exec")

    def test_safe_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            env = os.environ.copy()
            env["HOME"] = home
            env.pop("TENSORFOLD_API_KEY", None)
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    'source ./scripts/config.sh; printf "%s|%s|%s|%s|%s|%s|%s" "$MODEL_ID" "$DRAFTS" "$HOST" "$PORT" "$CONTEXT" "$PARALLEL" "$PROMPT_CACHE_GIB"',
                ],
                cwd=ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                result.stdout,
                "mistralai/NemoChonk-Nano-95B-A7B-Preview|mtp|0.0.0.0|18300|1048576|1|16",
            )

    def test_alternate_model_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "custom.env"
            config.write_text(
                "HOST=127.0.0.1\nPORT=19001\nCONTEXT=65536\nPARALLEL=2\nPROMPT_CACHE_GIB=4\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["MODEL_CONFIG"] = str(config)
            for name in ("HOST", "PORT", "CONTEXT", "PARALLEL", "PROMPT_CACHE_GIB"):
                env.pop(name, None)
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    'source ./scripts/config.sh; printf "%s|%s|%s|%s|%s" "$HOST" "$PORT" "$CONTEXT" "$PARALLEL" "$PROMPT_CACHE_GIB"',
                ],
                cwd=ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.stdout, "127.0.0.1|19001|65536|2|4")

    def test_dry_run_forwards_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            env = os.environ.copy()
            env.update(
                {
                    "HOME": home,
                    "DRY_RUN": "1",
                    "HOST": "127.0.0.1",
                    "TENSORFOLD_API_KEY": "",
                    "HF_CACHE": str(Path(home) / "hf"),
                    "KERNEL_CACHE": str(Path(home) / "kernels"),
                }
            )
            result = subprocess.run(
                [str(ROOT / "start.sh"), "--context", "65536", "--parallel", "2"],
                cwd=ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("--context 65536", result.stdout)
            self.assertIn("--parallel 2", result.stdout)
            self.assertIn("[dry-run]", result.stdout)


if __name__ == "__main__":
    unittest.main()
