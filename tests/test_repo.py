#!/usr/bin/env python3
"""Offline checks that do not require Docker, a GPU, or model downloads."""
from __future__ import annotations

import os
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from unittest import mock
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]


def load_benchmark_module():
    spec = importlib.util.spec_from_file_location("benchmark_under_test", ROOT / "tools/benchmark.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load benchmark module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_benchmark_args(module, *argv):
    with mock.patch.object(sys, "argv", ["benchmark.py", *argv]):
        return module.parse_args()


def path_without_docker() -> str:
    """Return the current PATH with any directory containing a docker binary removed."""
    parts = []
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if not directory:
            continue
        if (Path(directory) / "docker").exists():
            continue
        parts.append(directory)
    return os.pathsep.join(parts)


def make_complete_model_cache(root: Path, revision: str) -> Path:
    """Create a minimal but valid Hugging Face cache layout under ``root``."""
    cache = root / "hf"
    repository = cache / "hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview"
    snapshot = repository / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (repository / "blobs").mkdir()
    (repository / "blobs" / "dummy.blob").write_bytes(b"blob")
    (snapshot / "params.json").write_text("{}", encoding="utf-8")
    (snapshot / "tekken.json").write_text("{}", encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"weights")
    (snapshot / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"tensor": "model.safetensors"}}), encoding="utf-8"
    )
    return cache


class RepositoryTests(unittest.TestCase):
    def test_required_files(self) -> None:
        required = [
            "CHANGELOG.md",
            "Dockerfile",
            "README.md",
            "model-config.env.example",
            "start.sh",
            "stop.sh",
            "status.sh",
            "uninstall.sh",
            "scripts/config.sh",
            "scripts/prepare.sh",
            "scripts/prepare-offline.sh",
            "scripts/offline_bundle.py",
            "scripts/hf_download.py",
            "scripts/use-offline.sh",
            "scripts/validate_checkpoint.py",
            "scripts/check_memory.py",
            "tools/smoke.py",
            "tools/check.py",
            "tools/benchmark.py",
        ]
        for name in required:
            self.assertTrue((ROOT / name).is_file(), name)

    def test_shell_syntax(self) -> None:
        scripts = [
            "start.sh",
            "stop.sh",
            "status.sh",
            "uninstall.sh",
            "scripts/config.sh",
            "scripts/prepare.sh",
            "scripts/prepare-offline.sh",
            "scripts/use-offline.sh",
        ]
        for name in scripts:
            with self.subTest(script=name):
                subprocess.run(["bash", "-n", str(ROOT / name)], check=True)

    def test_python_syntax(self) -> None:
        for name in [
            "tools/smoke.py",
            "tools/check.py",
            "tools/benchmark.py",
            "scripts/offline_bundle.py",
            "scripts/hf_download.py",
            "scripts/validate_checkpoint.py",
            "scripts/check_memory.py",
            "tests/test_repo.py",
        ]:
            with self.subTest(script=name):
                source = (ROOT / name).read_text(encoding="utf-8")
                compile(source, name, "exec")

    def test_safe_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            env = os.environ.copy()
            env["HOME"] = home
            env.pop("TENSORFOLD_API_KEY", None)
            env.pop("HF_HUB_OFFLINE", None)
            env.pop("CYBER", None)
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    'source ./scripts/config.sh; printf "%s|%s|%s|%s|%s|%s|%s|%s" "$MODEL_ID" "$DRAFTS" "$HOST" "$PORT" "$CONTEXT" "$PARALLEL" "$PROMPT_CACHE_GIB" "$HF_HUB_OFFLINE"',
                ],
                cwd=ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                result.stdout,
                "mistralai/NemoChonk-Nano-95B-A7B-Preview|mtp|0.0.0.0|18300|1048576|1|16|0",
            )

    def test_cyber_checkpoint_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "model-config.env"
            config.write_text(
                "MODEL_ID=mistralai/NemoChonk-Nano-95B-A7B-Preview\n"
                "MODEL_REVISION=734979ee6f2e51b194a223139ce58b00f7a6dde2\n"
                "CYBER=1\n"
                "HOST=127.0.0.1\n"
                "DRY_RUN=1\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            env.update({"HOME": tmp, "MODEL_CONFIG": str(config)})
            for name in ("MODEL_ID", "MODEL_REVISION", "CYBER"):
                env.pop(name, None)
            result = subprocess.run(
                ["./start.sh"], cwd=ROOT, env=env, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("sharpe-nl/NemoChonk-Nano-95B-A7B-Preview-Cyber", result.stdout)
            self.assertIn("models--sharpe-nl--NemoChonk-Nano-95B-A7B-Preview-Cyber", result.stdout)
            self.assertIn("(main)", result.stdout)

    def test_cyber_environment_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "model-config.env"
            config.write_text(
                "MODEL_ID=mistralai/NemoChonk-Nano-95B-A7B-Preview\n"
                "MODEL_REVISION=734979ee6f2e51b194a223139ce58b00f7a6dde2\n"
                "HOST=127.0.0.1\n"
                "DRY_RUN=1\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            env.update({"HOME": tmp, "MODEL_CONFIG": str(config), "CYBER": "1"})
            for name in ("MODEL_ID", "MODEL_REVISION"):
                env.pop(name, None)
            result = subprocess.run(
                ["./start.sh"], cwd=ROOT, env=env, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("sharpe-nl/NemoChonk-Nano-95B-A7B-Preview-Cyber", result.stdout)
            self.assertIn("(main)", result.stdout)

    def test_hf_token_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = os.environ.copy()
            for name in (
                "HF_TOKEN",
                "HUGGING_FACE_HUB_TOKEN",
                "HUGGINGFACE_HUB_TOKEN",
                "HF_TOKEN_PATH",
                "HF_HOME",
                "HF_KEY_WARNING_SHOWN",
                "MODEL_CONFIG",
            ):
                env.pop(name, None)
            env["HOME"] = tmp
            env["HF_CACHE"] = str(Path(tmp) / "hf")
            command = ["bash", "-c", "source ./scripts/config.sh; warn_if_no_hf_token"]
            missing = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(missing.returncode, 0, missing.stderr)
            self.assertIn("No Hugging Face token detected", missing.stderr)

            token = Path(env["HF_CACHE"]) / "token"
            token.parent.mkdir(parents=True, exist_ok=True)
            token.write_text("dummy-token", encoding="utf-8")
            present = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(present.returncode, 0, present.stderr)
            self.assertNotIn("No Hugging Face token detected", present.stderr)

    def test_checkpoint_validator_detects_missing_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "params.json").write_text("{}", encoding="utf-8")
            (root / "tekken.json").write_text("{}", encoding="utf-8")
            shards = [f"consolidated-{index:05d}-of-00004.safetensors" for index in range(1, 5)]
            for shard in shards:
                (root / shard).write_bytes(b"weights")
            index = {
                "weight_map": {
                    f"tensor_{index}": shard for index, shard in enumerate(shards)
                }
            }
            (root / "consolidated.safetensors.index.json").write_text(
                json.dumps(index), encoding="utf-8"
            )
            command = [sys.executable, str(ROOT / "scripts/validate_checkpoint.py"), str(root), "mistral"]
            complete = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(complete.returncode, 0, complete.stderr)

            (root / shards[0]).unlink()
            missing = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("missing file", missing.stderr)
            self.assertIn(shards[0], missing.stderr)

            (root / shards[0]).write_bytes(b"")
            empty = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(empty.returncode, 0)
            self.assertIn("empty file", empty.stderr)

    def test_offline_bundle_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            revision = "734979ee6f2e51b194a223139ce58b00f7a6dde2"
            cache = root / "hf"
            repository = cache / "hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview"
            snapshot = repository / "snapshots" / revision
            snapshot.mkdir(parents=True)
            (repository / "blobs").mkdir()
            (repository / "blobs" / "dummy.blob").write_bytes(b"blob")
            (snapshot / "params.json").write_text("{}", encoding="utf-8")
            (snapshot / "tekken.json").write_text("{}", encoding="utf-8")
            (snapshot / "model.safetensors").write_bytes(b"weights")
            (snapshot / "consolidated.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"tensor": "model.safetensors"}}), encoding="utf-8"
            )
            image_archive = root / "image.tar"
            image_archive.write_bytes(b"fake image archive")
            bundle = root / "offline.tar.gz"
            created = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/offline_bundle.py"),
                    "create",
                    "--hf-cache",
                    str(cache),
                    "--model-id",
                    "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                    "--model-revision",
                    revision,
                    "--drafter-id",
                    "TensorFold/NemoChonk-Nano-95B-A7B-DFlash2",
                    "--drafter-revision",
                    "58774b4a72a121a0ed1dfdb33de1504649b11a3f",
                    "--drafts",
                    "mtp",
                    "--image",
                    "test-image:latest",
                    "--tf-ref",
                    "dcb30798b53d3b49da5f5bf829f9460ad80c9dcc",
                    "--tf-sm",
                    "121",
                    "--image-archive",
                    str(image_archive),
                    "--output",
                    str(bundle),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(created.returncode, 0, created.stderr)
            self.assertEqual(bundle.read_bytes()[:2], b"\x1f\x8b")
            with tarfile.open(bundle, "r:gz") as archive:
                names = archive.getnames()
            self.assertIn("bundle.json", names)
            self.assertIn("image.tar", names)
            self.assertTrue(any(name.endswith("/params.json") for name in names))

            bin_dir = root / "bin"
            bin_dir.mkdir()
            fake_docker = bin_dir / "docker"
            fake_docker.write_text(
                '''#!/usr/bin/env python3
import os
from pathlib import Path
import sys
args = sys.argv[1:]
marker = Path(os.environ["FAKE_DOCKER_MARKER"])
if args[:2] == ["image", "inspect"]:
    if not marker.exists():
        raise SystemExit(1)
    fmt = args[args.index("-f") + 1]
    if "tf.ref" in fmt:
        print("dcb30798b53d3b49da5f5bf829f9460ad80c9dcc")
    elif "tf.sm" in fmt:
        print("121")
    raise SystemExit(0)
if args and args[0] == "load":
    archive = Path(args[args.index("-i") + 1])
    if not archive.is_file():
        raise SystemExit(1)
    marker.write_text("loaded", encoding="utf-8")
    raise SystemExit(0)
raise SystemExit(1)
''',
                encoding="utf-8",
            )
            fake_docker.chmod(0o755)
            env = os.environ.copy()
            env.update(
                {
                    "PATH": str(bin_dir) + os.pathsep + env["PATH"],
                    "FAKE_DOCKER_MARKER": str(root / "docker-loaded"),
                }
            )
            work_dir = root / "work"
            result = subprocess.run(
                [
                    str(ROOT / "scripts/use-offline.sh"),
                    "--bundle",
                    str(bundle),
                    "--work-dir",
                    str(work_dir),
                    "--prepare-only",
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Offline model and image are ready", result.stdout)
            self.assertTrue((work_dir / "offline.env").is_file())
            self.assertTrue((root / "docker-loaded").exists())

    def test_offline_bundle_preserves_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            revision = "734979ee6f2e51b194a223139ce58b00f7a6dde2"
            cache = root / "hf"
            repository = cache / "hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview"
            blobs = repository / "blobs"
            blobs.mkdir(parents=True)
            snapshot = repository / "snapshots" / revision
            snapshot.mkdir(parents=True)
            (blobs / "oid-params").write_text("{}", encoding="utf-8")
            (blobs / "oid-tekken").write_text("{}", encoding="utf-8")
            (blobs / "oid-weights").write_bytes(b"weights")
            (blobs / "oid-index").write_text(
                json.dumps({"weight_map": {"tensor": "model.safetensors"}}), encoding="utf-8"
            )
            os.symlink("../../blobs/oid-params", snapshot / "params.json")
            os.symlink("../../blobs/oid-tekken", snapshot / "tekken.json")
            os.symlink("../../blobs/oid-weights", snapshot / "model.safetensors")
            os.symlink("../../blobs/oid-index", snapshot / "consolidated.safetensors.index.json")
            image_archive = root / "image.tar"
            image_archive.write_bytes(b"fake image archive")
            bundle = root / "offline.tar.gz"
            created = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/offline_bundle.py"),
                    "create",
                    "--hf-cache",
                    str(cache),
                    "--model-id",
                    "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                    "--model-revision",
                    revision,
                    "--drafter-id",
                    "TensorFold/NemoChonk-Nano-95B-A7B-DFlash2",
                    "--drafter-revision",
                    "58774b4a72a121a0ed1dfdb33de1504649b11a3f",
                    "--drafts",
                    "mtp",
                    "--image",
                    "test-image:latest",
                    "--tf-ref",
                    "dcb30798b53d3b49da5f5bf829f9460ad80c9dcc",
                    "--tf-sm",
                    "121",
                    "--image-archive",
                    str(image_archive),
                    "--output",
                    str(bundle),
                    "--quiet",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(created.returncode, 0, created.stderr)
            with tarfile.open(bundle, "r:gz") as archive:
                members = {member.name: member for member in archive.getmembers()}
            prefix = (
                "hf-cache/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/"
                + revision
                + "/"
            )
            self.assertIn(prefix + "params.json", members)
            params_member = members[prefix + "params.json"]
            self.assertTrue(params_member.issym(), "snapshot entry must stay a symlink")
            self.assertTrue(params_member.linkname.endswith("blobs/oid-params"))

            destination = root / "work"
            extracted = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/offline_bundle.py"),
                    "extract",
                    "--bundle",
                    str(bundle),
                    "--destination",
                    str(destination),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(extracted.returncode, 0, extracted.stderr)
            extracted_snapshot = (
                destination
                / "hf-cache/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots"
                / revision
            )
            self.assertTrue((extracted_snapshot / "params.json").is_symlink())
            validated = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/validate_checkpoint.py"),
                    str(extracted_snapshot),
                    "mistral",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(validated.returncode, 0, validated.stderr)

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

    def test_config_environment_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.env"
            config.write_text("CUSTOM_SETTING=from-file\n", encoding="utf-8")
            env = os.environ.copy()
            env["MODEL_CONFIG"] = str(config)
            env["CUSTOM_SETTING"] = ""
            command = [
                "bash",
                "-c",
                'source ./scripts/config.sh; printf "%s" "${CUSTOM_SETTING-unset}"',
            ]
            empty = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(empty.returncode, 0, empty.stderr)
            self.assertEqual(empty.stdout, "")
            env.pop("CUSTOM_SETTING")
            unset = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(unset.returncode, 0, unset.stderr)
            self.assertEqual(unset.stdout, "from-file")

    def test_prepare_cache_dir_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            revision = "734979ee6f2e51b194a223139ce58b00f7a6dde2"
            cache = root / "custom-cache"
            snapshot = cache / "hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots" / revision
            snapshot.mkdir(parents=True)
            (snapshot / "params.json").write_text("{}", encoding="utf-8")
            (snapshot / "tekken.json").write_text("{}", encoding="utf-8")
            (snapshot / "model.safetensors").write_bytes(b"weights")
            (snapshot / "consolidated.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"tensor": "model.safetensors"}}), encoding="utf-8"
            )
            env = os.environ.copy()
            env.update(
                {
                    "HOME": str(root / "home"),
                    "HF_CACHE": str(root / "wrong-cache"),
                    "KERNEL_CACHE": str(root / "kernels"),
                    "STATE_DIR": str(root / "state"),
                    "LOG_DIR": str(root / "logs"),
                    "MODEL_CONFIG": str(ROOT / "model-config.env"),
                    "MODEL_REVISION": revision,
                    "DRAFTS": "mtp",
                    "HF_HUB_OFFLINE": "0",
                }
            )
            result = subprocess.run(
                [str(ROOT / "scripts/prepare.sh"), "--download-only", "--cache-dir", str(cache)],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("checkpoint is complete", result.stdout)
            self.assertFalse((root / "home/.cache/huggingface").exists())

    def test_prepare_download_interrupt_message(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            revision = "734979ee6f2e51b194a223139ce58b00f7a6dde2"
            cache = root / "cache"
            snapshot = cache / "hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots" / revision
            snapshot.mkdir(parents=True)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            fake_hf = bin_dir / "hf"
            fake_hf.write_text("#!/usr/bin/env bash\nexit 130\n", encoding="utf-8")
            fake_hf.chmod(0o755)
            env = os.environ.copy()
            env.update(
                {
                    "PATH": str(bin_dir) + os.pathsep + env["PATH"],
                    "HF_CACHE": str(cache),
                    "MODEL_CONFIG": str(ROOT / "model-config.env"),
                    "MODEL_REVISION": revision,
                    "DRAFTS": "mtp",
                    "HF_HUB_OFFLINE": "0",
                    "KERNEL_CACHE": str(root / "kernels"),
                    "STATE_DIR": str(root / "state"),
                    "LOG_DIR": str(root / "logs"),
                    "MIN_FREE_GB": "1",
                }
            )
            result = subprocess.run(
                [str(ROOT / "scripts/prepare.sh"), "--download-only"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 130, result.stderr)
            self.assertIn("Download interrupted", result.stdout + result.stderr)
            self.assertNotIn("check the network", result.stdout + result.stderr)
            self.assertIn("Snapshot incomplete; resuming download", result.stdout)

    def test_uninstall_removes_only_recipe_resources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hf_cache = root / "hf-cache"
            model_repo = hf_cache / "hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview"
            other_repo = hf_cache / "hub/models--other--unrelated-model"
            model_repo.mkdir(parents=True)
            other_repo.mkdir(parents=True)
            (model_repo / "dummy").write_text("x", encoding="utf-8")
            (other_repo / "dummy").write_text("x", encoding="utf-8")
            state_dir = root / "state"
            log_dir = root / "logs"
            state_dir.mkdir()
            log_dir.mkdir()
            env = os.environ.copy()
            env.update(
                {
                    "HF_CACHE": str(hf_cache),
                    "STATE_DIR": str(state_dir),
                    "LOG_DIR": str(log_dir),
                    "MODEL_CONFIG": str(root / "nonexistent.env"),
                    "MODEL_ID": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                    "DRAFTS": "mtp",
                    "CONTAINER_NAME": "test-uninstall-nonexistent-container",
                    "IMAGE": "test-uninstall-nonexistent-image:latest",
                }
            )
            env.pop("KERNEL_CACHE", None)
            result = subprocess.run(
                [str(ROOT / "uninstall.sh"), "--yes"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(model_repo.exists(), "recipe model weights must be removed")
            self.assertTrue(other_repo.exists(), "unrelated HF cache models must be kept")
            self.assertFalse(state_dir.exists(), "state directory must be removed")
            self.assertFalse(log_dir.exists(), "log directory must be removed")

    def test_uninstall_dry_run_removes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hf_cache = root / "hf-cache"
            model_repo = hf_cache / "hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview"
            model_repo.mkdir(parents=True)
            (model_repo / "dummy").write_text("x", encoding="utf-8")
            state_dir = root / "state"
            state_dir.mkdir()
            env = os.environ.copy()
            env.update(
                {
                    "HF_CACHE": str(hf_cache),
                    "STATE_DIR": str(state_dir),
                    "LOG_DIR": str(root / "logs"),
                    "MODEL_CONFIG": str(root / "nonexistent.env"),
                    "MODEL_ID": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                    "DRAFTS": "mtp",
                    "CONTAINER_NAME": "test-uninstall-nonexistent-container",
                    "IMAGE": "test-uninstall-nonexistent-image:latest",
                }
            )
            env.pop("KERNEL_CACHE", None)
            result = subprocess.run(
                [str(ROOT / "uninstall.sh"), "--dry-run"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Dry run", result.stdout)
            self.assertTrue(model_repo.exists(), "dry run must not remove weights")
            self.assertTrue(state_dir.exists(), "dry run must not remove state")

    def test_check_memory_report_marks_and_recommendation(self) -> None:
        # With a 100 GB target the 1M and 512K contexts must not fit, while the
        # 256K context is the largest that does; it should be recommended.
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/check_memory.py"), "--target-gb", "100", "--no-prompt"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("✗ 1M ctx", result.stdout)
        self.assertIn("✗ 512K ctx", result.stdout)
        self.assertIn("✓ 256K ctx", result.stdout)
        self.assertIn("Recommended: 256K context", result.stdout)

    def test_check_memory_tests_parallel_levels(self) -> None:
        # The default report must sweep concurrency x1..x4, not just x1.
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/check_memory.py"), "--no-prompt"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for level in ("x1", "x2", "x3", "x4"):
            self.assertIn(level, result.stdout, f"missing concurrency {level}")
        # At 128 GB the largest context that fits is 1M at the lowest concurrency.
        self.assertIn("Recommended: 1M context, x1", result.stdout)

    def test_check_memory_recommendation_prefers_low_concurrency(self) -> None:
        # At a target where several concurrency levels fit the same context, the
        # recommendation must pick the lowest concurrency (memory-efficient default).
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/check_memory.py"), "--target-gb", "97", "--no-prompt"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        # 96.5 GB fits at x1/256K, x2/128K, and x4/64K; the largest fitting context
        # is 256K, which only fits at x1, so the recommendation must be x1.
        self.assertIn("Recommended: 256K context, x1", result.stdout)

    def test_check_memory_sweeps_prompt_cache(self) -> None:
        # The report must vary the prompt-cache budget (8 and 32 GiB) at a fixed
        # context/concurrency, and the 32 GiB cache must not fit at the 1M context.
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/check_memory.py"), "--no-prompt"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("1M ctx, x1, 8 GiB cache", result.stdout)
        self.assertIn("✗ 1M ctx, x1, 32 GiB cache", result.stdout)
        self.assertIn("✓ 256K ctx, x1, 32 GiB cache", result.stdout)
        # The cache sweep must not change the recommendation away from the default.
        self.assertIn("Recommended: 1M context, x1, 16 GiB cache", result.stdout)

    def test_check_memory_existing_config_per_setting_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "model-config.env"
            config_path.write_text(
                "# my config\nCONTEXT=262144\nPARALLEL=1\nPROMPT_CACHE_GIB=16\nDRAFTS=mtp\nOTHER=keep\n",
                encoding="utf-8",
            )
            # Only CONTEXT differs from the recommendation; declining leaves it be.
            declined = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/check_memory.py"),
                    "--config-path",
                    str(config_path),
                ],
                cwd=ROOT,
                input="n\n",
                capture_output=True,
                text=True,
            )
            self.assertEqual(declined.returncode, 0, declined.stderr)
            self.assertIn("Replace CONTEXT=262144 with CONTEXT=1048576?", declined.stdout)
            self.assertIn("No changes were written.", declined.stdout)
            self.assertIn("CONTEXT=262144", config_path.read_text(encoding="utf-8"))

            # Accepting updates only CONTEXT and preserves comments/other settings.
            accepted = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/check_memory.py"),
                    "--config-path",
                    str(config_path),
                ],
                cwd=ROOT,
                input="y\n",
                capture_output=True,
                text=True,
            )
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            self.assertIn("Updated", accepted.stdout)
            content = config_path.read_text(encoding="utf-8")
            self.assertIn("CONTEXT=1048576", content)
            self.assertIn("OTHER=keep", content)
            self.assertIn("# my config", content)

    def test_check_memory_existing_config_write_merges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "model-config.env"
            config_path.write_text("# keep\nCONTEXT=262144\nPARALLEL=2\n", encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/check_memory.py"),
                    "--config-path",
                    str(config_path),
                    "--write",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            content = config_path.read_text(encoding="utf-8")
            self.assertIn("CONTEXT=1048576", content)
            self.assertIn("PARALLEL=1", content)
            self.assertIn("PROMPT_CACHE_GIB=16", content)
            self.assertIn("DRAFTS=mtp", content)
            self.assertIn("# keep", content)

    def test_check_memory_json_output(self) -> None:
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/check_memory.py"), "--json", "--no-prompt"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["target_gb"], 128.0)
        self.assertTrue(data["results"])
        first = data["results"][0]
        for key in ("context", "parallel", "prompt_cache_gib", "drafts", "estimate", "fits", "headroom_gb"):
            self.assertIn(key, first)
        self.assertIn("total_gb", first["estimate"])

    def test_check_memory_writes_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "model-config.env"
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/check_memory.py"),
                    "--config-path",
                    str(config_path),
                    "--write",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(config_path.is_file())
            content = config_path.read_text(encoding="utf-8")
            self.assertIn("CONTEXT=", content)
            self.assertIn("PARALLEL=1", content)
            self.assertIn("PROMPT_CACHE_GIB=", content)
            self.assertIn("DRAFTS=mtp", content)

    def test_check_memory_declines_config_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "model-config.env"
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/check_memory.py"),
                    "--config-path",
                    str(config_path),
                ],
                cwd=ROOT,
                input="n\n",
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(config_path.exists(), "declining must not write the config")

    def test_prepare_offline_attempts_image_build_with_docker(self) -> None:
        # A non-Linux host (simulated with a mock uname) must still attempt the
        # image build when Docker is present, instead of refusing outright.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            revision = "734979ee6f2e51b194a223139ce58b00f7a6dde2"
            cache = make_complete_model_cache(root, revision)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            marker = root / "build-attempted"
            (bin_dir / "uname").write_text(
                '#!/usr/bin/env bash\ncase "$1" in -s) echo Darwin ;; *) echo arm64 ;; esac\n',
                encoding="utf-8",
            )
            (bin_dir / "uname").chmod(0o755)
            (bin_dir / "docker").write_text(
                '#!/usr/bin/env bash\nif [[ "$1" == "build" ]]; then touch "$MOCK_DOCKER_MARKER"; fi\nexit 1\n',
                encoding="utf-8",
            )
            (bin_dir / "docker").chmod(0o755)
            env = os.environ.copy()
            env.update(
                {
                    "PATH": str(bin_dir) + os.pathsep + env["PATH"],
                    "MODEL_CONFIG": str(root / "nonexistent.env"),
                    "MODEL_REVISION": revision,
                    "DRAFTS": "mtp",
                    "HF_HUB_OFFLINE": "0",
                    "KERNEL_CACHE": str(root / "kernels"),
                    "STATE_DIR": str(root / "state"),
                    "LOG_DIR": str(root / "logs"),
                    "MOCK_DOCKER_MARKER": str(marker),
                }
            )
            result = subprocess.run(
                [
                    str(ROOT / "scripts/prepare-offline.sh"),
                    "--cache-dir",
                    str(cache),
                    "--output",
                    str(root / "bundle.tar.gz"),
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertTrue(
                marker.exists(),
                "docker build was not attempted on a non-Linux host",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Could not build the image", result.stdout + result.stderr)

    def test_prepare_offline_requires_docker_for_image(self) -> None:
        # Without Docker the script must fail with a clear, actionable message.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            revision = "734979ee6f2e51b194a223139ce58b00f7a6dde2"
            cache = make_complete_model_cache(root, revision)
            env = os.environ.copy()
            env.update(
                {
                    "PATH": path_without_docker(),
                    "MODEL_CONFIG": str(root / "nonexistent.env"),
                    "MODEL_REVISION": revision,
                    "DRAFTS": "mtp",
                    "HF_HUB_OFFLINE": "0",
                    "KERNEL_CACHE": str(root / "kernels"),
                    "STATE_DIR": str(root / "state"),
                    "LOG_DIR": str(root / "logs"),
                }
            )
            result = subprocess.run(
                [
                    str(ROOT / "scripts/prepare-offline.sh"),
                    "--cache-dir",
                    str(cache),
                    "--output",
                    str(root / "bundle.tar.gz"),
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Docker is required to build the image", result.stdout + result.stderr)

    def test_hf_download_standard_library(self) -> None:
        files = {
            "params.json": b"{}",
            "tekken.json": b"{}",
            "consolidated.safetensors.index.json": json.dumps(
                {"weight_map": {"tensor": "model.safetensors"}}
            ).encode(),
            "model.safetensors": b"weights",
        }

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                path = urlparse(self.path).path
                if path.startswith("/api/models/"):
                    items = []
                    for name, content in files.items():
                        item = {"path": name, "type": "file", "size": len(content)}
                        if name == "model.safetensors":
                            item["lfs"] = {"oid": "model-blob"}
                        items.append(item)
                    body = json.dumps(items).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                name = path.rsplit("/", 1)[-1]
                if name not in files:
                    self.send_error(404)
                    return
                content = files[name]
                start = 0
                range_header = self.headers.get("Range")
                if range_header and range_header.startswith("bytes="):
                    start = int(range_header[6:].split("-")[0])
                body = content[start:]
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cache = Path(tmp) / "cache"
                env = os.environ.copy()
                env["HF_HUB_OFFLINE"] = "0"
                env["HOME"] = tmp
                for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_TOKEN_PATH", "HF_HOME"):
                    env.pop(name, None)
                command = [
                    sys.executable,
                    str(ROOT / "scripts/hf_download.py"),
                    "--repo-id",
                    "test-org/test-model",
                    "--revision",
                    "rev",
                    "--cache-dir",
                    str(cache),
                    "--endpoint",
                    f"http://127.0.0.1:{server.server_port}",
                ]
                result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                snapshot = cache / "hub/models--test-org--test-model/snapshots/rev"
                checked = subprocess.run(
                    [sys.executable, str(ROOT / "scripts/validate_checkpoint.py"), str(snapshot), "mistral"],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(checked.returncode, 0, checked.stderr)

                blob = cache / "hub/models--test-org--test-model/blobs/model-blob"
                snapshot_file = snapshot / "model.safetensors"
                snapshot_file.unlink()
                blob.unlink()
                partial = blob.with_name(blob.name + ".part")
                partial.write_bytes(b"we")
                resumed = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
                self.assertEqual(resumed.returncode, 0, resumed.stderr)
                self.assertEqual(snapshot_file.read_bytes(), b"weights")
                self.assertFalse(partial.exists())
        finally:
            server.shutdown()
            server.server_close()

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

    def test_benchmark_launcher_key_sources(self) -> None:
        module = load_benchmark_module()
        local = "http://localhost:18300"
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"HOME": tmp}, clear=True):
            root = module.ROOT = Path(tmp)
            self.assertIsNone(module.local_api_key(local))
            self.assertFalse((root / ".local").exists())
            (root / ".env").write_text("STATE_DIR=state\n")
            (root / "state").mkdir()
            (root / "state/api_key").write_text("state-key\n")
            self.assertEqual(module.local_api_key(local), "state-key")
            (root / "model-config.env").write_text("API_KEY_FILE=custom.key\nexport PARALLEL='3' # test\n")
            (root / "custom.key").write_text("custom-key\nignored\n")
            self.assertEqual(module.local_api_key("http://[::1]:18300"), "custom-key")
            self.assertEqual(module.config_parallel(), 3)
            os.environ["MODEL_CONFIG"] = "custom.env"
            (root / "custom.env").write_text('export TENSORFOLD_API_KEY="key#1" # comment\n')
            self.assertEqual(module.local_api_key(local), "key#1")
            for url in ("https://remote.example", "http://localhost.example", "http://localhost@remote.example"):
                self.assertIsNone(module.local_api_key(url))
            os.environ.update(TENSORFOLD_API_KEY="", API_KEY_FILE=str(root / "custom.key"))
            self.assertEqual(module.local_api_key(local), "custom-key")
            os.environ["HOST"] = "127.0.0.1"
            self.assertIsNone(module.local_api_key(local))

    def test_benchmark_automatic_auth_and_overrides(self) -> None:
        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                received.append(self.headers.get("Authorization"))
                if self.path.startswith("/reject/"):
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(self.headers["Authorization"].encode())
                    return
                if self.path.startswith("/redirect/"):
                    self.send_response(302)
                    self.send_header("Location", "/next")
                    self.end_headers()
                    return
                self.reply()

            def do_GET(self):
                received.append(self.headers.get("Authorization"))
                self.reply()

            def reply(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"usage":{"completion_tokens":1,"prompt_tokens":4}}')

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".local/state/nemochonk-nano-tf/api_key"
            path.parent.mkdir(parents=True)
            path.write_text("generated-test-key\n")
            env = {"HOME": tmp, "MODEL_CONFIG": str(Path(tmp) / "missing.env")}
            command = [sys.executable, str(ROOT / "tools/benchmark.py"), "--url", url,
                       "--skip-parallel-check", "--mtp", "on", "--concurrency", "1",
                       "--contexts", "4", "--workloads", "prose", "--runs", "1"]

            def check(expected, *extra, status=0):
                received.clear()
                result = subprocess.run(command + list(extra), env=env, capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertEqual(received, expected)
                for token in ("generated-test-key", "env-test-key", "cli-test-key"):
                    self.assertNotIn(token, result.stdout + result.stderr)

            check(["Bearer generated-test-key"] * 2 + [None, None], "--vllm-url", url)
            check(["Bearer generated-test-key", None], "--url", url + "/redirect", "--skip-prefill")
            check(["Bearer generated-test-key"], "--url", url + "/reject", status=1)
            env["TENSORFOLD_API_KEY"] = "env-test-key"
            check(["Bearer env-test-key"] * 2)
            check(["Bearer cli-test-key"] * 2, "--api-key", "cli-test-key")
            check([None, None], "--api-key", "")

    def test_benchmark_markdown_format(self) -> None:
        module = load_benchmark_module()
        args = SimpleNamespace(
            label="Mistral 5 Nano",
            no_thinking=False,
            temperature=1.0,
            top_k=20,
        )
        report = module.render_markdown(
            args,
            {
                "prose": [(1, (44.7, 44.7, 243.0))],
                "python": [(1, (30.0, 30.0, 300.0))],
            },
            [(4096, (1944.0, 2.42, 4120))],
        )
        self.assertIn("## Decode (Mistral 5 Nano, Prose · temp 1 · thinking on · top_k 20)", report)
        self.assertIn("## Decode (Mistral 5 Nano, Python · temp 1 · thinking on · top_k 20)", report)
        self.assertIn("| ×1 | 44.7 | 44.7 | 243 ms |", report)
        self.assertIn("| ×1 | 30.0 | 30.0 | 300 ms |", report)
        self.assertIn("| 4K | 1,944.0 | 2.42 s | 4,120 |", report)
        prefill_only = module.render_markdown(args, [], [(4096, (1944.0, 2.42, 4120))])
        self.assertNotIn("## Decode", prefill_only)

    def test_benchmark_defaults_and_explicit_contexts(self) -> None:
        module = load_benchmark_module()
        args = parse_benchmark_args(module)
        self.assertEqual(args.workloads, ["prose", "python"])
        self.assertEqual(args.contexts, [4096, 8192, 16384, 32768, 65536, 131072])
        self.assertNotIn(262144, args.contexts)
        self.assertEqual(args.runs, 3)
        self.assertEqual(args.prefill_runs, 1)

        explicit = parse_benchmark_args(module, "--contexts", "262144")
        self.assertEqual(explicit.contexts, [262144])
        workloads = parse_benchmark_args(module, "--workloads", "python", "prose")
        self.assertEqual(workloads.workloads, ["python", "prose"])
        python_prompt = module.workload_prompt("python", 1)
        self.assertIn("TTL cache", python_prompt)
        self.assertIn("unittest/pytest", python_prompt)
        self.assertGreater(len(python_prompt), 500)

    def test_benchmark_prefill_uses_prefill_runs(self) -> None:
        module = load_benchmark_module()
        args = SimpleNamespace(
            prefill_runs=2,
            runs=3,
            timeout=1,
            no_thinking=False,
            reasoning_effort="high",
            temperature=1.0,
            top_p=1.0,
            top_k=20,
        )
        target = module.Target("tensorfold", "on", "http://localhost", "model", None)
        calls = []

        def fake_stream(*_args, **_kwargs):
            calls.append(1)
            return module.Result(1, 4, 1.0, 1.0, "OK")

        module.stream_chat = fake_stream
        module.prefill_level(args, 4, target)
        self.assertEqual(len(calls), 2)

    def test_benchmark_prefill_once_per_target(self) -> None:
        module = load_benchmark_module()
        args = parse_benchmark_args(
            module,
            "--concurrency",
            "1",
            "--contexts",
            "4096",
            "--mtp",
            "on",
            "--skip-parallel-check",
        )
        args.vllm_url = None
        args.vllm_no_mtp_url = None
        module.parse_args = lambda: args
        module.check_parallel = lambda _args: None
        module.decode_level = mock.Mock(return_value=(1.0, 1.0, 1.0))
        module.prefill_level = mock.Mock(return_value=(1.0, 1.0, 4))
        module.render_markdown = mock.Mock(return_value="report")
        with mock.patch("builtins.print"):
            self.assertEqual(module.main(), 0)
        self.assertEqual(module.decode_level.call_count, 2)
        self.assertEqual(module.prefill_level.call_count, 1)
        self.assertEqual(
            [call.args[3] for call in module.decode_level.call_args_list],
            ["prose", "python"],
        )

    def test_benchmark_parallel_and_mtp_checks(self) -> None:
        module = load_benchmark_module()
        parallel_args = SimpleNamespace(
            concurrency=[1, 2, 3, 4],
            container="test-container",
            skip_parallel_check=False,
            allow_larger_parallel=False,
        )
        module.docker_parallel = lambda _container: 1
        with self.assertRaises(RuntimeError):
            module.check_parallel(parallel_args)
        module.docker_parallel = lambda _container: 4
        module.check_parallel(parallel_args)
        module.docker_parallel = lambda _container: 8
        parallel_args.allow_larger_parallel = True
        module.check_parallel(parallel_args)

        payload_args = SimpleNamespace(
            model="nemochonk-nano-95b",
            no_thinking=False,
            reasoning_effort="high",
            temperature=1.0,
            top_p=1.0,
            top_k=20,
        )
        tensor_target = module.Target("tensorfold", "off", "http://localhost", "model", None)
        tensor_payload = module.payload_for(payload_args, [], 16, tensor_target)
        self.assertFalse(tensor_payload["draft"])
        tensor_target.mode = "on"
        tensor_payload = module.payload_for(payload_args, [], 16, tensor_target)
        self.assertTrue(tensor_payload["draft"])
        vllm_target = module.Target("vllm", "on", "http://localhost", "model", None)
        vllm_payload = module.payload_for(payload_args, [], 16, vllm_target)
        self.assertNotIn("draft", vllm_payload)
        self.assertNotIn("chat_template_kwargs", vllm_payload)


if __name__ == "__main__":
    unittest.main()
