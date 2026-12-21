#!/usr/bin/env python3
"""Create and safely extract compressed offline model/image bundles."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parent.parent
EXCLUDED_PARTS = {".no_exist", ".locks", "__pycache__", ".DS_Store"}


def repo_dir(cache: Path, repo_id: str) -> Path:
    return cache / "hub" / f"models--{repo_id.replace('/', '--')}"


def resolve_revision(repo: Path, revision: str) -> str:
    if revision:
        return revision
    ref = repo / "refs/main"
    if ref.is_file():
        value = ref.read_text(encoding="utf-8").strip()
        if value:
            return value
    return "main"


def validate_snapshot(snapshot: Path, kind: str) -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/validate_checkpoint.py"), str(snapshot), kind],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"Invalid {kind} snapshot {snapshot}: {detail}")


def archive_filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    if any(part in EXCLUDED_PARTS for part in PurePosixPath(info.name).parts):
        return None
    return info


def add_repository(bundle: tarfile.TarFile, cache: Path, repo_id: str) -> None:
    repository = repo_dir(cache, repo_id)
    if not repository.is_dir():
        raise RuntimeError(f"Hugging Face repository directory is missing: {repository}")
    for name in ("blobs", "snapshots", "refs"):
        source = repository / name
        if not source.is_dir():
            if name == "refs":
                continue
            raise RuntimeError(f"Required HF cache directory is missing: {source}")
        arcname = PurePosixPath("hf-cache/hub") / repository.name / name
        bundle.add(str(source), arcname=str(arcname), recursive=True, filter=archive_filter)


def create(args: argparse.Namespace) -> None:
    cache = Path(args.hf_cache).resolve()
    model_repo = repo_dir(cache, args.model_id)
    model_revision = resolve_revision(model_repo, args.model_revision)
    model_snapshot = model_repo / "snapshots" / model_revision
    validate_snapshot(model_snapshot, "mistral")

    drafter_revision = ""
    if args.drafts == "dflash2":
        drafter_repo = repo_dir(cache, args.drafter_id)
        drafter_revision = resolve_revision(drafter_repo, args.drafter_revision)
        validate_snapshot(drafter_repo / "snapshots" / drafter_revision, "drafter")

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="offline-bundle-") as temporary:
        temporary_path = Path(temporary)
        if args.image_archive:
            image_archive = Path(args.image_archive).resolve()
            if not image_archive.is_file():
                raise RuntimeError(f"Image archive does not exist: {image_archive}")
        else:
            if not shutil.which("docker"):
                raise RuntimeError("Docker is required to save the image, or provide --image-archive")
            image_archive = temporary_path / "image.tar"
            subprocess.run(
                ["docker", "save", "-o", str(image_archive), args.image],
                check=True,
            )

        metadata = {
            "schema": 1,
            "model_id": args.model_id,
            "model_revision": model_revision,
            "drafter_id": args.drafter_id if args.drafts == "dflash2" else "",
            "drafter_revision": drafter_revision,
            "drafts": args.drafts,
            "image": args.image,
            "tf_ref": args.tf_ref,
            "tf_sm": args.tf_sm,
        }
        metadata_path = temporary_path / "bundle.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        descriptor, temporary_output = tempfile.mkstemp(
            prefix=output.name + ".", suffix=".tmp", dir=output.parent
        )
        os.close(descriptor)
        try:
            with tarfile.open(temporary_output, "w:gz", compresslevel=9) as bundle:
                bundle.dereference = False
                bundle.add(str(metadata_path), arcname="bundle.json")
                bundle.add(str(image_archive), arcname="image.tar")
                add_repository(bundle, cache, args.model_id)
                if args.drafts == "dflash2":
                    add_repository(bundle, cache, args.drafter_id)
            os.replace(temporary_output, output)
        finally:
            if os.path.exists(temporary_output):
                os.unlink(temporary_output)
    print(f"Created offline bundle: {output} ({output.stat().st_size} bytes)")


def ensure_within(root: Path, candidate: Path) -> None:
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise RuntimeError(f"Unsafe path in offline bundle: {candidate}") from exc


def validate_member(root: Path, member: tarfile.TarInfo) -> None:
    target = (root / member.name).resolve()
    ensure_within(root, target)
    if member.issym():
        link = (target.parent / member.linkname).resolve()
        ensure_within(root, link)
    elif member.islnk():
        link = (root / member.linkname).resolve()
        ensure_within(root, link)
    elif not (member.isfile() or member.isdir()):
        raise RuntimeError(f"Unsupported file type in offline bundle: {member.name}")


def extract(args: argparse.Namespace) -> None:
    bundle_path = Path(args.bundle).resolve()
    if not bundle_path.is_file():
        raise RuntimeError(f"Offline bundle does not exist: {bundle_path}")
    destination = Path(args.destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "r:gz") as bundle:
        members = bundle.getmembers()
        for member in members:
            validate_member(destination, member)
        bundle.extractall(destination, members=members)

    metadata_path = destination / "bundle.json"
    if not metadata_path.is_file():
        raise RuntimeError("Offline bundle has no bundle.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    required = ("model_id", "model_revision", "drafts", "image", "tf_ref", "tf_sm")
    missing = [key for key in required if key not in metadata]
    if missing:
        raise RuntimeError(f"Offline bundle metadata is missing: {', '.join(missing)}")

    values = {
        "MODEL_ID": metadata["model_id"],
        "MODEL_REVISION": metadata["model_revision"],
        "DRAFTS": metadata["drafts"],
        "DRAFTER_ID": metadata.get("drafter_id", ""),
        "DRAFTER_REVISION": metadata.get("drafter_revision", ""),
        "IMAGE": metadata["image"],
        "TF_REF": metadata["tf_ref"],
        "TF_SM": metadata["tf_sm"],
        "HF_CACHE": str(destination / "hf-cache"),
    }
    env_text = "".join(f"{key}={shlex.quote(str(value))}\n" for key, value in values.items())
    (destination / "offline.env").write_text(env_text, encoding="utf-8")
    print(f"Extracted offline bundle to {destination}")
    print(f"Offline configuration: {destination / 'offline.env'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    create_parser = subparsers.add_parser("create", help="Create a compressed offline bundle")
    create_parser.add_argument("--hf-cache", required=True)
    create_parser.add_argument("--model-id", required=True)
    create_parser.add_argument("--model-revision", default="")
    create_parser.add_argument("--drafter-id", required=True)
    create_parser.add_argument("--drafter-revision", default="")
    create_parser.add_argument("--drafts", choices=["mtp", "0", "dflash2"], default="mtp")
    create_parser.add_argument("--image", required=True)
    create_parser.add_argument("--tf-ref", required=True)
    create_parser.add_argument("--tf-sm", required=True)
    create_parser.add_argument("--image-archive")
    create_parser.add_argument("--output", required=True)

    extract_parser = subparsers.add_parser("extract", help="Safely extract an offline bundle")
    extract_parser.add_argument("--bundle", required=True)
    extract_parser.add_argument("--destination", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.command == "create":
            create(args)
        else:
            extract(args)
    except (OSError, RuntimeError, subprocess.SubprocessError, tarfile.TarError, json.JSONDecodeError) as exc:
        print(f"Offline bundle error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
