"""Place verified runtime files and record their installation."""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from typing import Callable

if __package__:
    from .provision_manifest import (
        Manifest, ManifestFile, ProvisioningError, RECEIPT_FILE, RECEIPT_FORMAT, REPO_ROOT,
        file_sha256,
    )
else:
    from provision_manifest import (
        Manifest, ManifestFile, ProvisioningError, RECEIPT_FILE, RECEIPT_FORMAT, REPO_ROOT,
        file_sha256,
    )


# --- Both routes --------------------------------------------------------------------------


def refuse_unusable_target(
    target: Path,
    manifest: Manifest,
    *,
    source_file: Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> None:
    resolved = target.resolve()
    if resolved == Path(resolved.anchor):
        raise ProvisioningError(f"the target {target} is a drive root")
    # The directory the package or ZIP lies in (a download folder, say) is not a runtime
    # directory: the files would be placed among whatever else is there.
    if source_file is not None and resolved == source_file.resolve().parent:
        raise ProvisioningError(
            f"the target {target} is the directory that holds {source_file.name}; choose a "
            "directory of its own for the runtime files"
        )
    # Inside the repository only `runtime/ryzenai/` is for these files (it is ignored by
    # git); anywhere else they would lie in the tracked tree.
    root = repo_root.resolve()
    allowed = root / "runtime" / "ryzenai"
    if (resolved == root or root in resolved.parents) and resolved != allowed:
        raise ProvisioningError(
            f"the target {target} lies inside the repository {root}; there the runtime files "
            f"belong in {allowed} only"
        )
    if target.exists() and not target.is_dir():
        raise ProvisioningError(f"the target {target} is not a directory")
    if not target.is_dir():
        return
    named = {entry.name.lower() for entry in manifest.files}
    stray = sorted(
        path.name
        for path in target.iterdir()
        if path.suffix.lower() == ".dll" and path.name.lower() not in named
    )
    if stray:
        raise ProvisioningError(
            f"the target {target} holds DLLs that are not part of {manifest.release_text}: "
            f"{', '.join(stray)}. Files of different releases are not mixed; remove them or "
            "choose an empty directory. Nothing was copied"
        )


def previous_release(target: Path) -> str | None:
    """The release a record in the target names, if there is one."""
    try:
        data = json.loads((target / RECEIPT_FILE).read_text(encoding="utf-8"))
        return f"{data['release']} (ONNX Runtime {data['onnxruntime']})"
    except (OSError, ValueError, KeyError, TypeError):
        return None


def place_verified(
    write: Callable[[Path], None], origin: str, destination: Path, entry: ManifestFile
) -> bool:
    """Places one file unless the destination already is it. `write` fills the temporary
    file, which is hashed before it takes the final name. True when it placed the file."""
    if (
        destination.is_file()
        and destination.stat().st_size == entry.bytes
        and file_sha256(destination) == entry.sha256
    ):
        return False
    partial = destination.with_name(f".{destination.name}.partial")
    try:
        write(partial)
        found = file_sha256(partial)
        if found != entry.sha256:
            raise ProvisioningError(
                f"the copy of {origin} has SHA-256 {found}, expected {entry.sha256}"
            )
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)
    return True


def write_receipt(target: Path, manifest: Manifest, source: dict[str, object]) -> Path:
    receipt = {
        "format": RECEIPT_FORMAT,
        "release": manifest.release,
        "onnxruntime": manifest.onnxruntime,
        # The tool's check writes a record of its own kind ("check") into a directory
        # that has none; this one also says where the files came from.
        "written_by": "provisioning",
        "provisioned_utc": datetime.datetime.now(datetime.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "source": source,
        "files": [
            {
                "name": entry.name,
                "bytes": entry.bytes,
                "sha256": entry.sha256,
                "modified_unix_ns": (target / entry.name).stat().st_mtime_ns,
            }
            for entry in manifest.files
        ],
    }
    path = target / RECEIPT_FILE
    partial = path.with_name(f".{RECEIPT_FILE}.{os.getpid()}.partial")
    try:
        partial.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    return path
