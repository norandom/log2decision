"""Locate and verify runtime files in an installed wheel."""

from __future__ import annotations

import base64
import json
from pathlib import Path

if __package__:
    from .provision_manifest import Manifest, ProvisioningError, file_sha256
else:
    from provision_manifest import Manifest, ProvisioningError, file_sha256


# --- Route `wheel` ------------------------------------------------------------------------


def _normalised(name: str) -> str:
    return name.lower().replace("-", "_").replace(".", "_")


def find_dist_info(site_packages: Path, manifest: Manifest) -> Path:
    """The installed package's metadata directory; its version must be the manifest's."""
    if not site_packages.is_dir():
        raise ProvisioningError(
            f"the environment's package directory {site_packages} does not exist; make the "
            "environment first: uv sync --project tools/runtime"
        )
    wanted = _normalised(manifest.package)
    found: list[tuple[str, Path]] = []
    for candidate in sorted(site_packages.glob("*.dist-info")):
        name, _, version = candidate.name.removesuffix(".dist-info").rpartition("-")
        if _normalised(name) == wanted:
            found.append((version, candidate))
    if not found:
        raise ProvisioningError(
            f"the package {manifest.package} is not installed in {site_packages}; make the "
            "environment first: uv sync --project tools/runtime"
        )
    versions = [version for version, _ in found]
    if versions != [manifest.version]:
        raise ProvisioningError(
            f"{site_packages} holds {manifest.package} {', '.join(versions)}; "
            f"{manifest.release_text} is {manifest.package} {manifest.version}. Versions are "
            "not mixed: sync the environment of tools/runtime, which pins that release"
        )
    return found[0][1]


def installed_from(dist_info: Path) -> str | None:
    """The URL the installer recorded for a package installed from a URL, if any."""
    record = dist_info / "direct_url.json"
    if not record.is_file():
        return None
    try:
        url = json.loads(record.read_text(encoding="utf-8")).get("url")
    except ValueError as error:
        raise ProvisioningError(f"{record} cannot be read: {error}") from error
    return url if isinstance(url, str) else None


def check_origin(dist_info: Path, manifest: Manifest, accept_unrecorded: bool) -> str | None:
    url = installed_from(dist_info)
    if url is None:
        if accept_unrecorded:
            return None
        raise ProvisioningError(
            f"{dist_info} does not record where the package was installed from "
            f"(no direct_url.json), so it cannot be told to be {manifest.wheel_url}. Use the "
            "environment of tools/runtime, or pass --accept-unrecorded-origin to rely on the "
            "file hashes alone"
        )
    if url != manifest.wheel_url:
        raise ProvisioningError(
            f"the package in {dist_info.parent} was installed from {url}; "
            f"{manifest.release_text} comes from {manifest.wheel_url}"
        )
    return url


def recorded_files(dist_info: Path) -> dict[str, tuple[str, int]]:
    """`RECORD` of the installed wheel: path -> (hexadecimal SHA-256, size)."""
    record = dist_info / "RECORD"
    try:
        lines = record.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ProvisioningError(f"{record} cannot be read: {error}") from error
    entries: dict[str, tuple[str, int]] = {}
    for line in lines:
        path, _, rest = line.rpartition(",sha256=")
        digest, _, size = rest.partition(",")
        if not path or not size.isdigit():
            continue
        padded = digest + "=" * (-len(digest) % 4)
        entries[path.replace("\\", "/")] = (base64.urlsafe_b64decode(padded).hex(), int(size))
    return entries


def verify_source(site_packages: Path, dist_info: Path, manifest: Manifest) -> list[Path]:
    """The files to copy, after they were found to be the manifest's. Names every
    difference."""
    recorded = recorded_files(dist_info)
    source_dir = site_packages.joinpath(*manifest.directory.split("/"))
    problems: list[str] = []
    sources: list[Path] = []
    for entry in manifest.files:
        key = f"{manifest.directory}/{entry.name}"
        if key not in recorded:
            problems.append(f"the wheel's RECORD does not list {key}")
        elif recorded[key] != (entry.sha256, entry.bytes):
            problems.append(
                f"the wheel's RECORD lists {key} with {recorded[key][1]} bytes, SHA-256 "
                f"{recorded[key][0]}; the manifest has {entry.bytes} bytes, SHA-256 {entry.sha256}"
            )
        path = source_dir / entry.name
        if not path.is_file():
            problems.append(f"{path} is missing")
            continue
        size = path.stat().st_size
        if size != entry.bytes:
            problems.append(f"{path} has {size} bytes, the manifest has {entry.bytes}")
            continue
        found = file_sha256(path)
        if found != entry.sha256:
            problems.append(f"{path} has SHA-256 {found}, the manifest has {entry.sha256}")
            continue
        sources.append(path)
    if problems:
        raise ProvisioningError(
            f"the package in {site_packages} is not {manifest.release_text} as the manifest "
            "describes it; nothing was copied: " + "; ".join(problems)
        )
    return sources
