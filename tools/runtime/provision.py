"""Place the AMD runtime files of `l2d` in the runtime directory, from AMD's package.

Development only. `l2d` is Rust and needs no Python; this script is the one step that
places AMD's native files where the tool loads them from (`runtime/README.md`). Which
files, of which release and from which package, is said by a tracked manifest,
`runtime/ryzenai-<release>.<source>.manifest.json`; its `source.kind` (`wheel` or
`nuget`) decides the route. The release is the one the tool is built for unless
`--release` names another; the source is `nuget` when a package is given.

Route `wheel` (AMD's wheel on its release-specific package index; needs the index):

    uv run --project tools/runtime python tools/runtime/provision.py

`uv run` first makes the environment of `tools/runtime/pyproject.toml`, which holds one
package: AMD's wheel `onnxruntime-vitisai`, pinned by its URL and by its SHA-256 in
`uv.lock`. The script imports nothing from it. It requires the installed package to be
the manifest's version, installed from the manifest's index, and its `RECORD` to list
the manifest's sizes and hashes.

Route `nuget` (AMD's NuGet package, as a file or inside the ZIP AMD publishes; needs no
index and no environment, only the file on disk):

    uv run --no-project --python 3.12 python tools/runtime/provision.py --nupkg <path of the package>
    uv run --no-project --python 3.12 python tools/runtime/provision.py --nuget-zip <path of a ZIP that holds the package>

The file is read where it is. From a ZIP the package is opened by the name the manifest
gives. The package's size is compared with the manifest's before it is read, its
SHA-256 is computed as it is read and compared with the manifest's, and its id and
version (the `.nuspec` inside) must be the manifest's. Each file is read by the name the manifest
gives for it. No name or path found in the archive is used to read or to write: a
member with a path that points elsewhere is never looked at.

Both routes then do the same:

- hash every file of the source and require the manifest's sizes and hashes, before
  anything is copied;
- refuse a target that holds a DLL the manifest does not name (a file of another
  release, or one the tool was not proven with);
- place what is missing or different, through a temporary file that is hashed before
  it takes the final name;
- write `provisioned.json` into the target: release, source and for each file its
  size, SHA-256 and modification time. The tool's fast check uses it to hash only files
  that changed since.

A refusal names what was found and what was expected, and changes nothing (exit code
1). A copy or write that fails ends with one line and exit code 2. The script uses the
standard library only and never downloads: fetching the wheel is uv's part, and the ZIP
is the user's.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import io
import json
import os
import shutil
import sys
import sysconfig
import tempfile
import tomllib
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence
from xml.etree import ElementTree

if __package__:
    from .provision_manifest import (
        DEFAULT_TARGET, MANIFEST_FORMAT, Manifest, ManifestFile, OPTIONAL_SOURCE_KEYS,
        ProvisioningError, RECEIPT_FILE, RECEIPT_FORMAT, REPO_ROOT, RESERVED_NAMES,
        SOURCE_KEYS, built_release, default_manifest, file_sha256, is_plain_file_name,
        load_manifest, manifest_of, require_kind, sha256_of_stream,
    )
    from .provision_wheel import (
        _normalised, check_origin, find_dist_info, installed_from, recorded_files,
        verify_source,
    )
    from .provision_nuget import (
        NugetSource, _nuspec_identity, _refuse_other_hash, _refuse_other_size, extract_member,
        open_nuget, verify_nuget,
    )
    from .provision_target import (
        place_verified, previous_release, refuse_unusable_target, write_receipt,
    )
else:
    from provision_manifest import (
        DEFAULT_TARGET, MANIFEST_FORMAT, Manifest, ManifestFile, OPTIONAL_SOURCE_KEYS,
        ProvisioningError, RECEIPT_FILE, RECEIPT_FORMAT, REPO_ROOT, RESERVED_NAMES,
        SOURCE_KEYS, built_release, default_manifest, file_sha256, is_plain_file_name,
        load_manifest, manifest_of, require_kind, sha256_of_stream,
    )
    from provision_wheel import (
        _normalised, check_origin, find_dist_info, installed_from, recorded_files,
        verify_source,
    )
    from provision_nuget import (
        NugetSource, _nuspec_identity, _refuse_other_hash, _refuse_other_size, extract_member,
        open_nuget, verify_nuget,
    )
    from provision_target import (
        place_verified, previous_release, refuse_unusable_target, write_receipt,
    )


def provision(
    *,
    manifest_path: Path,
    target: Path,
    site_packages: Path | None = None,
    accept_unrecorded_origin: bool = False,
    nuget_zip: Path | None = None,
    nupkg: Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> list[str]:
    """Runs the steps of the module text. Returns the lines of its report."""
    manifest = load_manifest(manifest_path)
    report = [f"release: {manifest.release_text}"]
    writers: list[tuple[Callable[[Path], None], str]]
    if nuget_zip is not None and nupkg is not None:
        raise ProvisioningError("--nupkg and --nuget-zip were both given; name one source")
    given = nuget_zip if nuget_zip is not None else nupkg
    if given is not None:
        require_kind(manifest, "nuget")
        # The target is judged before the package is opened: nothing is read for a
        # target that will be refused.
        refuse_unusable_target(target, manifest, source_file=given, repo_root=repo_root)
        nuget = open_nuget(given, manifest, in_zip=nuget_zip is not None)
        verify_nuget(nuget, manifest)
        source: dict[str, object] = {
            "kind": "nuget",
            "package": manifest.package,
            "version": manifest.version,
            "directory": manifest.directory,
            "nupkg": {
                "name": nuget.nupkg,
                "bytes": nuget.nupkg_bytes,
                "sha256": nuget.nupkg_sha256,
            },
        }
        if nuget.archive_bytes is None:
            # The package file itself was given.
            source["nupkg"] |= {"file": given.name, "path": str(given.resolve())}  # type: ignore[operator]
            report.append(
                f"source: {manifest.package} {manifest.version}, the package {given} "
                f"({nuget.nupkg_bytes} bytes, sha256 {nuget.nupkg_sha256})"
            )
        else:
            source["archive"] = {
                "name": given.name,
                "path": str(given.resolve()),
                "bytes": nuget.archive_bytes,
                "sha256": nuget.archive_sha256,
            }
            report.append(
                f"source: {manifest.package} {manifest.version} ({nuget.nupkg}, "
                f"{nuget.nupkg_bytes} bytes, sha256 {nuget.nupkg_sha256}) in {given} "
                f"({nuget.archive_bytes} bytes, sha256 {nuget.archive_sha256})"
            )
        writers = [
            (
                lambda partial, member=nuget.member(manifest, entry): extract_member(
                    nuget, member, partial
                ),
                f"{nuget.member(manifest, entry)} of {nuget.nupkg}",
            )
            for entry in manifest.files
        ]
    else:
        require_kind(manifest, "wheel")
        if site_packages is None:
            site_packages = Path(sysconfig.get_paths()["purelib"])
        dist_info = find_dist_info(site_packages, manifest)
        origin = check_origin(dist_info, manifest, accept_unrecorded_origin)
        refuse_unusable_target(target, manifest, repo_root=repo_root)
        sources = verify_source(site_packages, dist_info, manifest)
        source = {
            "kind": "wheel",
            "index": manifest.detail["index"],
            "package": manifest.package,
            "version": manifest.version,
            "wheel": manifest.detail["wheel"],
            # The URL the installer recorded; null when it recorded none.
            "installed_from": origin,
            "site_packages": str(site_packages),
        }
        report.append(
            f"source: {manifest.package} {manifest.version} in {site_packages}, installed from "
            + (origin or "an origin the installer did not record (accepted on request)")
        )
        writers = [
            (lambda partial, path=path: shutil.copyfile(path, partial), str(path))
            for path in sources
        ]

    before = previous_release(target) if target.is_dir() else None
    if before is not None and before != f"{manifest.release} (ONNX Runtime {manifest.onnxruntime})":
        report.append(f"the target was provisioned for {before}; its files are replaced")
    target.mkdir(parents=True, exist_ok=True)
    for (write, origin_name), entry in zip(writers, manifest.files, strict=True):
        placed = place_verified(write, origin_name, target / entry.name, entry)
        report.append(
            f"{'copied ' if placed else 'present'} {entry.name}  {entry.bytes} bytes  "
            f"sha256 {entry.sha256}"
        )
    receipt = write_receipt(target, manifest, source)
    total = sum(entry.bytes for entry in manifest.files)
    report.append(f"{len(manifest.files)} files, {total} bytes in {target}; record: {receipt}")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Place the AMD runtime files of l2d in the runtime directory, from AMD's "
        "wheel or from AMD's NuGet ZIP."
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=DEFAULT_TARGET,
        help="runtime directory to fill (default: runtime/ryzenai of this checkout)",
    )
    chosen = parser.add_mutually_exclusive_group()
    chosen.add_argument(
        "--release",
        help="release to provision, for example 1.9.0 (default: the release the tool is "
        "built for). Its manifest is runtime/ryzenai-<release>.<source>.manifest.json, the "
        "source being 'nuget' when --nupkg or --nuget-zip is given and 'wheel' otherwise",
    )
    chosen.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest to provision, in place of --release",
    )
    package = parser.add_mutually_exclusive_group()
    package.add_argument(
        "--nupkg",
        type=Path,
        default=None,
        help="AMD's NuGet package file (for example RyzenAI_Deployment.1.9.0.nupkg), read "
        "where it is",
    )
    package.add_argument(
        "--nuget-zip",
        type=Path,
        default=None,
        help="a ZIP that holds AMD's NuGet package under the name the manifest gives (AMD "
        "published earlier releases that way), read where it is",
    )
    parser.add_argument(
        "--site-packages",
        type=Path,
        default=None,
        help="wheel route: package directory that holds AMD's wheel (default: the running "
        "environment's)",
    )
    parser.add_argument(
        "--accept-unrecorded-origin",
        action="store_true",
        help="wheel route: go on when the installer did not record the wheel's URL; the "
        "hashes still decide",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        # The source decides which manifest of the release is meant.
        kind = "nuget" if (arguments.nupkg or arguments.nuget_zip) else "wheel"
        if arguments.manifest is not None:
            manifest_path = arguments.manifest
        elif arguments.release is not None:
            manifest_path = manifest_of(arguments.release, kind)
        else:
            manifest_path = default_manifest(kind)
        report = provision(
            manifest_path=manifest_path,
            target=arguments.target,
            site_packages=arguments.site_packages,
            accept_unrecorded_origin=arguments.accept_unrecorded_origin,
            nuget_zip=arguments.nuget_zip,
            nupkg=arguments.nupkg,
        )
    except ProvisioningError as error:
        print(f"provision: refused: {error}", file=sys.stderr)
        return 1
    except zipfile.BadZipFile as error:
        # The archive was read whole and found right before anything was placed; if it
        # cannot be read now, it changed or the disk failed underneath. As for a failed
        # copy: files already placed are whole, and there is no record.
        print(f"provision: failed: the archive could not be read while placing: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        # A copy or a write that failed (disk full, a file in use, no permission). Files
        # already placed are whole, since each takes its name only after it was hashed;
        # the record is written last, so the target has none for an unfinished run.
        print(f"provision: failed: {error}", file=sys.stderr)
        return 2
    for line in report:
        print(f"provision: {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
