"""Temporary NuGet packages, manifests and targets for provisioning tests."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
import provision


PACKAGE = "RuntimePackage"
NUPKG = "RuntimePackage.2.0.0.nupkg"
DIRECTORY = "runtimes/win-x64/native"
FILES = {
    "onnxruntime.dll": b"runtime of release two",
    "provider.dll": b"the provider, a longer file",
}
ALTERED = b"the provider, a LONGER file"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def nuspec(package_id: str, version: str) -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://schemas.microsoft.com/packaging/2013/05/nuspec.xsd">\n'
        f"  <metadata><id>{package_id}</id><version>{version}</version>"
        "<authors>Vendor</authors></metadata>\n</package>\n"
    ).encode()


def build_nupkg(
    *,
    package_id: str = PACKAGE,
    version: str = "2.0.0",
    files: dict[str, bytes] | None = None,
    extra: dict[str, bytes] | None = None,
) -> bytes:
    """A package as AMD's: a `.nuspec` at the root, the files under `runtimes/...`."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as package:
        package.writestr(f"{PACKAGE}.nuspec", nuspec(package_id, version))
        for name, data in (FILES if files is None else files).items():
            package.writestr(f"{DIRECTORY}/{name}", data)
        for name, data in (extra or {}).items():
            package.writestr(name, data)
    return buffer.getvalue()


class NugetScratch(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="l2d-provision-test-")
        self.addCleanup(self._temporary.cleanup)
        # One level down, so that a file written one level up would still be seen.
        self.root = Path(self._temporary.name) / "work"
        self.archive = self.root / "downloads" / "runtime_nuget_2.0.0 (1).zip"
        self.archive.parent.mkdir(parents=True)
        self.manifest_path = self.root / "manifest.json"
        self.target = self.root / "runtime" / "ryzenai"
        self.write_zip(build_nupkg())

    def write_zip(
        self,
        nupkg: bytes,
        *,
        name: str = NUPKG,
        outer_extra: dict[str, bytes] | None = None,
        manifest_hash: str | None = None,
        manifest_bytes: int | None = None,
    ) -> None:
        """The ZIP with the package inside, and a manifest that describes it."""
        with zipfile.ZipFile(self.archive, "w", zipfile.ZIP_STORED) as outer:
            outer.writestr("Other.Managed.1.0.0.nupkg", b"not looked at")
            outer.writestr(name, nupkg)
            for extra_name, data in (outer_extra or {}).items():
                outer.writestr(extra_name, data)
        manifest = {
            "format": 1,
            "release": "2.0.0",
            "onnxruntime": "1.30.0",
            "source": {
                "kind": "nuget",
                "archive": "runtime_nuget_2.0.0.zip",
                "nupkg": NUPKG,
                "nupkg_bytes": str(len(nupkg) if manifest_bytes is None else manifest_bytes),
                "nupkg_sha256": manifest_hash or sha256(nupkg),
                "package": PACKAGE,
                "version": "2.0.0",
                "directory": DIRECTORY,
            },
            "files": [
                {"name": name, "bytes": len(data), "sha256": sha256(data), "version": "2.0.0"}
                for name, data in FILES.items()
            ],
        }
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.nupkg = nupkg

    def run_provision(self, **overrides: object) -> list[str]:
        arguments: dict[str, object] = {
            "manifest_path": self.manifest_path,
            "target": self.target,
            "nuget_zip": self.archive,
        }
        arguments.update(overrides)
        return provision.provision(**arguments)  # type: ignore[arg-type]

    def assert_refused(self, *fragments: str, **overrides: object) -> str:
        with self.assertRaises(provision.ProvisioningError) as caught:
            self.run_provision(**overrides)
        message = str(caught.exception)
        for fragment in fragments:
            self.assertIn(fragment, message)
        return message

    def every_file_of_the_scratch(self) -> list[str]:
        top = self.root.parent
        return sorted(path.relative_to(top).as_posix() for path in top.rglob("*") if path.is_file())
