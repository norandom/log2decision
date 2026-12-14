"""Validate a bare NuGet package or a package inside a ZIP."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

if __package__:
    from .provision_manifest import Manifest, ManifestFile, ProvisioningError, sha256_of_stream
else:
    from provision_manifest import Manifest, ManifestFile, ProvisioningError, sha256_of_stream


# --- Route `nuget` ------------------------------------------------------------------------


@dataclass
class NugetSource:
    """AMD's NuGet package, opened inside the ZIP it was published in."""

    #: The file that was given: the package itself, or the ZIP that holds it.
    given: Path
    #: The ZIP, when the package was read from one: its size and SHA-256.
    archive_bytes: int | None
    archive_sha256: str | None
    nupkg: str
    nupkg_bytes: int
    nupkg_sha256: str
    package: zipfile.ZipFile

    @property
    def described(self) -> str:
        if self.archive_bytes is None:
            return str(self.given)
        return f"{self.nupkg} in {self.given}"

    def member(self, manifest: Manifest, entry: ManifestFile) -> str:
        """The name of a file inside the package, built from the manifest alone."""
        return f"{manifest.directory}/{entry.name}"


def _nuspec_identity(text: str) -> tuple[str | None, str | None]:
    """Package id and version of a `.nuspec`, whatever its XML namespace."""
    root = ElementTree.fromstring(text)
    found: dict[str, str] = {}
    for element in root.iter():
        tag = element.tag.rpartition("}")[2]
        if tag in ("id", "version") and tag not in found and element.text:
            found[tag] = element.text.strip()
    return found.get("id"), found.get("version")


def _refuse_other_size(described: str, found: int, manifest: Manifest) -> None:
    if found != manifest.nupkg_bytes:
        raise ProvisioningError(
            f"{described} has {found} bytes, the manifest has {manifest.nupkg_bytes}: it is "
            f"not the package of {manifest.release_text}. It was not read"
        )


def _refuse_other_hash(described: str, found: str, manifest: Manifest) -> None:
    if found != manifest.detail["nupkg_sha256"]:
        raise ProvisioningError(
            f"{described} has SHA-256 {found}, the manifest has "
            f"{manifest.detail['nupkg_sha256']}: another build of the package"
        )


def open_nuget(given: Path, manifest: Manifest, *, in_zip: bool) -> NugetSource:
    """Opens the package of the manifest and requires it to be that package: its size,
    its SHA-256, and the id and version it states. `given` is the package file itself,
    or with `in_zip` the ZIP that holds it under the manifest's name.

    The size is compared with the manifest's before the package is read, and the
    package is hashed as it is read; it is never held in memory whole. From a ZIP it is
    copied, bounded by the manifest's size, to a temporary file that is removed when the
    package is closed.
    """
    kind = "ZIP" if in_zip else "package"
    if not given.is_file():
        raise ProvisioningError(f"the {kind} {given} does not exist")
    nupkg = manifest.detail["nupkg"]
    archive_bytes: int | None = None
    archive_sha256: str | None = None
    try:
        if in_zip:
            described = f"{nupkg} in {given}"
            with given.open("rb") as handle:
                archive_sha256, archive_bytes = sha256_of_stream(handle)
            with zipfile.ZipFile(given) as outer:
                # Opened by the manifest's name, never by a name read from the archive.
                try:
                    info = outer.getinfo(nupkg)
                except KeyError:
                    packages = sorted(
                        name for name in outer.namelist() if name.lower().endswith(".nupkg")
                    )
                    raise ProvisioningError(
                        f"the ZIP {given} does not hold {nupkg}, the package of "
                        f"{manifest.release_text}; it holds: "
                        f"{', '.join(packages) or 'no package'}. Releases are not mixed"
                    ) from None
                _refuse_other_size(described, info.file_size, manifest)
                # The size above is what the archive says. The copy stops at the
                # manifest's size whatever comes out, so an archive that says one size
                # and holds another cannot fill the disk or the memory.
                spooled = tempfile.TemporaryFile(prefix="l2d-nupkg-")
                digest = hashlib.sha256()
                copied = 0
                with outer.open(info) as member:
                    while chunk := member.read(1 << 20):
                        copied += len(chunk)
                        if copied > manifest.nupkg_bytes:
                            spooled.close()
                            _refuse_other_size(described, copied, manifest)
                        digest.update(chunk)
                        spooled.write(chunk)
                _refuse_other_size(described, copied, manifest)
                found = digest.hexdigest()
                source: object = spooled
        else:
            described = str(given)
            _refuse_other_size(described, given.stat().st_size, manifest)
            with given.open("rb") as handle:
                found, _ = sha256_of_stream(handle)
            source = given
        _refuse_other_hash(described, found, manifest)
        package = zipfile.ZipFile(source)  # type: ignore[arg-type]
        try:
            identity = _nuspec_identity(package.read(f"{manifest.package}.nuspec").decode("utf-8"))
        except KeyError:
            raise ProvisioningError(
                f"{described} holds no {manifest.package}.nuspec: it is not the package "
                f"{manifest.package}"
            ) from None
    except (zipfile.BadZipFile, ElementTree.ParseError, UnicodeDecodeError) as error:
        raise ProvisioningError(
            f"the {kind} {given} cannot be read as AMD's NuGet {kind}: {error}"
        ) from error
    if identity != (manifest.package, manifest.version):
        raise ProvisioningError(
            f"{described} states the package {identity[0]} {identity[1]}; "
            f"{manifest.release_text} is {manifest.package} {manifest.version}. Releases are "
            "not mixed"
        )
    return NugetSource(
        given=given,
        archive_bytes=archive_bytes,
        archive_sha256=archive_sha256,
        nupkg=nupkg,
        nupkg_bytes=manifest.nupkg_bytes,
        nupkg_sha256=found,
        package=package,
    )


def verify_nuget(source: NugetSource, manifest: Manifest) -> None:
    """Every file of the manifest is in the package with its size and hash. Names every
    difference; nothing has been written when this is called."""
    problems: list[str] = []
    for entry in manifest.files:
        member = source.member(manifest, entry)
        try:
            info = source.package.getinfo(member)
        except KeyError:
            problems.append(f"{member} is missing in the package")
            continue
        if info.file_size != entry.bytes:
            problems.append(f"{member} has {info.file_size} bytes, the manifest has {entry.bytes}")
            continue
        try:
            with source.package.open(info) as handle:
                found, _ = sha256_of_stream(handle)
        except zipfile.BadZipFile as error:
            problems.append(f"{member} cannot be read: {error}")
            continue
        if found != entry.sha256:
            problems.append(f"{member} has SHA-256 {found}, the manifest has {entry.sha256}")
    if problems:
        raise ProvisioningError(
            f"{source.described} is not {manifest.release_text} as the manifest "
            "describes it; nothing was copied: " + "; ".join(problems)
        )


def extract_member(source: NugetSource, member: str, partial: Path) -> None:
    """Writes one file of the package to `partial`, a path this script chose."""
    with source.package.open(member) as handle, partial.open("wb") as output:
        shutil.copyfileobj(handle, output, 1 << 20)
