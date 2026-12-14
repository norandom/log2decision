"""Runtime release manifests, source requirements and file digests."""

from __future__ import annotations

import hashlib
import io
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARGET = REPO_ROOT / "runtime" / "ryzenai"
RECEIPT_FILE = "provisioned.json"
MANIFEST_FORMAT = 1
RECEIPT_FORMAT = 1
#: What a manifest's source must name besides kind, package, version and directory.
SOURCE_KEYS = {"wheel": ("index", "wheel"), "nuget": ("nupkg", "nupkg_bytes", "nupkg_sha256")}
#: What it may name besides: the ZIP AMD publishes the package in, where there is one.
OPTIONAL_SOURCE_KEYS = {"wheel": (), "nuget": ("archive",)}
#: Names Windows gives to devices, whatever extension follows.
RESERVED_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL"] + [f"COM{n}" for n in range(1, 10)] + [f"LPT{n}" for n in range(1, 10)]
)


def is_plain_file_name(name: str) -> bool:
    """Whether `name` can only mean a file of that name in the directory it is joined to:
    no directory part, none of the characters Windows gives a meaning in a path (a colon
    would address a stream of another file), no trailing dot or space (Windows drops
    them), and not a device name such as `CON` or `NUL`, with or without an extension."""
    if not name or name in (".", "..") or name[-1] in ". ":
        return False
    if any(ord(character) < 32 or character in '<>:"/\\|?*' for character in name):
        return False
    return name.split(".")[0].rstrip().upper() not in RESERVED_NAMES


class ProvisioningError(RuntimeError):
    """A refusal: what was found, what was expected. Nothing was changed."""


def built_release(repo_root: Path = REPO_ROOT) -> str:
    """The release of the AMD runtime the tool is built for: the one default feature of
    `crates/l2d-encoder/Cargo.toml` (`ryzenai-1-9` is release 1.9.0). The manifest of
    that release is the one provisioned unless `--release` or `--manifest` names another."""
    path = repo_root / "crates" / "l2d-encoder" / "Cargo.toml"
    try:
        default = tomllib.loads(path.read_text(encoding="utf-8"))["features"]["default"]
    except (OSError, ValueError, KeyError) as error:
        raise ProvisioningError(f"the built release cannot be read from {path}: {error}") from error
    releases = [name for name in default if name.startswith("ryzenai-")]
    if len(releases) != 1:
        raise ProvisioningError(
            f"{path} must name exactly one release among its default features, found {releases}"
        )
    major, _, minor = releases[0].removeprefix("ryzenai-").partition("-")
    return f"{major}.{minor}.0"


def manifest_of(release: str, kind: str, repo_root: Path = REPO_ROOT) -> Path:
    """The tracked manifest of a release from a source (`wheel` or `nuget`)."""
    # A release is digits and dots, a source is letters: nothing that could be a path.
    release_parts = release.split(".")
    if not (all(part.isascii() and part.isdigit() for part in release_parts) and kind.isascii() and kind.isalpha()):
        raise ProvisioningError(f"{release!r} from {kind!r} does not name a manifest")
    return repo_root / "runtime" / f"ryzenai-{release}.{kind}.manifest.json"


def default_manifest(kind: str = "wheel", repo_root: Path = REPO_ROOT) -> Path:
    """The manifest of the release the tool is built for, from the given source."""
    return manifest_of(built_release(repo_root), kind, repo_root)


@dataclass(frozen=True)
class ManifestFile:
    name: str
    bytes: int
    sha256: str
    version: str


@dataclass(frozen=True)
class Manifest:
    path: Path
    release: str
    onnxruntime: str
    kind: str
    package: str
    version: str
    directory: str
    files: tuple[ManifestFile, ...]
    #: By kind: `index` and `wheel`, or `nupkg`, `nupkg_bytes`, `nupkg_sha256` and, where
    #: AMD publishes the package inside a ZIP, `archive`.
    detail: dict[str, str] = field(default_factory=dict)

    @property
    def nupkg_bytes(self) -> int:
        return int(self.detail["nupkg_bytes"])

    @property
    def wheel_url(self) -> str:
        return f"{self.detail['index']}{self.package}/{self.detail['wheel']}"

    @property
    def release_text(self) -> str:
        return f"AMD Ryzen AI {self.release} (ONNX Runtime {self.onnxruntime})"


def load_manifest(path: Path) -> Manifest:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ProvisioningError(f"the manifest {path} cannot be read: {error}") from error
    if not isinstance(data, dict) or data.get("format") != MANIFEST_FORMAT:
        found = data.get("format") if isinstance(data, dict) else None
        raise ProvisioningError(
            f"the manifest {path} has format {found!r}, this script reads format {MANIFEST_FORMAT}"
        )
    try:
        source = data["source"]
        kind = str(source["kind"])
        if kind not in SOURCE_KEYS:
            raise ProvisioningError(
                f"the manifest {path} names a source of the kind {kind!r}; this script knows "
                f"{' and '.join(repr(known) for known in SOURCE_KEYS)}"
            )
        files = tuple(
            ManifestFile(
                str(entry["name"]), int(entry["bytes"]), str(entry["sha256"]), str(entry["version"])
            )
            for entry in data["files"]
        )
        manifest = Manifest(
            path=path,
            release=str(data["release"]),
            onnxruntime=str(data["onnxruntime"]),
            kind=kind,
            package=str(source["package"]),
            version=str(source["version"]),
            directory=str(source["directory"]),
            files=files,
            detail={key: str(source[key]) for key in SOURCE_KEYS[kind]}
            | {key: str(source[key]) for key in OPTIONAL_SOURCE_KEYS[kind] if key in source},
        )
        if kind == "nuget":
            if manifest.nupkg_bytes <= 0:
                raise ValueError("nupkg_bytes must be the size of the package")
            for key in ("nupkg", "archive"):
                if key in manifest.detail and not is_plain_file_name(manifest.detail[key]):
                    raise ProvisioningError(
                        f"the manifest {path} names {manifest.detail[key]!r} as {key}, not a "
                        "plain file name"
                    )
    except KeyError as error:
        raise ProvisioningError(f"the manifest {path} lacks the key {error.args[0]!r}") from error
    except (TypeError, ValueError) as error:
        raise ProvisioningError(f"the manifest {path} is not of the expected shape: {error}") from error
    if not files:
        raise ProvisioningError(f"the manifest {path} names no file")
    for entry in files:
        if not is_plain_file_name(entry.name):
            raise ProvisioningError(f"the manifest {path} names {entry.name!r}, not a plain file name")
    return manifest


def require_kind(manifest: Manifest, kind: str) -> None:
    """The route asked for must be the one the manifest's source is of."""
    if manifest.kind == kind:
        return
    if kind == "nuget":
        raise ProvisioningError(
            f"a NuGet package was given (--nupkg or --nuget-zip), but the manifest "
            f"{manifest.path} ({manifest.release_text}) names a source of the kind "
            f"{manifest.kind!r}: its files come from AMD's wheel, whose files have other "
            "hashes than the NuGet package's. Leave --manifest away to have the release's "
            "manifest of the kind 'nuget' taken"
        )
    where = (
        f"inside {manifest.detail['archive']} (pass --nuget-zip with the path of that ZIP, or "
        "--nupkg with the path of the package)"
        if "archive" in manifest.detail
        else "(pass --nupkg with the path of the package)"
    )
    raise ProvisioningError(
        f"the manifest {manifest.path} ({manifest.release_text}) names a source of the kind "
        f"{manifest.kind!r}: its files come from AMD's NuGet package "
        f"{manifest.detail.get('nupkg')} {where}, not from a wheel"
    )


def sha256_of_stream(handle: io.BufferedIOBase) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    while chunk := handle.read(1 << 20):
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return sha256_of_stream(handle)[0]
