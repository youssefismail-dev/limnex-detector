"""
limnex_detector/model_files.py

Where the model lives on disk, and how it gets there.

The package ships the small serving bundle (`bundle/<version>/`: the fusion's manifest, the members'
reference distributions, the calibrator and `serving.json`). The four member files are large: they are
downloaded from the Hugging Face model repo. Both are placed in one cache folder, in the layout the
bundle's manifest expects (each member is recorded as `../../candidate/<file>` from the bundle):

    <cache>/serving/<version>/   the bundle, copied from the package
    <cache>/candidate/           the four member files, downloaded

The manifest records the SHA-256 of every member file. A downloaded file whose SHA-256 differs is
deleted and refused, and the loader checks every file again before it uses it
(`EnsembleScorer.load(verify_integrity=True)`).

Cache folder: `$LIMNEX_DETECTOR_CACHE` when set; otherwise the user cache folder
(`$XDG_CACHE_HOME/limnex-detector` or `~/.cache/limnex-detector` on Linux,
`~/Library/Caches/limnex-detector` on macOS, `%LOCALAPPDATA%\\limnex-detector\\Cache` on Windows).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Union

#: The model version this package serves.
MODEL_VERSION = "v3.9.4"

#: The Hugging Face model repo that holds the member files (at its root).
HF_REPO_ID = "YoussefIsmail396/limnex-detector"

#: Environment variable that overrides the cache folder.
CACHE_ENV = "LIMNEX_DETECTOR_CACHE"

#: The bundles shipped inside the package.
PACKAGED_BUNDLES = Path(__file__).resolve().parent / "bundle"

#: Bundle files, by name (the manifest records the SHA-256 of the references and the calibrator).
MANIFEST_FILE = "ensemble_scorer.json"
SERVING_INFO_FILE = "serving.json"

#: Folder of the member files, next to `serving/` in the cache.
MEMBER_DIR = "candidate"

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class ModelFilesError(RuntimeError):
    """A model file is missing, malformed, or not the file the bundle names."""


@dataclass(frozen=True)
class MemberFile:
    """One member file the bundle needs: its key in the ensemble, file name and SHA-256."""

    key: str
    name: str
    sha256: str


@dataclass(frozen=True)
class FileStatus:
    """Where a member file is and whether it is the right file ("ok", "missing" or "mismatch")."""

    member: MemberFile
    path: Path
    state: str


# --------------------------------------------------------------------------- #
# Locations                                                                   #
# --------------------------------------------------------------------------- #

def cache_dir() -> Path:
    """The cache folder (see the module docstring)."""
    override = os.environ.get(CACHE_ENV)
    if override:
        return Path(override).expanduser()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "limnex-detector" / "Cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "limnex-detector"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "limnex-detector"


def registry_dir() -> Path:
    """The serving registry in the cache: one folder per installed bundle version."""
    return cache_dir() / "serving"


def members_dir() -> Path:
    """The folder that holds the downloaded member files."""
    return cache_dir() / MEMBER_DIR


def packaged_bundle(version: str = MODEL_VERSION) -> Path:
    """The bundle folder shipped in the package for `version`."""
    bundle = PACKAGED_BUNDLES / version
    if not (bundle / MANIFEST_FILE).is_file():
        raise ModelFilesError(
            f"this copy of limnex-detector has no serving bundle for {version!r} "
            f"(expected {bundle / MANIFEST_FILE})."
        )
    return bundle


# --------------------------------------------------------------------------- #
# The manifest's member list                                                  #
# --------------------------------------------------------------------------- #

def sha256_of(path: Union[str, Path]) -> str:
    """SHA-256 of a file, streamed."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest(bundle_dir: Path) -> dict:
    try:
        return json.loads((Path(bundle_dir) / MANIFEST_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ModelFilesError(f"cannot read the bundle manifest in {bundle_dir}: {exc}") from exc


def member_files(bundle_dir: Union[str, Path]) -> List[MemberFile]:
    """The member files a bundle names, with their SHA-256, read from its manifest.

    Refuses a manifest whose member does not sit at `../../candidate/<plain file name>`
    or whose SHA-256 is not a 64-character hex string."""
    out: List[MemberFile] = []
    for meta in _manifest(Path(bundle_dir)).get("members", []):
        file = str(meta.get("file", ""))
        prefix = f"../../{MEMBER_DIR}/"
        name = file[len(prefix):] if file.startswith(prefix) else ""
        if not _SAFE_NAME.match(name):
            raise ModelFilesError(f"unexpected member location in the manifest: {file!r}")
        sha = str(meta.get("sha256", "")).lower()
        if not _SHA256.match(sha):
            raise ModelFilesError(f"malformed SHA-256 for {name!r} in the manifest")
        out.append(MemberFile(key=str(meta.get("key")), name=name, sha256=sha))
    if not out:
        raise ModelFilesError(f"the manifest in {bundle_dir} names no member files")
    return out


# --------------------------------------------------------------------------- #
# Install, check, download                                                    #
# --------------------------------------------------------------------------- #

def install_bundle(version: str = MODEL_VERSION) -> Path:
    """Copy the packaged bundle into the cache registry (only files whose bytes differ)
    and check the references and calibrator against the manifest. Returns the cached bundle."""
    source = packaged_bundle(version)
    target = registry_dir() / version
    target.mkdir(parents=True, exist_ok=True)
    for item in sorted(source.iterdir()):
        if not item.is_file():
            continue
        destination = target / item.name
        if not destination.is_file() or sha256_of(destination) != sha256_of(item):
            shutil.copyfile(item, destination)
    manifest = _manifest(target)
    for file_key, sha_key in (("references_file", "references_sha256"),
                              ("calibrator_file", "calibrator_sha256")):
        name = manifest.get(file_key)
        if not name or not (target / name).is_file():
            raise ModelFilesError(f"the bundle {version} lacks its {file_key}")
        if sha256_of(target / name) != manifest.get(sha_key):
            raise ModelFilesError(f"{name} in the {version} bundle does not match its manifest")
    return target


def file_status(version: str = MODEL_VERSION, check_sha: bool = True) -> List[FileStatus]:
    """Each member file of `version`: present and matching ("ok"), absent ("missing"),
    or present with another SHA-256 ("mismatch"). With `check_sha=False` a present file
    counts as "ok" (the loader verifies the SHA-256 itself)."""
    out: List[FileStatus] = []
    for member in member_files(packaged_bundle(version)):
        path = members_dir() / member.name
        if not path.is_file():
            state = "missing"
        elif check_sha and sha256_of(path) != member.sha256:
            state = "mismatch"
        else:
            state = "ok"
        out.append(FileStatus(member=member, path=path, state=state))
    return out


def download(
    version: str = MODEL_VERSION,
    *,
    force: bool = False,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    log: Callable[[str], None] = print,
) -> List[Path]:
    """Install the bundle in the cache and fetch every member file that is missing or wrong
    from the Hugging Face model repo, checking each SHA-256. Returns the member file paths.

    `token` is only needed while the model repo is private (the `HF_TOKEN` environment
    variable works too). Raises ModelFilesError if a downloaded file does not match."""
    from huggingface_hub import hf_hub_download

    install_bundle(version)
    folder = members_dir()
    folder.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for status in file_status(version):
        member, target = status.member, status.path
        if status.state == "ok" and not force:
            log(f"{member.name}: already present, SHA-256 ok")
            paths.append(target)
            continue
        log(f"{member.name}: downloading from {HF_REPO_ID} ...")
        fetched = Path(hf_hub_download(
            repo_id=HF_REPO_ID, filename=member.name, repo_type="model",
            revision=revision, local_dir=folder, force_download=True, token=token,
        ))
        if fetched.resolve() != target.resolve():
            shutil.move(str(fetched), str(target))
        actual = sha256_of(target)
        if actual != member.sha256:
            target.unlink(missing_ok=True)
            raise ModelFilesError(
                f"{member.name}: SHA-256 {actual} does not match the bundle's {member.sha256}; "
                f"the file was deleted."
            )
        log(f"{member.name}: SHA-256 ok")
        paths.append(target)
    return paths


def ensure_ready(version: str = MODEL_VERSION) -> Path:
    """Install the bundle and check that every member file is present (the loader then
    verifies each SHA-256). Returns the registry folder to load from; raises
    ModelFilesError when a file is missing."""
    install_bundle(version)
    bad = [s for s in file_status(version, check_sha=False) if s.state != "ok"]
    if bad:
        listed = ", ".join(f"{s.member.name} ({s.state})" for s in bad)
        raise ModelFilesError(
            f"model files not ready: {listed}. Run `limnex-detector download` first "
            f"(cache folder: {cache_dir()})."
        )
    return registry_dir()
