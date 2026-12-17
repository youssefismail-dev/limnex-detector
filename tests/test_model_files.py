"""
tests/test_model_files.py

The model cache: where the files go, how the member files are fetched, and that a file
whose SHA-256 differs from the bundle's manifest is refused. Hugging Face is never
contacted: `huggingface_hub.hf_hub_download` is replaced by a local copy (conftest.py).

Run with: pytest tests/test_model_files.py
"""

import json
import shutil
import sys
from pathlib import Path

import pytest

from limnex_detector import model_files
from limnex_detector.model_files import (
    CACHE_ENV,
    HF_REPO_ID,
    MODEL_VERSION,
    ModelFilesError,
    cache_dir,
    download,
    ensure_ready,
    file_status,
    install_bundle,
    member_files,
    members_dir,
    registry_dir,
    sha256_of,
)


def _manifest_with(tmp_path: Path, members) -> Path:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "ensemble_scorer.json").write_text(json.dumps({"members": members}), encoding="utf-8")
    return bundle


# --------------------------------------------------------------------------- #
# locations                                                                   #
# --------------------------------------------------------------------------- #

def test_the_cache_folder_follows_the_environment_variable(tmp_path, monkeypatch):
    monkeypatch.setenv(CACHE_ENV, str(tmp_path / "here"))
    assert cache_dir() == tmp_path / "here"
    assert registry_dir() == tmp_path / "here" / "serving"
    assert members_dir() == tmp_path / "here" / "candidate"


@pytest.mark.skipif(sys.platform in ("win32", "darwin"), reason="the XDG rule is for Linux and similar")
def test_the_default_cache_folder_is_the_user_cache(tmp_path, monkeypatch):
    monkeypatch.delenv(CACHE_ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert cache_dir() == tmp_path / "xdg" / "limnex-detector"


def test_the_packaged_serving_info_names_the_site_split_reading_and_a_red_line():
    from limnex_detector.serving.registry import load_serving_info

    bundle = model_files.PACKAGED_BUNDLES / MODEL_VERSION
    info = load_serving_info(bundle)
    assert info.feature_extractor == "site_split"
    assert info.red_line is not None and 0.0 < info.red_line < 1.0


def test_a_missing_packaged_bundle_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(model_files, "PACKAGED_BUNDLES", tmp_path)
    with pytest.raises(ModelFilesError, match="no serving bundle"):
        model_files.packaged_bundle("v0.0.0")


# --------------------------------------------------------------------------- #
# the manifest's member list                                                  #
# --------------------------------------------------------------------------- #

def test_member_files_are_read_from_the_manifest(tiny_bundle):
    members = member_files(tiny_bundle.bundle)
    assert [m.key for m in members] == ["rf", "cb", "cnn", "t"]
    for member in members:
        assert member.sha256 == sha256_of(tiny_bundle.members[member.key])
        assert member.name == tiny_bundle.members[member.key].name


@pytest.mark.parametrize("file", [
    "member.bin",                       # not under ../../candidate/
    "../candidate/member.bin",
    "/abs/candidate/member.bin",
    "../../candidate/../member.bin",    # climbs out of the folder
    "../../candidate/sub/member.bin",
    "../../candidate/",
])
def test_a_member_outside_the_candidate_folder_is_refused(tmp_path, file):
    bundle = _manifest_with(tmp_path, [{"key": "rf", "file": file, "sha256": "a" * 64}])
    with pytest.raises(ModelFilesError, match="unexpected member location"):
        member_files(bundle)


@pytest.mark.parametrize("sha", ["", "abc", "g" * 64, "a" * 63])
def test_a_malformed_sha256_is_refused(tmp_path, sha):
    bundle = _manifest_with(tmp_path, [{"key": "rf", "file": "../../candidate/m.bin", "sha256": sha}])
    with pytest.raises(ModelFilesError, match="malformed SHA-256"):
        member_files(bundle)


def test_a_manifest_without_members_is_refused(tmp_path):
    with pytest.raises(ModelFilesError, match="names no member files"):
        member_files(_manifest_with(tmp_path, []))


def test_the_released_bundle_names_the_four_published_member_files():
    bundle = model_files.PACKAGED_BUNDLES / MODEL_VERSION
    if not (bundle / model_files.MANIFEST_FILE).is_file():
        pytest.skip("the serving bundle is not in this checkout")
    names = {m.key: m.name for m in member_files(bundle)}
    assert names == {
        "rf": "member_0_random_forest.bin",
        "cb": "member_1_catboost.bin",
        "cnn": "cnn_s1337_char_cnn.pt",
        "t": "transformer_s2026_char_transformer.pt",
    }


# --------------------------------------------------------------------------- #
# install, status, download, ensure_ready                                     #
# --------------------------------------------------------------------------- #

def test_install_copies_the_bundle_into_the_cache(packaged_tiny, model_cache):
    target = install_bundle(MODEL_VERSION)
    assert target == model_cache / "serving" / MODEL_VERSION
    for item in packaged_tiny.bundle.iterdir():
        assert sha256_of(target / item.name) == sha256_of(item)
    install_bundle(MODEL_VERSION)                # a second install is a no-op


def test_install_refuses_a_calibrator_that_does_not_match(packaged_tiny, model_cache, tmp_path, monkeypatch):
    copy = tmp_path / "packaged"
    shutil.copytree(packaged_tiny.bundle, copy / MODEL_VERSION)
    (copy / MODEL_VERSION / "calibrator.joblib").write_bytes(b"something else")
    monkeypatch.setattr(model_files, "PACKAGED_BUNDLES", copy)
    with pytest.raises(ModelFilesError, match="does not match its manifest"):
        install_bundle(MODEL_VERSION)


def test_file_status_tells_missing_mismatch_and_ok(packaged_tiny, model_cache):
    assert {s.state for s in file_status(MODEL_VERSION)} == {"missing"}
    members_dir().mkdir(parents=True)
    rf, cb = packaged_tiny.members["rf"], packaged_tiny.members["cb"]
    shutil.copyfile(rf, members_dir() / rf.name)
    (members_dir() / cb.name).write_bytes(b"wrong bytes")
    states = {s.member.key: s.state for s in file_status(MODEL_VERSION)}
    assert states == {"rf": "ok", "cb": "mismatch", "cnn": "missing", "t": "missing"}
    # without the SHA check a present file counts as ok (the loader checks it)
    quick = {s.member.key: s.state for s in file_status(MODEL_VERSION, check_sha=False)}
    assert quick["cb"] == "ok"


def test_download_fetches_every_member_and_verifies_it(packaged_tiny, model_cache, fake_hub):
    paths = download(MODEL_VERSION, log=lambda _: None)
    assert [p.name for p in paths] == [p.name for p in packaged_tiny.members.values()]
    assert {c["repo_id"] for c in fake_hub.calls} == {HF_REPO_ID}
    assert {c["repo_type"] for c in fake_hub.calls} == {"model"}
    assert {s.state for s in file_status(MODEL_VERSION)} == {"ok"}


def test_download_skips_files_that_are_already_right(packaged_tiny, model_cache, fake_hub):
    download(MODEL_VERSION, log=lambda _: None)
    fake_hub.calls.clear()
    download(MODEL_VERSION, log=lambda _: None)
    assert fake_hub.calls == []
    download(MODEL_VERSION, force=True, revision="abc123", log=lambda _: None)
    assert len(fake_hub.calls) == 4 and {c["revision"] for c in fake_hub.calls} == {"abc123"}


def test_download_replaces_a_wrong_file(packaged_tiny, model_cache, fake_hub):
    members_dir().mkdir(parents=True)
    t = packaged_tiny.members["t"]
    (members_dir() / t.name).write_bytes(b"stale")
    download(MODEL_VERSION, log=lambda _: None)
    assert [c["filename"] for c in fake_hub.calls].count(t.name) == 1
    assert sha256_of(members_dir() / t.name) == sha256_of(t)


def test_download_refuses_and_deletes_a_file_with_the_wrong_sha256(packaged_tiny, model_cache, fake_hub):
    bad = packaged_tiny.members["cnn"].name
    fake_hub.corrupt.add(bad)
    with pytest.raises(ModelFilesError, match="does not match"):
        download(MODEL_VERSION, log=lambda _: None)
    assert not (members_dir() / bad).exists()


def test_ensure_ready_asks_for_the_download_when_files_are_missing(packaged_tiny, model_cache):
    with pytest.raises(ModelFilesError, match="limnex-detector download"):
        ensure_ready(MODEL_VERSION)


def test_ensure_ready_returns_the_registry_once_downloaded(packaged_tiny, model_cache, fake_hub):
    download(MODEL_VERSION, log=lambda _: None)
    assert ensure_ready(MODEL_VERSION) == registry_dir()
