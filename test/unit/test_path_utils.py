from __future__ import annotations

import os
import platform
from pathlib import Path

import pytest

from ramalama.path_utils import (
    create_file_link,
    file_uri_to_path,
    get_container_mount_path,
    is_windows_absolute_path,
    normalize_host_path_for_container,
)


def test_file_uri_to_path_passthrough_local_path():
    assert file_uri_to_path("relative/model.gguf") == str(Path("relative/model.gguf"))


@pytest.mark.parametrize("uri", ["file://", "file://c", "file://ab"])
def test_file_uri_to_path_short_authority_uris_do_not_crash(uri: str):
    # Regression test: short file:// URIs must not raise IndexError on drive-letter checks.
    # On some Python/OS combinations (e.g. Windows Python 3.11), non-absolute paths raise ValueError.
    try:
        result = file_uri_to_path(uri)
    except ValueError:
        return
    assert isinstance(result, str)


@pytest.mark.parametrize("uri", ["file:relative/path", "file:missing.gguf"])
def test_file_uri_to_path_rejects_non_absolute_uris(uri: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="URI is not absolute"):
        file_uri_to_path(uri)


def test_file_uri_to_path_existing_relative_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model.gguf").write_text("data", encoding="utf-8")
    assert file_uri_to_path("file:model.gguf") == "model.gguf"


@pytest.mark.skipif(platform.system() == "Windows", reason="POSIX absolute path semantics")
def test_file_uri_to_path_posix_uris():
    assert file_uri_to_path("file:///tmp/my%20model.gguf") == "/tmp/my model.gguf"
    assert file_uri_to_path("file://localhost/tmp/model.gguf") == "/tmp/model.gguf"


@pytest.mark.skipif(platform.system() != "Windows", reason="Windows drive-letter URI semantics")
@pytest.mark.parametrize(
    "uri,expected",
    [
        ("file:///C:/Users/test/model.gguf", str(Path("C:/Users/test/model.gguf"))),
        ("file://C:/Users/test/model.gguf", str(Path("C:/Users/test/model.gguf"))),
        ("file://localhost/C:/Users/test/model.gguf", str(Path("C:/Users/test/model.gguf"))),
        ("file:///C|/Users/test/my%20model.gguf", str(Path("C:/Users/test/my model.gguf"))),
    ],
)
def test_file_uri_to_path_windows_uris(uri: str, expected: str):
    assert file_uri_to_path(uri) == expected


def test_normalize_host_path_for_container_non_windows(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    assert normalize_host_path_for_container("/home/user/models") == "/home/user/models"


@pytest.mark.skipif(platform.system() != "Windows", reason="Windows path normalization")
def test_normalize_host_path_for_container_windows(tmp_path: Path):
    target = tmp_path / "models"
    target.mkdir()
    normalized = normalize_host_path_for_container(str(target))
    drive = target.drive[0].lower()
    assert normalized.startswith(f"/{drive}/")
    assert normalized.endswith("/models")


def test_is_windows_absolute_path(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    assert is_windows_absolute_path("C:\\Users\\test") is False

    monkeypatch.setattr(platform, "system", lambda: "Windows")
    assert is_windows_absolute_path("C:\\Users\\test") is True
    assert is_windows_absolute_path("relative\\path") is False


def test_get_container_mount_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    target = tmp_path / "ragdb"
    target.mkdir()
    assert get_container_mount_path(str(target)) == os.path.realpath(str(target))


def test_create_file_link_missing_source_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Source file does not exist"):
        create_file_link(str(tmp_path / "missing.bin"), str(tmp_path / "dst.bin"))


def test_create_file_link_creates_and_replaces_destination(tmp_path: Path):
    src1 = tmp_path / "src1.bin"
    src2 = tmp_path / "src2.bin"
    dst = tmp_path / "nested" / "dst.bin"
    src1.write_text("first", encoding="utf-8")
    src2.write_text("second", encoding="utf-8")

    create_file_link(str(src1), str(dst))
    assert dst.read_text(encoding="utf-8") == "first"

    create_file_link(str(src2), str(dst))
    assert dst.read_text(encoding="utf-8") == "second"
