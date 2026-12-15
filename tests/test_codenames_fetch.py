"""Cache hits must provide the same authenticated bytes as new downloads."""

import hashlib
import io
import json
import tarfile
import zipfile

import pytest

from codenames import fetch


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(params=["file", "files", "zip", "tgz"])
def source(request, tmp_path, monkeypatch):
    kind = request.param
    contents = {"first.bin": b"the complete first file\n"}
    if kind != "file":
        contents["second.bin"] = b"the complete second file\n"
    members = {f"package/{name}": name for name in contents}
    url = "https://example.invalid/source/"
    if kind == "file":
        data = contents["first.bin"]
    elif kind == "files":
        data = b""
    else:
        output = io.BytesIO()
        if kind == "zip":
            with zipfile.ZipFile(output, "w") as archive:
                for member, filename in members.items():
                    archive.writestr(member, contents[filename])
        else:
            with tarfile.open(fileobj=output, mode="w:gz") as archive:
                for member, filename in members.items():
                    info = tarfile.TarInfo(member)
                    info.size = len(contents[filename])
                    archive.addfile(info, io.BytesIO(contents[filename]))
        data = output.getvalue()
    responses = (
        {url + member: contents[filename] for member, filename in members.items()}
        if kind == "files"
        else {url: data}
    )
    calls = []

    def download(address):
        calls.append(address)
        return responses[address]

    monkeypatch.setattr(fetch, "CACHE", tmp_path)
    monkeypatch.setattr(
        fetch, "SOURCES", {"sample": fetch.Source(url, digest(data), members, kind)}
    )
    monkeypatch.setattr(fetch, "FILE_SHA256", {f: digest(b) for f, b in contents.items()})
    monkeypatch.setattr(fetch, "download", download)
    return kind, contents, responses, calls, tmp_path / "sample"


def test_new_and_cached_fetch_return_identical_bytes_without_more_downloads(source):
    kind, contents, responses, calls, out = source
    assert fetch.fetch("sample") == out
    assert calls == list(responses)
    assert {name: (out / name).read_bytes() for name in contents} == contents
    for name in contents:
        (out / name).chmod(0o444)
    assert fetch.fetch("sample") == out
    assert calls == list(responses)
    if kind in ("zip", "tgz"):
        assert (out / f".source.{kind}").read_bytes() == next(iter(responses.values()))


@pytest.mark.parametrize("damage", [b"", b"the complete first file?\n"])
def test_cache_corruption_is_rejected_even_with_a_matching_local_manifest(source, damage):
    _, _, _, calls, out = source
    fetch.fetch("sample")
    previous_calls = calls.copy()
    (out / "first.bin").write_bytes(damage)
    # A manifest derived from damaged local files cannot authenticate them.
    (out / "hashes.json").write_text(json.dumps({"first.bin": digest(damage)}))
    with pytest.raises(ValueError, match="first.bin"):
        fetch.fetch("sample")
    assert calls == previous_calls
    assert (out / "first.bin").read_bytes() == damage


def test_existing_extracted_cache_is_authenticated_before_reuse(source):
    kind, contents, responses, calls, out = source
    out.mkdir()
    for name, data in contents.items():
        (out / name).write_bytes(data)
    fetch.fetch("sample")
    assert calls == (list(responses) if kind in ("zip", "tgz") else [])
    previous_calls = calls.copy()
    fetch.fetch("sample")
    assert calls == previous_calls


def test_existing_corrupt_extracted_cache_is_rejected(source):
    _, contents, _, _, out = source
    out.mkdir()
    for name, data in contents.items():
        (out / name).write_bytes(data)
    (out / "first.bin").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="first.bin"):
        fetch.fetch("sample")
    assert (out / "first.bin").read_bytes() == b"wrong"


def test_partial_cache_preserves_existing_valid_members(source):
    _, contents, responses, calls, out = source
    out.mkdir()
    # Keep one member absent. For a raw source, that is the whole source.
    for name, data in list(contents.items())[1:]:
        (out / name).write_bytes(data)
        (out / name).chmod(0o444)
    fetch.fetch("sample")
    assert len(calls) == 1
    assert calls[0] in responses
    assert {name: (out / name).read_bytes() for name in contents} == contents


def test_wrong_download_cannot_create_usable_cache(source):
    _, _, responses, _, out = source
    for address in responses:
        responses[address] = b"wrong downloaded content"
    with pytest.raises(ValueError, match="sha256"):
        fetch.fetch("sample")
    assert list(out.iterdir()) == []


def test_retained_archive_is_checked_before_members(source):
    kind, _, _, calls, out = source
    if kind not in ("zip", "tgz"):
        return
    fetch.fetch("sample")
    previous_calls = calls.copy()
    (out / f".source.{kind}").write_bytes(b"truncated")
    with pytest.raises(ValueError, match=r"\.source\..*: sha256"):
        fetch.fetch("sample")
    assert calls == previous_calls


def test_missing_member_can_be_restored_from_pinned_archive_without_network(source):
    kind, contents, responses, calls, out = source
    if kind not in ("zip", "tgz"):
        return
    out.mkdir()
    (out / f".source.{kind}").write_bytes(next(iter(responses.values())))
    (out / "second.bin").write_bytes(contents["second.bin"])
    assert fetch.fetch("sample") == out
    assert calls == []
    assert {name: (out / name).read_bytes() for name in contents} == contents
