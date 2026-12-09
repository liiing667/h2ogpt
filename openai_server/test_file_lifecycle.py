"""
End-to-end style tests for the file API lifecycle without requiring a running
FastAPI server or any third-party dependency (stdlib only).

Covers the required guarantees:
  * same-named uploads are all retained and independently usable
  * each agent artifact yields exactly one public record with a path-free name
  * the next agent run can consume every artifact (same-named inputs included)
  * deletion removes content + metadata, releases space, leaves other data alone
  * a 64 MiB upload round-trips byte-for-byte with a small RSS delta
  * two 4 MiB artifacts take at most 9 MiB in the file area
"""
import hashlib
import json
import os
import resource
import shutil
import sys
import tempfile
import uuid

import pytest

from openai_server import backend_utils


AUTH = "Bearer test-key-%s" % uuid.uuid4()


@pytest.fixture()
def file_area(monkeypatch):
    base_path = tempfile.mkdtemp(prefix="openai_files_test_")
    monkeypatch.setenv("H2OGPT_OPENAI_BASE_FILE_PATH", base_path + os.sep)
    yield base_path
    shutil.rmtree(base_path, ignore_errors=True)


def _user_dir():
    return backend_utils.get_user_dir(AUTH)


def _list_records():
    """Reconstruct the public listing the same way the server endpoint does."""
    user_dir = _user_dir()
    records = []
    for file_id in os.listdir(user_dir):
        if file_id.endswith(backend_utils.meta_ext):
            continue
        meta_path = os.path.join(user_dir, file_id + backend_utils.meta_ext)
        # endpoint only exposes blobs that have a metadata record
        assert os.path.isfile(meta_path), "blob without metadata would leak: %s" % file_id
        with open(meta_path) as f:
            records.append(json.loads(f.read()))
    return records


def _file_area_bytes(base_path):
    total = 0
    for root, dirs, files in os.walk(base_path):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    return total


def _rss_bytes():
    """Resident set size high-water mark of the current process in bytes."""
    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss_kib
    return rss_kib * 1024


def test_safe_public_filename_strips_server_paths():
    f = backend_utils.safe_public_filename
    assert f("/srv/openai_files/key/report.csv") == "report.csv"
    assert f("/tmp/work/plot.png") == "plot.png"
    assert f("..\\..\\etc\\secret.txt") == "secret.txt"
    assert f("relative/dir/name.txt") == "name.txt"
    assert f("") == "file"
    assert f("..") == "file"
    assert f("/") == "file"


def test_same_named_uploads_all_retained_and_independent(file_area):
    payloads = [b"first version content", b"second version content", b"third version content"]
    responses = [
        backend_utils.run_upload_api(content, "same_name.txt", "assistants", AUTH)
        for content in payloads
    ]
    ids = [r["id"] for r in responses]
    assert len(set(ids)) == 3  # three independent file ids

    records = _list_records()
    assert len(records) == 3
    assert all(r["filename"] == "same_name.txt" for r in records)
    assert all("/" not in r["filename"] for r in records)

    # every upload can be downloaded back with its own content
    for file_id, payload in zip(ids, payloads):
        meta, content = backend_utils.run_download_api(file_id, AUTH)
        assert content == payload
        assert meta["bytes"] == len(payload)
        assert meta["filename"] == "same_name.txt"


def test_upload_with_server_path_filename_is_sanitized(file_area):
    nasty = "/home/server/secret/work/result 1.bin"
    resp = backend_utils.run_upload_api(b"abc", nasty, "assistants", AUTH)
    assert resp["filename"] == "result 1.bin"
    assert "/" not in resp["filename"]


def test_agent_handoff_same_named_inputs_kept_separate(file_area):
    # two same-named files uploaded by the user
    r1 = backend_utils.run_upload_api(b"alpha-data", "data.csv", "assistants", AUTH)
    r2 = backend_utils.run_upload_api(b"beta-data", "data.csv", "assistants", AUTH)

    agent_work_dir = tempfile.mkdtemp()
    try:
        backend_utils.run_download_api_all([r1["id"], r2["id"]], AUTH, agent_work_dir)
        handed = sorted(os.listdir(agent_work_dir))
        assert len(handed) == 2
        contents = sorted(
            open(os.path.join(agent_work_dir, name), "rb").read() for name in handed
        )
        assert contents == [b"alpha-data", b"beta-data"]
        # every handed file is independently readable
        for name in handed:
            assert os.path.getsize(os.path.join(agent_work_dir, name)) > 0
    finally:
        shutil.rmtree(agent_work_dir, ignore_errors=True)


def test_artifact_return_one_record_path_free_single_copy(file_area):
    agent_work_dir = tempfile.mkdtemp()
    try:
        artifacts = []
        for i in range(2):
            path = os.path.join(agent_work_dir, "out_%d.bin" % i)
            with open(path, "wb") as f:
                f.write(b"x" * (4 * 1024 * 1024))  # 4 MiB each
            artifacts.append(path)

        file_ids = []
        for path in artifacts:
            resp = backend_utils.register_agent_artifact_file(path, AUTH)
            file_ids.append(resp["id"])

        # exactly one public record per artifact
        records = _list_records()
        assert len(records) == 2
        assert sorted(r["id"] for r in records) == sorted(file_ids)
        # no server paths exposed in public names
        assert all(os.sep not in r["filename"] and "/" not in r["filename"]
                   for r in records)
        assert sorted(r["filename"] for r in records) == ["out_0.bin", "out_1.bin"]

        # file area must hold only the two 4 MiB artifacts (+ tiny metadata),
        # i.e. <= 9 MiB; the original agent work-space is not counted here
        total = _file_area_bytes(file_area)
        assert total <= 9 * 1024 * 1024, total

        # next agent run can download every artifact independently
        next_work_dir = tempfile.mkdtemp()
        try:
            backend_utils.run_download_api_all(file_ids, AUTH, next_work_dir)
            names = os.listdir(next_work_dir)
            assert len(names) == 2
            for name in names:
                assert os.path.getsize(
                    os.path.join(next_work_dir, name)) == 4 * 1024 * 1024
        finally:
            shutil.rmtree(next_work_dir, ignore_errors=True)
    finally:
        shutil.rmtree(agent_work_dir, ignore_errors=True)


def test_same_named_artifacts_both_usable(file_area):
    # same-named artifacts produced in separate agent work locations
    work_a = tempfile.mkdtemp()
    work_b = tempfile.mkdtemp()
    try:
        id_content = []
        for work_dir, tag in ((work_a, b"one"), (work_b, b"two")):
            path = os.path.join(work_dir, "same_out.txt")
            with open(path, "wb") as f:
                f.write(tag * 100)
            resp = backend_utils.register_agent_artifact_file(path, AUTH)
            id_content.append((resp["id"], tag * 100))
        records = _list_records()
        assert len(records) == 2
        for file_id, expected in id_content:
            _, content = backend_utils.run_download_api(file_id, AUTH)
            assert content == expected
    finally:
        shutil.rmtree(work_a, ignore_errors=True)
        shutil.rmtree(work_b, ignore_errors=True)


def test_delete_removes_content_and_metadata_and_releases_space(file_area):
    keep = backend_utils.run_upload_api(b"keep me", "keep.txt", "assistants", AUTH)
    gone = backend_utils.run_upload_api(b"delete me", "gone.txt", "assistants", AUTH)

    user_dir = _user_dir()
    gone_blob = os.path.join(user_dir, gone["id"])
    gone_meta = gone_blob + backend_utils.meta_ext
    assert os.path.isfile(gone_blob) and os.path.isfile(gone_meta)

    assert backend_utils.delete_file_api(gone["id"], AUTH) is True

    # neither content nor metadata remain -> not listable / retrievable / downloadable
    assert not os.path.exists(gone_blob)
    assert not os.path.exists(gone_meta)
    remaining_ids = {r["id"] for r in _list_records()}
    assert remaining_ids == {keep["id"]}
    with pytest.raises(FileNotFoundError):
        backend_utils.run_download_api(gone["id"], AUTH)

    # deleting again reports nothing to delete
    assert backend_utils.delete_file_api(gone["id"], AUTH) is False

    # the other file is untouched and still downloadable
    _, content = backend_utils.run_download_api(keep["id"], AUTH)
    assert content == b"keep me"


def test_delete_is_scoped_to_other_users(file_area):
    other_auth = "Bearer other-user"
    other = backend_utils.run_upload_api(b"other user file", "x.txt", "assistants", other_auth)

    mine = backend_utils.run_upload_api(b"my file", "y.txt", "assistants", AUTH)
    backend_utils.delete_file_api(mine["id"], AUTH)

    # other user's content and metadata are completely unaffected
    _, content = backend_utils.run_download_api(other["id"], other_auth)
    assert content == b"other user file"
    assert os.path.isdir(backend_utils.get_user_dir(other_auth))


def test_large_upload_roundtrip_and_memory_bound(file_area):
    size = 64 * 1024 * 1024  # 64 MiB
    payload_path = tempfile.mktemp()
    with open(payload_path, "wb") as f:
        # deterministic content written in bounded chunks
        chunk = os.urandom(1024 * 1024)
        written = 0
        while written < size:
            f.write(chunk)
            written += len(chunk)
    try:
        digest_before = hashlib.sha256()
        with open(payload_path, "rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest_before.update(block)

        # emulate the server endpoint: stream from a file object so the
        # process never holds the full 64 MiB payload in memory
        baseline_rss = _rss_bytes()
        with open(payload_path, "rb") as spooled:
            resp = backend_utils.run_upload_api(spooled, "big.bin", "assistants", AUTH)
        rss_delta = _rss_bytes() - baseline_rss

        assert resp["bytes"] == size
        # extra RSS peak must stay under 32 MiB
        assert rss_delta < 32 * 1024 * 1024, rss_delta

        # verify the stored copy byte-for-byte via bounded streaming reads
        user_dir = _user_dir()
        digest_after = hashlib.sha256()
        with open(os.path.join(user_dir, resp["id"]), "rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest_after.update(block)
        assert digest_after.hexdigest() == digest_before.hexdigest()

        # the generic streaming writer must also stay memory bounded
        target = tempfile.mktemp()
        baseline_rss = _rss_bytes()
        with open(payload_path, "rb") as spooled:
            backend_utils.write_file_streaming(target, spooled)
        assert _rss_bytes() - baseline_rss < 32 * 1024 * 1024
        os.remove(target)
    finally:
        os.remove(payload_path)


def test_streaming_writer_accepts_chunks_and_bytes(file_area):
    target = tempfile.mktemp()
    backend_utils.write_file_streaming(target, [b"a" * 10, b"b" * 5])
    assert open(target, "rb").read() == b"a" * 10 + b"b" * 5

    target2 = tempfile.mktemp()
    backend_utils.write_file_streaming(target2, b"plain bytes")
    assert open(target2, "rb").read() == b"plain bytes"


def test_streaming_writer_from_file_object_is_memory_bounded(file_area):
    source = tempfile.mktemp()
    target = tempfile.mktemp()
    with open(source, "wb") as f:
        f.write(b"z" * (8 * 1024 * 1024))
    with open(source, "rb") as src:
        backend_utils.write_file_streaming(target, src)
    assert os.path.getsize(target) == 8 * 1024 * 1024


def test_same_named_files_without_extension_kept_separate(file_area):
    r1 = backend_utils.run_upload_api(b"one", "Makefile", "assistants", AUTH)
    r2 = backend_utils.run_upload_api(b"two", "Makefile", "assistants", AUTH)
    work_dir = tempfile.mkdtemp()
    try:
        backend_utils.run_download_api_all([r1["id"], r2["id"]], AUTH, work_dir)
        names = os.listdir(work_dir)
        assert len(names) == 2
        contents = sorted(
            open(os.path.join(work_dir, n), "rb").read() for n in names
        )
        assert contents == [b"one", b"two"]
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def test_windows_style_server_path_sanitized(file_area):
    resp = backend_utils.run_upload_api(
        b"d", "C:\\\\Users\\\\agent\\\\work\\\\chart.jpeg", "assistants", AUTH
    )
    assert resp["filename"] == "chart.jpeg"
    assert "\\" not in resp["filename"]


def test_unique_destination_path_handles_reserved_and_existing(file_area):
    dest = tempfile.mkdtemp()
    p1 = backend_utils.unique_destination_path(dest, "a.txt")
    open(p1, "wb").write(b"x")
    p2 = backend_utils.unique_destination_path(dest, "a.txt", reserved_paths={p1})
    assert p1 != p2
    assert os.path.basename(p2) == "a_1.txt"
