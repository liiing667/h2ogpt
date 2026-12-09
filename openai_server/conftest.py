import os
import tempfile

import pytest


@pytest.fixture(autouse=True)
def _workspace_local_tmp(tmp_path_factory):
    # The sandbox /tmp can be a full tmpfs; keep all temp data on the workspace
    # disk instead so large-file tests have enough room.
    base = str(tmp_path_factory.getbasetemp())
    os.makedirs(base, exist_ok=True)
    old_tmpdir = tempfile.tempdir
    old_env = os.environ.get("TMPDIR")
    tempfile.tempdir = base
    os.environ["TMPDIR"] = base
    try:
        yield
    finally:
        tempfile.tempdir = old_tmpdir
        if old_env is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = old_env
