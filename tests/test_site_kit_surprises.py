"""What c09 can throw at site.sh around the update itself: reboots, dropped sessions, sudo, odd disks, a busy GPU."""

import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import time

import pytest
from test_site_kit import _function
from test_site_kit_native import Host

pytestmark = pytest.mark.skipif(
    not pathlib.Path("/proc/net/tcp").exists(), reason="reads /proc (Linux)"
)


@pytest.fixture
def host(tmp_path: pathlib.Path):
    """A running API and its kit; the API is stopped afterwards.

    Args:
        tmp_path: pytest temp dir.

    Yields:
        The Host.
    """
    h = Host(tmp_path, "30A12345")
    yield h
    h.close()


def _run(h: Host, mode: str, **env: str) -> tuple:
    """Runs one command in the operator's terminal, not in the background part.

    Args:
        h: the host.
        mode: the command.
        **env: extra variables.

    Returns:
        (exit code, what the terminal showed).
    """
    clean = {k: v for k, v in h.env.items() if k != "SITE_DETACHED"}
    r = subprocess.run(
        ["bash", str(h.kit / "site.sh"), mode], env={**clean, **env}, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=300, start_new_session=True,
    )
    return r.returncode, r.stdout + r.stderr


def _cut_off(h: Host) -> None:
    """Leaves the last update as a kill in the middle of it would.

    Args:
        h: the host.
    """
    (backup,) = (h.kit / "backups").iterdir()
    (backup / "IN_PROGRESS").write_text("")


def test_apply_finishes_an_update_that_was_cut_off_by_a_reboot(host: Host):
    assert host.site("apply")[0] == 0
    _cut_off(host)
    host.kill_api()
    rc, log = host.site("apply")
    assert (rc, host.code()) == (0, "new") and ">>> DONE" in log, log
