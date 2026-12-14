"""Settings file for deploys that cannot change a container's environment.

The site kit (`deploy/site/`) updates code inside an existing container with
`docker cp`, which cannot add environment variables. It drops `runtime.env` next to
`main.py` instead. Real environment variables always win over the file.
"""

import os
import pathlib
from typing import Dict


def load_runtime_env(path: pathlib.Path) -> Dict[str, str]:
    """Set each KEY=VALUE from the file as an env default; existing env vars win.

    Blank lines and lines starting with `#` are skipped. A missing file is a no-op.

    Args:
        path: the settings file.

    Returns:
        The keys this call actually set (absent from the environment before).
    """
    if not path.is_file():
        return {}
    applied: Dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if key and key not in os.environ:
            os.environ[key] = value
            applied[key] = value
    return applied
