"""utils.fusion_client.fuse: in-process dispatch to the fusion engines.

The old tests mocked an HTTP sidecar that 06cf4ae removed (fusion now runs in-process),
so they failed on `fusion_client.httpx`. These test the contract callers rely on:
the right engine gets the crops and an int scale, bad input fails fast with ValueError.
"""

import numpy as np
import pytest

from utils import fusion_client
from utils.fusion_client import fuse


def _crop(val: int = 120) -> np.ndarray:
    """Build a flat BGR crop.

    Args:
        val: grey level.

    Returns:
        32x96x3 uint8 array.
    """
    return np.full((32, 96, 3), val, dtype=np.uint8)


def test_fuse_dispatches_to_engine_with_int_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The named engine receives every crop and scale as int; its image is returned.

    Args:
        monkeypatch: pytest monkeypatch fixture.
    """
    restored = np.full((64, 192, 3), 77, dtype=np.uint8)
    calls = []

    def fake(crops: list, scale: int) -> np.ndarray:
        """Record the call and return a fixed image.

        Args:
            crops: crops passed by fuse.
            scale: scale passed by fuse.

        Returns:
            The fixed restored image.
        """
        calls.append((len(crops), scale, type(scale)))
        return restored

    monkeypatch.setitem(fusion_client._ENGINES, "eott", fake)
    out = fuse(
        [_crop(), _crop(), _crop()], engine="eott", scale="2", base_url="ignored"
    )
    assert out is restored
    assert calls == [(3, 2, int)]


def test_fuse_empty_crops_raises_value_error() -> None:
    """No crops: ValueError before any engine runs."""
    with pytest.raises(ValueError):
        fuse([])


def test_fuse_unknown_engine_raises_value_error() -> None:
    """An engine name outside mflpr2/eott is rejected."""
    with pytest.raises(ValueError, match="unknown engine"):
        fuse([_crop()], engine="nope")


def test_fuse_non_array_result_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An engine returning something other than an image is an error, not a bad PNG later.

    Args:
        monkeypatch: pytest monkeypatch fixture.
    """
    monkeypatch.setitem(fusion_client._ENGINES, "mflpr2", lambda crops, scale: None)
    with pytest.raises(ValueError, match="non-array"):
        fuse([_crop()])


def test_api_imports_without_fusion_engines_and_fuse_answers_unavailable() -> None:
    """A server whose venv lacks fusion_svc (images before 2026-06) still imports the code;
    only fusion calls fail, with FusionUnavailable (the API maps it to 503).

    The site kit ships main.py + utils/ only, so a hard import here would stop the whole
    update on such a server at its import check.
    """
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import sys, numpy as np\n"
        "sys.modules['fusion_svc'] = None\n"  # makes `import fusion_svc...` raise ImportError
        "from utils import fusion_client as fc\n"
        "try:\n"
        "    fc.fuse([np.zeros((32, 96, 3), np.uint8)], engine='eott')\n"
        "except fc.FusionUnavailable as e:\n"
        "    print('UNAVAILABLE', e)\n"
    )
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("UNAVAILABLE"), out.stdout


def test_fusion_available_reflects_engines(monkeypatch: pytest.MonkeyPatch) -> None:
    """fusion_available is False with no engine registered and True after one is.

    Args:
        monkeypatch: pytest monkeypatch fixture.
    """
    monkeypatch.setattr(fusion_client, "_ENGINES", {})
    assert not fusion_client.fusion_available()
    with pytest.raises(fusion_client.FusionUnavailable):
        fuse([_crop()], engine="eott")
    with pytest.raises(ValueError, match="unknown engine"):
        fuse([_crop()], engine="nope")
    monkeypatch.setitem(fusion_client._ENGINES, "eott", lambda crops, scale: _crop())
    assert fusion_client.fusion_available()
