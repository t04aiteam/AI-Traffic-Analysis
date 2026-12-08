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
