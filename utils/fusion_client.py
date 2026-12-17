"""In-process multi-frame plate restoration (fusion engines).

Formerly an HTTP client to the fusion-svc sidecar (port 8100). The vendored
mf-lpr2 / eott engines are now installed into this venv and called directly, so
fusion runs in the same process as the main API — single-port deployment, no
sidecar. The public signature (`fuse`, `FusionUnavailable`) is unchanged for
backwards compatibility.

Resource limits (security review H3). mf-lpr2 returns (H*scale, W*scale) and, measured
on 32 crops, peaks at ~0.85 GB per output megapixel (2 MP -> 1.8 GB); its CPU time
grows with the crop count (128 crops of 250x1000 -> 145 s). Without limits one
`scale=5000` request OOM-killed the 8 GB prod container. eott reconstructs onto a fixed
grid and ignores scale (2000x3000 input -> 0.23 GB), so only the frame cap applies to it.
"""

import numpy as np


class FusionUnavailable(Exception):
    """The fusion engines are not installed in this venv (scripts/install_fusion_inproc.sh)."""


ENGINE_NAMES = ("mflpr2", "eott")

_ENGINES: dict = {}
_IMPORT_ERROR: ImportError | None = None

try:
    from fusion_svc.adapters.eott_adapter import fuse_eott
    from fusion_svc.adapters.mflpr2_adapter import fuse_mflpr2

    _ENGINES.update(mflpr2=fuse_mflpr2, eott=fuse_eott)
except ImportError as _err:
    _IMPORT_ERROR = _err


def fusion_available() -> bool:
    """Whether the fusion engines can run in this process.

    Returns:
        True when the engines imported (or were registered), False on a server without them.
    """
    return bool(_ENGINES)


MAX_SCALE = 4
"""Largest upscale factor; 300x100 plate x4 = 0.48 MP out, ~0.6 GB peak."""

MAX_FUSED_PIXELS = 1_000_000
"""mf-lpr2 output budget (H*W*scale^2 of the largest crop): 1.3 GB peak / 22 s at 32 crops."""

MAX_FUSION_FRAMES = 64
"""Most crops fused in one call (1 MP at 64 crops: 1.6 GB peak, 47 s); default 32."""


class FusionInputError(ValueError):
    """The request asks for more fusion work than the limits allow, or is malformed."""


def check_fusion_input(crops: list, engine: str, scale: int) -> None:
    """Reject a fusion request that is malformed or exceeds the resource limits.

    Args:
        crops: BGR crops.
        engine: 'mflpr2' or 'eott'.
        scale: upscale factor.

    Raises:
        FusionInputError: no crops, unknown engine, scale outside 1..MAX_SCALE, more
            than MAX_FUSION_FRAMES crops, or an mflpr2 output over MAX_FUSED_PIXELS.
    """
    if not crops:
        raise FusionInputError("fuse requires at least one crop")
    if engine not in ENGINE_NAMES:
        raise FusionInputError(f"unknown engine: {engine!r}")
    if not 1 <= scale <= MAX_SCALE:
        raise FusionInputError(f"scale must be 1..{MAX_SCALE}, got {scale}")
    if len(crops) > MAX_FUSION_FRAMES:
        raise FusionInputError(
            f"at most {MAX_FUSION_FRAMES} frames per fusion, got {len(crops)}"
        )
    if engine == "mflpr2":
        out_px = max(c.shape[0] * c.shape[1] for c in crops) * scale * scale
        if out_px > MAX_FUSED_PIXELS:
            raise FusionInputError(
                f"fused output would be {out_px} pixels, limit {MAX_FUSED_PIXELS}; "
                "send tighter plate crops or a lower scale"
            )


def fuse(
    crops: list, engine: str = "mflpr2", scale: int = 1, **_ignored: object
) -> np.ndarray:
    """Fuse N BGR crops of one plate into a single restored BGR image.

    Args:
        crops: BGR crops of one plate.
        engine: 'mflpr2' or 'eott'.
        scale: upscale factor, 1..MAX_SCALE (mflpr2 applies it, eott ignores it).
        **_ignored: legacy kwargs (base_url/timeout) from old call sites.

    Returns:
        The restored BGR image.

    Raises:
        FusionUnavailable: the engine is not installed on this server.
        ValueError: when the engine returns something other than an array.
    """
    scale = int(scale)
    check_fusion_input(crops, engine, scale)
    if engine not in _ENGINES:
        raise FusionUnavailable(
            f"fusion engine {engine} is not installed on this server: {_IMPORT_ERROR}"
        )
    out = _ENGINES[engine](crops, scale=scale)
    if not isinstance(out, np.ndarray):
        raise ValueError(f"{engine} returned a non-array result")
    return out
