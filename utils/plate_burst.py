"""Helpers for preparing a multi-frame plate burst before fusion."""

import math

import cv2
import numpy as np


def resize_burst_to_common(crops: list, target: tuple | None = None) -> list:
    """Resize all BGR crops to a common (H, W).

    Args:
        crops: BGR crops; the list is not mutated.
        target: (H, W) to force; None uses the per-axis median of the input sizes.

    Returns:
        New list of crops, all the same size. Empty in -> empty out.
    """
    if not crops:
        return []
    if target is None:
        heights = [c.shape[0] for c in crops]
        widths = [c.shape[1] for c in crops]
        th = int(np.median(heights))
        tw = int(np.median(widths))
    else:
        th, tw = int(target[0]), int(target[1])
    out = []
    for c in crops:
        if c.shape[:2] == (th, tw):
            out.append(c)
        else:
            out.append(cv2.resize(c, (tw, th), interpolation=cv2.INTER_CUBIC))
    return out


def fit_burst_to_pixels(crops: list, max_pixels: int) -> list:
    """Shrink same-size crops, keeping aspect ratio, so each has at most max_pixels.

    For callers that fuse whole images rather than plate crops (same_plate on
    /predict/plates/auto): without it a full-HD burst breaks the fusion pixel limit.

    Args:
        crops: BGR crops of one common size (see resize_burst_to_common).
        max_pixels: pixel budget per crop.

    Returns:
        The same list when it already fits, else new downscaled crops.
    """
    if not crops:
        return []
    h, w = crops[0].shape[:2]
    if h * w <= max_pixels:
        return list(crops)
    f = math.sqrt(max_pixels / (h * w))
    th, tw = max(1, int(h * f)), max(1, int(w * f))
    return [cv2.resize(c, (tw, th), interpolation=cv2.INTER_AREA) for c in crops]


def select_burst_window(crops: list, max_frames: int) -> list:
    """Cap a burst to max_frames evenly spaced crops (keeps first and last).

    Args:
        crops: BGR crops in time order.
        max_frames: most crops to keep.

    Returns:
        Up to max_frames crops.
    """
    n = len(crops)
    if n <= max_frames:
        return list(crops)
    idx = np.linspace(0, n - 1, max_frames).round().astype(int)
    return [crops[i] for i in idx]
