import numpy as np

from utils.sr import RealESRGANSR


class _RecordingUpsampler:
    def __init__(self) -> None:
        self.seen: list[np.ndarray] = []

    def enhance(self, img: np.ndarray, outscale: int) -> tuple[np.ndarray, str]:
        self.seen.append(img.copy())
        return np.repeat(np.repeat(img, outscale, axis=0), outscale, axis=1), "RGB"


def _engine(upsampler: _RecordingUpsampler) -> RealESRGANSR:
    engine = RealESRGANSR.__new__(RealESRGANSR)
    engine.scale = 2
    engine._upsampler = upsampler
    return engine


def test_realesrgan_gets_bgr_and_returns_its_bgr_output() -> None:
    plate_bgr = np.zeros((4, 6, 3), dtype=np.uint8)
    plate_bgr[..., 0] = 200
    upsampler = _RecordingUpsampler()

    out = _engine(upsampler).enhance(plate_bgr)

    np.testing.assert_array_equal(upsampler.seen[0], plate_bgr)
    assert out.shape == (8, 12, 3)
    assert (out[..., 0] == 200).all() and (out[..., 2] == 0).all()
