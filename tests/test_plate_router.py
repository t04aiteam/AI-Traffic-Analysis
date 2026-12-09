"""Routing rules for /predict/plates/auto, written before the router.

Failure modes this file pins down (crop read first, whole image as fallback):
1. Close-up: the plate detector's crop reads nothing (0 of 45 front views), so the
   whole-image read answers, with fallback set.
2. Scene with a readable plate box, any vehicle count: the crop read wins, the
   expensive whole-image OCR is never run.
3. A plate box covering a large part of a 0-vehicle image (half of a 2-line plate on
   a close-up) reads plate-shaped but wrong: the whole-image read is checked and
   wins when it reads a plate.
4. 3+ vehicles and no plate box read: no whole-image retry.
5. Nothing readable anywhere: empty plate, and the whole-image read's raw text is
   returned when no plate box was found at all.
6. Several plates in one scene: `plate` is the valid read with the highest
   detector confidence; unreadable boxes stay in `plates` with `plate == ""`.
"""

from utils.plate_router import PlateRead, read_plate, route

AREA = 1000 * 500  # image area used by the tests (pixels)


def _read(plate: str, conf: float | None = None, bbox: dict | None = None) -> PlateRead:
    """Build a PlateRead with dummy engine outputs.

    Args:
        plate: cleaned plate string ('' for an unreadable box).
        conf: plate-detector confidence, None for whole-image reads.
        bbox: plate box dict, None for whole-image reads.

    Returns:
        PlateRead.
    """
    return PlateRead(
        plate=plate,
        fast={"text": plate, "confidence": 0.9},
        ppocr={"text": plate, "confidence": 0.9},
        bbox=bbox,
        detector_confidence=conf,
    )


class _Calls:
    """Records which readers the router ran."""

    def __init__(self, closeup: list, scene: list) -> None:
        """Store canned reads.

        Args:
            closeup: reads returned by the whole-image reader.
            scene: reads returned by the plate-detection reader.
        """
        self.closeup_reads, self.scene_reads, self.ran = closeup, scene, []

    def closeup(self) -> list:
        """Return canned whole-image reads and log the call.

        Returns:
            List of PlateRead.
        """
        self.ran.append("closeup")
        return self.closeup_reads

    def scene(self) -> list:
        """Return canned plate-detection reads and log the call.

        Returns:
            List of PlateRead.
        """
        self.ran.append("scene")
        return self.scene_reads


def test_closeup_crop_unreadable_reads_whole_image() -> None:
    """Close-up: the plate fills the frame, the detector's crop reads nothing, whole image answers.

    Measured 2026-12-08: crop read found the plate on 0 of 45 front-view close-ups,
    whole-image read on 45 of 45.
    """
    calls = _Calls([_read("51A01234")], [_read("", 0.4)])
    r = route(0, AREA, calls.closeup, calls.scene)
    assert (r.type, r.plate, r.fallback) == ("closeup", "51A01234", True)
    assert calls.ran == ["scene", "closeup"]


def test_no_vehicle_readable_crop_skips_whole_image() -> None:
    """Regression (speed): camera shots where the vehicle detector sees nothing went
    straight to whole-image OCR (2.56 s vs 0.53 s for the crop read, 18 of 20 andan
    shots). The crop read now goes first whatever the vehicle count."""
    box = {"x1": 1, "y1": 2, "x2": 3, "y2": 4}
    calls = _Calls([_read("99Z99999")], [_read("30A12345", 0.8, box)])
    r = route(0, AREA, calls.closeup, calls.scene)
    assert (r.type, r.plate, r.fallback) == ("scene", "30A12345", False)
    assert calls.ran == ["scene"]


def test_closeup_with_vehicle_falls_back_to_whole_image() -> None:
    """Vehicle found but no plate box read: whole-image OCR answers, fallback set."""
    calls = _Calls([_read("51A01234")], [_read("", 0.5)])
    r = route(1, AREA, calls.closeup, calls.scene)
    assert (r.type, r.plate, r.fallback) == ("closeup", "51A01234", True)
    assert calls.ran == ["scene", "closeup"]


def test_scene_with_plate_skips_whole_image_ocr() -> None:
    """Vehicle and a readable plate box: the scene read answers, no fallback."""
    box = {"x1": 1, "y1": 2, "x2": 3, "y2": 4}
    calls = _Calls([_read("99Z99999")], [_read("30A12345", 0.8, box)])
    r = route(2, AREA, calls.closeup, calls.scene)
    assert (r.type, r.plate, r.fallback) == ("scene", "30A12345", False)
    assert r.plates[0].bbox == box
    assert calls.ran == ["scene"]


def test_nothing_readable_no_box_returns_whole_image_text() -> None:
    """Review PR #4: no plate box and no whole-image plate returned type scene with
    plates=[], dropping the whole-image OCR text the server had just computed."""
    for n in (0, 1, 2):
        calls = _Calls([_read("")], [])
        r = route(n, AREA, calls.closeup, calls.scene)
        assert (r.type, r.plate, r.fallback) == ("closeup", "", True)
        assert len(r.plates) == 1 and r.plates[0].bbox is None
        assert calls.ran == ["scene", "closeup"]


def test_nothing_readable_with_boxes_reports_scene_reads() -> None:
    """Plate boxes found but unreadable, whole image unreadable: the boxes are returned."""
    box = {"x1": 1, "y1": 2, "x2": 3, "y2": 4}
    calls = _Calls([_read("")], [_read("", 0.6, box)])
    r = route(1, AREA, calls.closeup, calls.scene)
    assert (r.type, r.plate, r.fallback) == ("scene", "", False)
    assert r.plates[0].bbox == box


def test_large_box_on_vehicleless_image_is_checked_against_whole_image() -> None:
    """Review PR #4: on a close-up the detector can box half of a 2-line plate (share
    0.17-0.35 of the frame on 2.1/6.1/7.1.jpg) and a plate-shaped but wrong crop read
    would be final. A box covering >= CLOSEUP_BOX_SHARE of a 0-vehicle image gets the
    whole-image read too, and a whole-image plate wins (45/45 on close-ups)."""
    big = {"x1": 0, "y1": 0, "x2": 500, "y2": 200}  # 20% of AREA
    calls = _Calls([_read("19636NN01")], [_read("36NN01", 0.7, big)])
    r = route(0, AREA, calls.closeup, calls.scene)
    assert (r.type, r.plate, r.fallback) == ("closeup", "19636NN01", True)
    assert calls.ran == ["scene", "closeup"]


def test_large_box_kept_when_whole_image_reads_nothing() -> None:
    """Large box checked, whole image unreadable: the crop's plate is kept."""
    big = {"x1": 0, "y1": 0, "x2": 500, "y2": 200}
    calls = _Calls([_read("")], [_read("30A12345", 0.7, big)])
    r = route(0, AREA, calls.closeup, calls.scene)
    assert (r.type, r.plate, r.fallback) == ("scene", "30A12345", False)


def test_small_box_or_vehicle_present_skips_the_check() -> None:
    """Street plates are ~0.2% of the frame: no whole-image check, the speedup stays."""
    small = {"x1": 0, "y1": 0, "x2": 100, "y2": 40}  # 0.8% of AREA
    big = {"x1": 0, "y1": 0, "x2": 500, "y2": 200}
    for n, box in ((0, small), (1, big)):
        calls = _Calls([_read("99Z99999")], [_read("30A12345", 0.7, box)])
        r = route(n, AREA, calls.closeup, calls.scene)
        assert (r.type, r.plate) == ("scene", "30A12345")
        assert calls.ran == ["scene"]


def test_busy_scene_skips_whole_image_retry() -> None:
    """3+ vehicles and no plate box read: no whole-image retry, so no plate stitched from signs.

    Overhead frames (2-20 vehicles) spent 5-10 s in the retry for nothing, and whole-image
    OCR on a street joins text from different signs into plate-shaped strings.
    """
    calls = _Calls([_read("29A12345")], [_read("", 0.5)])
    r = route(3, AREA, calls.closeup, calls.scene)
    assert (r.type, r.plate, r.fallback) == ("scene", "", False)
    assert calls.ran == ["scene"]


def test_two_vehicles_still_retry_whole_image() -> None:
    """Close-ups showed up to 2 vehicles (6 of 208 needed the retry at 2), so 2 still retries."""
    calls = _Calls([_read("51A01234")], [_read("", 0.5)])
    r = route(2, AREA, calls.closeup, calls.scene)
    assert (r.type, r.plate, r.fallback) == ("closeup", "51A01234", True)
    assert calls.ran == ["scene", "closeup"]


def test_best_plate_is_highest_confidence_valid_read() -> None:
    """Several valid reads: the most confident plate box wins."""
    reads = [_read("", 0.95), _read("30A12345", 0.6), _read("51G67890", 0.7)]
    r = route(3, AREA, lambda: [], lambda: reads)
    assert r.plate == "51G67890"
    assert [p.plate for p in r.plates] == ["", "30A12345", "51G67890"]


# Regression, staging eval 2026-12-07: on close-up 32.1.jpg the vehicle detector fired,
# the plate detector boxed the "330mm" size label, PP-OCR read "330mm" (no plate) and
# fast-plate-ocr, which always emits plate-shaped text, said "33O10110" at 0.51.
# That garbage won over the correct whole-image read (19CD23456).
def test_fast_only_low_confidence_is_not_a_plate() -> None:
    """Regression (32.1.jpg): fast-plate-ocr alone below 0.9 is not a plate."""
    fast = {"text": "33O10110", "confidence": 0.51}
    assert read_plate(fast, {"text": "330mm", "confidence": 1.0}) == ""


def test_fast_only_high_confidence_is_kept() -> None:
    """fast-plate-ocr alone at or above 0.9 is kept."""
    fast = {"text": "51A01234", "confidence": 0.99}
    assert read_plate(fast, {"text": "", "confidence": 0.0}) == "51A01234"


def test_ppocr_plate_wins_regardless_of_fast_confidence() -> None:
    """A valid PP-OCR plate wins whatever fast-plate-ocr says."""
    fast = {"text": "19636NN1", "confidence": 0.3}
    assert read_plate(fast, {"text": "19-636-NN-01", "confidence": 0.98}) == "19636NN01"
