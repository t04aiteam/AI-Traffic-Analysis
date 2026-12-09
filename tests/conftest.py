"""Shared test setup.

OpenCV reads OPENCV_IO_MAX_IMAGE_PIXELS once, when cv2 is first imported, so it
must be set here, before any test module imports cv2. The test cap is 4 MP (prod
default 100 MP) so an over-cap image is a cheap 2100x2100 PNG.
"""

import os

TEST_MAX_IMAGE_PIXELS = 4_000_000
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(TEST_MAX_IMAGE_PIXELS)
