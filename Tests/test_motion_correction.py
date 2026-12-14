import unittest

import numpy as np

from FlimeraData.FlimeraData import FlimeraData, TIME_BIN_WIDTH_KEY, FRAME_RATE_KEY


def make_dataset():
    data = FlimeraData.__new__(FlimeraData)
    data.log = False
    data._magnification = 1
    data._metadata = {FRAME_RATE_KEY: [1], TIME_BIN_WIDTH_KEY: [1.0]}
    data._markers = np.array([15, 2, 2, 15, 15, 2, 2, 15, 15, 2, 2, 15], dtype=np.uint8)
    data._x_positions = np.array([0, 10, 10, 0, 0, 20, 20, 0, 0, 30, 30, 0], dtype=np.uint8)
    data._y_positions = np.array([0, 30, 30, 0, 0, 40, 40, 0, 0, 50, 50, 0], dtype=np.uint8)
    data._micro_times = np.array([0, 5, 5, 0, 0, 5, 5, 0, 0, 5, 5, 0], dtype=np.uint16)
    data._frame_starts = np.array([0, 4, 8])
    data._num_frames = 3
    data._timing_calibration = None
    data._dead_pixel_map = None
    data._irf = None
    return data


class TestMotionCorrection(unittest.TestCase):
    def test_tcspc_image_without_optional_filters(self):
        data = make_dataset()

        image = data.generate_TCSPC_image(frame_range=(0, 2))

        self.assertEqual(image.intensity_image.sum(), 4)
        self.assertEqual(image.intensity_image[30, 10], 2)
        self.assertEqual(image.intensity_image[40, 20], 2)

    def test_hot_pixel_removal_excludes_only_flagged_photons(self):
        data = make_dataset()
        intensity_image = np.full((127, 192), 10)
        intensity_image[30, 10] = 100
        data.generate_intensity_image = lambda **kwargs: intensity_image

        original_markers = data.markers.copy()
        image = data.generate_TCSPC_image(
            frame_range=(0, 2),
            remove_hot_pixels=True,
        )

        self.assertEqual(image.intensity_image.sum(), 2)
        self.assertEqual(image.intensity_image[40, 20], 2)
        np.testing.assert_array_equal(data.markers, original_markers)

    def test_motion_correction_shifts_events_without_mutating_source(self):
        data = make_dataset()
        original_y_positions = data.y_positions.copy()
        original_micro_times = data.micro_times.copy()
        velocity = 2 * data.pixel_height * 1e-6

        image = data.generate_motion_corrected_TCSPC_image(
            velocity=velocity,
            frame_range=(0, 2),
            remove_hot_pixels=False,
        )

        self.assertEqual(image.intensity_image[28, 10], 2)
        self.assertEqual(image.intensity_image[40, 20], 2)
        self.assertEqual(image.intensity_image.sum(), 4)
        np.testing.assert_array_equal(data.y_positions, original_y_positions)
        np.testing.assert_array_equal(data.micro_times, original_micro_times)


if __name__ == "__main__":
    unittest.main()
