import unittest
from FlimeraData.Util.TCSPCImage import TCSPCImage
import numpy as np

"""
This script contains unit tests for methods and attributes of TCSPCImage.

The TCSPCImage object is designed to be a general object to hold time-correlated single-photon counting data, and is not
specific to the Flimera. Therefore, we can create an example object here.
"""

# The following code creates a mock TCSPC image with lifetimes increasing from 3ns to 7ns along x.
data_size = (256, 128)

i0, num_bins, bin_width = 10000, 1000, 0.0367e-9
tcspc_image = np.zeros((data_size[0], data_size[1], num_bins), dtype=np.uint16)
lifetimes = np.linspace(3e-9, 7e-9, data_size[1])

t = np.linspace(0, bin_width * num_bins, num_bins)
irf = np.zeros(num_bins)
irf[num_bins // 2 + 200] = 1

for y in range(data_size[0]):
    for x in range(data_size[1]):
        tcspc_image[y, x, :]  = np.convolve(i0 * np.exp(-t / lifetimes[x]), irf, "same").astype(np.uint16)

tcspc_image = TCSPCImage(image=tcspc_image, irf=None, t_bin_width=bin_width, pixel_width=1.01, pixel_height=2.2)

# We also create a binned version of the image to ensure the binning is working as expecting
binned_tcspc_image = tcspc_image.bin_image(2, 2, 3)

class testTCSPCImage(unittest.TestCase):
    """
    Unit tests for TCSPCImage object.
    """
    #------------------------------------------ Test properties --------------------------------------------------------
    def test_shape(self):
        self.assertEqual(tcspc_image.shape, (data_size[0], data_size[1], num_bins))

    def test_ndim(self):
        self.assertEqual(tcspc_image.ndim, 3)

    def test_dtype(self):
        self.assertEqual(tcspc_image.dtype, np.uint16)

    def test_size(self):
        self.assertEqual(tcspc_image.size, np.prod((data_size[0], data_size[1], num_bins)))

    def test_pixel_height(self):
        self.assertEqual(tcspc_image.pixel_height, 2.2)

    def test_pixel_width(self):
        self.assertEqual(tcspc_image.pixel_width, 1.01)

    def test_t_bin_width(self):
        self.assertEqual(tcspc_image.t_bin_width, bin_width)

    def test_intensity_image(self):
        # We check that the intensity image is being formed along the correct axis
        self.assertEqual(tcspc_image.intensity_image.shape, data_size)

    # ------------------------------------------ Test Methods ---------------------------------------------------------
    def test_binned_image_shape(self):
        self.assertEqual(binned_tcspc_image.shape, (data_size[0] // 2, data_size[1] // 2, num_bins // 3))

    def test_binned_dimensions(self):
        # This unit test checks that the metadata detailing the dimensions in the binned image is correct
        self.assertEqual(binned_tcspc_image.pixel_width, 2 * 1.01)
        self.assertEqual(binned_tcspc_image.pixel_height, 2 * 2.2)
        self.assertEqual(binned_tcspc_image.t_bin_width, 3 * bin_width)

if __name__ == "__main__":
    unittest.main()