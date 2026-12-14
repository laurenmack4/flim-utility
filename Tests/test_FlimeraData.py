"""
This module contains unit tests for FlimeraData.FlimeraData. We use the test data in the repository to run these tests.
"""
import unittest
import sys
sys.path.append("../FlimeraData")

from FlimeraData import FlimeraData

file_path = "../Notebooks/Example Data/IRFCalibrationData.H5"

def initialise_dataset_invalid_portion_wrong_specifier_type():
    """Attempt to load a FlimeraData dataset with an invalid portion specifier type."""
    return FlimeraData.FlimeraData(file_path=file_path, portion=1)

def initialise_dataset_invalid_portion_wrong_specifiers():
    """Attempt to load a FlimeraData dataset with an invalid portion specifier (first index < 0)."""
    return FlimeraData.FlimeraData(file_path=file_path, portion=(-1, 1))

def initialise_dataset_invalid_portion_range():
    """Attempt to load a FlimeraData dataset with an invalid portion range (second index < first index)"""
    return FlimeraData.FlimeraData(file_path=file_path, portion=(0.5, 0.4))

class TestFlimeraData(unittest.TestCase):
    def test_wrong_portion_specifier_type(self):
        """This test ensures that we hit a ValueError if we don't supply a tuple for the portion."""
        self.assertRaises(ValueError, initialise_dataset_invalid_portion_wrong_specifier_type)

    def test_invalid_portion_specifiers(self):
        """This test ensures that we hit a ValueError if the portion indices are outside the valid range."""
        self.assertRaises(ValueError, initialise_dataset_invalid_portion_wrong_specifiers)

    def test_invalid_portion_specifier_range(self):
        """This test ensures that we hit a ValueError if portion[1] < portion[0]."""
        self.assertRaises(ValueError, initialise_dataset_invalid_portion_range)

    def test_no_portion(self):
        """Check we can load a file with no portion specified."""
        data = FlimeraData.FlimeraData(file_path=file_path, portion=None)
        self.assertEqual(data.portion, (0, 1))

    def test_valid_portion(self):
        """Check we can load a file with a valid portion specified."""
        data = FlimeraData.FlimeraData(file_path=file_path, portion=(0, 0.25))
        self.assertEqual(data.portion, (0, 0.25))