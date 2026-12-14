"""
Unit tests for methods/classes associated with lifetime fitting.
"""

import unittest

from FlimeraData.Util.LifetimeFitting import Bound

def initialise_bounds_lower_invalid():
    return Bound(lower=2, upper=1)

def initialise_bounds_upper_invalid():
    return Bound(lower=1, upper=0)


class TestBounds(unittest.TestCase):
    def test_initialise_bounds_invalid(self):
        """Unit test that ensures we raise an exception if we specify invalid fit bounds."""
        self.assertRaises(AssertionError, initialise_bounds_lower_invalid)