import unittest

import numpy as np

from darkprint import is_dark_mode


class DarkModeTests(unittest.TestCase):
    def test_dark_image(self):
        lightness = np.full((10, 10), 10, dtype=np.float32)
        self.assertTrue(is_dark_mode(lightness))

    def test_light_image(self):
        lightness = np.full((10, 10), 90, dtype=np.float32)
        self.assertFalse(is_dark_mode(lightness))

    def test_dark_majority_with_light_border(self):
        lightness = np.full((10, 10), 90, dtype=np.float32)
        lightness[1:-1, 1:-1] = 10
        self.assertFalse(is_dark_mode(lightness))
