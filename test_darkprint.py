import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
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


class CommandLineTests(unittest.TestCase):
    def test_prints_dark_input_and_skips_light_input(self):
        script = Path(__file__).resolve().with_name("darkprint.py")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dark = np.full((32, 32, 3), 20, dtype=np.uint8)
            dark[12:20, 12:20] = 240
            light = 255 - dark
            self.assertTrue(cv2.imwrite(str(root / "dark.png"), dark))
            self.assertTrue(cv2.imwrite(str(root / "light.png"), light))

            result = subprocess.run(
                [sys.executable, "-X", "utf8", script, "dark.png", "light.png", "-o", "prints"],
                cwd=root, capture_output=True, encoding="utf-8",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            output = root / "prints" / "dark_print.png"
            self.assertEqual(list(output.parent.iterdir()), [output])
            printed = cv2.imread(str(output))
            self.assertIsNotNone(printed)
            self.assertEqual(printed.shape, dark.shape)
            self.assertTrue(np.all(printed[0, 0] >= 250))
            self.assertTrue(np.all(printed[16, 16] <= 10))
            for name, original in [("dark.png", dark), ("light.png", light)]:
                np.testing.assert_array_equal(cv2.imread(str(root / name)), original)

    def test_save_failure_reports_error_and_processes_next_image(self):
        script = Path(__file__).resolve().with_name("darkprint.py")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dark = np.zeros((32, 32, 3), dtype=np.uint8)
            for name in ("first.png", "next.png"):
                self.assertTrue(cv2.imwrite(str(root / name), dark))
            (root / "first_print.png").mkdir()

            result = subprocess.run(
                [sys.executable, "-X", "utf8", script, "first.png", "next.png"],
                cwd=root, capture_output=True, encoding="utf-8",
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("保存できません: first.png -> first_print.png", result.stderr)
            self.assertNotIn("first_print.png", result.stdout)
            self.assertTrue((root / "first_print.png").is_dir())
            self.assertTrue((root / "next_print.png").is_file())

    def test_output_name_collision_preserves_both_inputs(self):
        script = Path(__file__).resolve().with_name("darkprint.py")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = [root / "a.png", root / "a_print.png"]
            for index, path in enumerate(inputs):
                image = np.zeros((32, 32, 3), dtype=np.uint8)
                image[index * 8:index * 8 + 4, :4] = 255
                self.assertTrue(cv2.imwrite(str(path), image))
            originals = [path.read_bytes() for path in inputs]

            result = subprocess.run(
                [sys.executable, "-X", "utf8", script, *inputs], cwd=root, capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual([path.read_bytes() for path in inputs], originals)
            for path, y in [("a_print_2.png", 0), ("a_print_print.png", 8)]:
                printed = cv2.imread(str(root / path))
                self.assertIsNotNone(printed)
                self.assertTrue(np.all(printed[y, 0] <= 10))
                self.assertTrue(np.all(printed[31, 31] >= 250))

    def test_output_links_to_input_are_preserved(self):
        script = Path(__file__).resolve().with_name("darkprint.py")
        for link in (os.link, os.symlink):
            with self.subTest(link=link.__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "dark.png"
                image = np.zeros((32, 32, 3), dtype=np.uint8)
                self.assertTrue(cv2.imwrite(str(source), image))
                original = source.read_bytes()
                output_dir = root / "prints"
                output_dir.mkdir()
                alias = output_dir / "dark_print.png"
                try:
                    link(source, alias)
                except (OSError, NotImplementedError) as exc:
                    self.skipTest(f"リンクを作成できません: {exc}")

                result = subprocess.run(
                    [sys.executable, "-X", "utf8", script, source, "-o", output_dir],
                    cwd=root, capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(alias.samefile(source))
                self.assertEqual(source.read_bytes(), original)
                printed = cv2.imread(str(output_dir / "dark_print_2.png"))
                self.assertIsNotNone(printed)
                self.assertTrue(np.all(printed >= 250))
