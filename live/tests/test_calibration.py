import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth_calibration import SAMPLES, Calibration, fit_line, person_distance

BOX = np.array([[100, 100, 300, 400]])


def collect(calib, predicted):
    """Feed enough frames in which the person reads `predicted` metres, without waiting for the countdown."""
    calib.job["begin"] = time.monotonic() - 0.001
    for _ in range(SAMPLES):
        calib.update(np.full((480, 640), predicted, np.float32), BOX)


class FitLine(unittest.TestCase):
    def test_one_point_gives_scale_and_zero_offset(self):
        self.assertEqual(fit_line([1.0], [2.0]), (0.5, 0.0))

    def test_two_points_recover_scale_and_offset(self):
        scale, offset = fit_line([1.0, 3.0], [1.6, 5.6])
        self.assertAlmostEqual(scale, 0.5)
        self.assertAlmostEqual(offset, 0.2)

    def test_two_points_work_in_either_order(self):
        for x, y in zip(fit_line([1.0, 3.0], [1.6, 5.6]), fit_line([3.0, 1.0], [5.6, 1.6])):
            self.assertAlmostEqual(x, y)

    def test_rejects_distances_that_are_too_close(self):
        with self.assertRaises(ValueError):
            fit_line([1.0, 1.2], [2.0, 2.5])

    def test_rejects_model_that_reads_the_far_point_as_nearer(self):
        with self.assertRaises(ValueError):
            fit_line([1.0, 3.0], [4.0, 2.0])


    def test_rejects_nearly_equal_readings_that_would_give_a_huge_scale(self):
        with self.assertRaises(ValueError):
            fit_line([1.0, 3.0], [2.37, 2.51])


class StoredCalibration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "camera_scale.json"

    def make(self, size=392, source="camera:0"):
        c = Calibration(self.path, size, "model")
        c.select(source, 640, 480)
        return c

    def test_two_point_run_is_saved_and_reloaded(self):
        c = self.make()
        c.start([1.0, 3.0], 0)
        collect(c, 1.6)
        self.assertIn("2 of 2", c.status())
        collect(c, 5.6)
        again = self.make()
        self.assertAlmostEqual(again.scale, 0.5, places=4)
        self.assertAlmostEqual(again.offset, 0.2, places=4)
        np.testing.assert_allclose(again.apply(np.array([[5.6]], np.float32)), [[3.0]], rtol=1e-4)

    def test_each_source_keeps_its_own_values(self):
        for source, predicted in (("camera:0", 2.0), ("camera:1", 4.0)):
            c = self.make(source=source)
            c.start([1.0], 0)
            collect(c, predicted)
        self.assertAlmostEqual(self.make(source="camera:0").scale, 0.5)
        self.assertAlmostEqual(self.make(source="camera:1").scale, 0.25)

    def test_calibration_from_another_input_size_is_not_used(self):
        c = self.make(size=518)
        c.start([1.0], 0)
        collect(c, 2.0)
        self.assertEqual(self.make(size=392).points, 0)

    def test_old_single_value_file_is_read_as_camera_0(self):
        self.path.write_text(json.dumps(dict(scale=0.35, true_m=1.0, predicted_m=2.85, size=518, model="model", saved="x")))
        self.assertAlmostEqual(self.make(size=518).scale, 0.35)
        self.assertEqual(self.make(size=518, source="camera:1").points, 0)

    def test_failed_fit_keeps_the_previous_values(self):
        c = self.make()
        c.start([1.0], 0)
        collect(c, 2.0)
        c.start([1.0, 3.0], 0)
        collect(c, 4.0)
        collect(c, 2.0)
        self.assertIn("failed", c.status())
        self.assertAlmostEqual(c.scale, 0.5)

    def test_person_walking_during_sampling_fails_the_calibration(self):
        c = self.make()
        c.start([2.0], 0)
        c.job["begin"] = time.monotonic() - 0.001
        for d in np.linspace(1.5, 3.5, SAMPLES):
            c.update(np.full((480, 640), d, np.float32), BOX)
        self.assertIn("stand still", c.status())
        self.assertFalse(self.path.exists())

    def test_negative_offset_never_gives_negative_depth(self):
        c = self.make()
        c.scale, c.offset, c.points = 1.0, -0.5, 2
        self.assertEqual(c.apply(np.array([[0.1]], np.float32)).min(), 0)

    def test_shipped_example_file_loads(self):
        example = Path(__file__).resolve().parents[1] / "camera_scale.example.json"
        c = Calibration(example, 392, json.loads(example.read_text())["camera:0"]["640x480@392"]["model"])
        c.select("camera:0", 640, 480)
        self.assertEqual(c.points, 2)


class PersonDistance(unittest.TestCase):
    def test_uses_the_middle_of_the_box_not_the_background(self):
        depth = np.full((480, 640), 5.0, np.float32)
        depth[150:350, 130:270] = 2.0
        self.assertEqual(person_distance(depth, BOX[0]), 2.0)


if __name__ == "__main__":
    unittest.main()
