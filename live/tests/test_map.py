import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import live_map
from live_map import MapPanel, camera_from_fov, load_camera

IMG, DEPTH = np.zeros((480, 640, 3), np.uint8), np.ones((480, 640), np.float32)


def at(x, z):
    T = np.eye(4)
    T[[0, 2], 3] = x, z
    return T


class ScriptedTracker:
    """Stands in for cuVSLAM and returns the given poses in order."""

    def __init__(self, poses):
        self.poses = poses
        self.K, self.dist = camera_from_fov(60, 640, 480)

    def track(self, *_):
        return self.poses.pop(0)

    locate = live_map.Tracker.locate


def play(poses, people=(), times=None):
    poses = list(poses)
    panel = MapPanel(lambda w, h: ScriptedTracker(poses))
    for i in range(len(poses)):
        panel.update(IMG, DEPTH, list(people), times[i] if times else 100 + i * 0.1)
    return panel


class MapPanelTest(unittest.TestCase):
    def test_path_follows_the_poses(self):
        panel = play([at(0, 0), at(0, 0.1), at(0, 0.2)])
        self.assertAlmostEqual(panel.length(), 0.2)
        self.assertEqual(panel.state, "tracking")

    def test_impossible_jump_is_dropped_and_tracking_continues(self):
        panel = play([at(0, 0), at(0, 0.1), at(5, 9), at(5, 9.1)])
        self.assertEqual(panel.jumps, 1)
        np.testing.assert_allclose(panel.pose[[0, 2], 3], [0, 0.2], atol=1e-9)

    def test_lost_frames_continue_from_the_last_position(self):
        panel = play([at(0, 0), at(0, 0.1), None, at(3, 3), at(3, 3.1)])
        np.testing.assert_allclose(panel.pose[[0, 2], 3], [0, 0.2], atol=1e-9)
        self.assertEqual(len(panel.segments), 2)

    def test_pause_in_the_stream_does_not_move_the_camera(self):
        panel = play([at(0, 0), at(0, 0.1), at(0, 0), at(0, 0.1)], times=[100, 100.1, 110, 110.1])
        np.testing.assert_allclose(panel.pose[[0, 2], 3], [0, 0.2], atol=1e-9)

    def test_person_in_the_image_centre_is_straight_ahead(self):
        panel = play([at(1, 1)], people=[((310, 230, 330, 250), 2.0)])
        np.testing.assert_allclose(panel.current[0], [1, 3], atol=1e-6)

    def test_draws_a_square_picture_of_the_requested_size(self):
        self.assertEqual(play([at(0, 0), at(0, 0.1)]).draw(480).shape, (480, 480, 3))


class CameraFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "camera.yaml"
        self.path.write_text("image_width: 640\nimage_height: 480\nfx: 600\nfy: 610\ncx: 320\ncy: 240\ndistortion: [0.1, 0, 0, 0, 0]\n")

    def test_intrinsics_scale_with_the_frame_size(self):
        K, dist = load_camera(self.path, 320, 240)
        self.assertEqual((K[0, 0], K[1, 1], K[0, 2], K[1, 2]), (300, 305, 160, 120))
        self.assertEqual(dist[0], 0.1)

    def test_other_aspect_ratio_is_refused(self):
        with self.assertRaises(SystemExit):
            load_camera(self.path, 640, 360)


if __name__ == "__main__":
    unittest.main()
