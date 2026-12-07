import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import camera_sender
import recorder
from camera_sender import Source, fit, parse_source


class ParseSource(unittest.TestCase):
    def test_digits_are_a_camera_index(self):
        self.assertEqual(parse_source("1"), ("camera", 1, "camera:1"))

    def test_stream_name_contains_no_login_or_query(self):
        kind, _, name = parse_source("rtsp://user:secret@cam.example:554/live?token=abc")
        self.assertEqual((kind, name), ("url", "url:cam.example:554/live"))

    def test_missing_file_is_reported(self):
        with self.assertRaises(SystemExit):
            parse_source("no_such_file.mp4")


class Frames(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def test_wide_frames_shrink_to_640_keeping_their_shape(self):
        self.assertEqual(fit(np.zeros((720, 1280, 3), np.uint8), None, None).shape[:2], (360, 640))

    def test_requested_size_is_used(self):
        self.assertEqual(fit(np.zeros((720, 1280, 3), np.uint8), 320, 240).shape[:2], (240, 320))

    def test_image_folder_plays_to_the_end_and_stops(self):
        for i in range(3):
            cv2.imwrite(str(self.dir / f"{i}.png"), np.full((48, 64, 3), i * 50, np.uint8))
        s = Source("folder", self.dir, None, None, 20, False)
        s.start()
        seen = 0
        with self.assertRaises(SystemExit) as end:
            while True:
                s.newest()
                seen += 1
        self.assertEqual((seen, str(end.exception)), (3, "end of recording"))


    def test_space_saves_a_photo_and_never_overwrites_an_old_one(self):
        (self.dir / "photo_001.png").write_bytes(b"old")
        source = mock.Mock(newest=lambda: (0.0, np.zeros((48, 64, 3), np.uint8)))
        with mock.patch.multiple(camera_sender.cv2, imshow=mock.Mock(), waitKey=mock.Mock(side_effect=[ord(" "), ord(" "), ord("q")]),
                                 getWindowProperty=mock.Mock(return_value=1)):
            camera_sender.take_photos(source, self.dir)
        self.assertEqual((self.dir / "photo_001.png").read_bytes(), b"old")
        self.assertEqual(len(list(self.dir.glob("*.png"))), 3)


class Recording(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def test_depth_is_saved_as_millimetres_next_to_frame_and_json(self):
        r = recorder.Recorder(self.dir)
        r.add(b"jpeg bytes", np.array([[1.234, 0.0], [np.nan, 99.0]], np.float32), dict(source="camera:0"))
        r.close()
        depth = cv2.imread(str(r.dir / "depth/000000.png"), cv2.IMREAD_UNCHANGED)
        self.assertEqual(depth.dtype, np.uint16)
        self.assertEqual(depth.tolist(), [[1234, 0], [0, 65535]])
        self.assertEqual((r.dir / "rgb/000000.jpg").read_bytes(), b"jpeg bytes")
        self.assertEqual(json.loads((r.dir / "json/000000.json").read_text()), dict(frame=0, source="camera:0"))

    def test_refuses_to_record_inside_the_repo(self):
        with self.assertRaises(SystemExit):
            recorder.Recorder(recorder.REPO / "recordings")

    def test_photos_are_refused_inside_the_repo_before_the_camera_opens(self):
        argv = ["camera_sender.py", "--photos", str(recorder.REPO / "live" / "photos")]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(camera_sender, "Source") as source:
            with self.assertRaises(SystemExit):
                camera_sender.main()
        source.assert_not_called()

    def test_default_folders_are_outside_the_repo(self):
        for folder in (recorder.DEFAULT_DIR, recorder.DATA_DIR / "calibration_photos"):
            self.assertEqual(recorder.outside_repo(folder), folder)

    def test_stops_when_the_drive_is_nearly_full(self):
        with mock.patch.object(recorder.shutil, "disk_usage", return_value=mock.Mock(free=10**9)):
            r = recorder.Recorder(self.dir)
            r.add(b"x", np.ones((2, 2), np.float32), {})
            r.close()
        self.assertEqual(r.status(), "recording stopped")
        self.assertEqual(list((r.dir / "rgb").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
