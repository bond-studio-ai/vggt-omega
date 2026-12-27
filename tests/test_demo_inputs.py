import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from demo_inputs import list_input_paths, prepare_uploads


class DemoInputsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(directory.name)

    def image(self, folder, name, data):
        directory = Path(folder)
        directory.mkdir(exist_ok=True)
        path = directory / name
        path.write_bytes(data)
        return path.resolve()

    def test_duplicate_basename_and_video_staging_preserve_model_order(self):
        first = self.image("first", "view.png", b"one")
        second = self.image("second", "view.png", b"two")
        also_video_name = self.image("third", "000000.png", b"three")

        with patch("demo_inputs.cv2.VideoCapture") as capture, patch("demo_inputs.cv2.imwrite") as imwrite:
            video = capture.return_value
            video.isOpened.return_value = True
            video.get.return_value = 4
            video.read.side_effect = ((True, index) for index in range(100))
            imwrite.side_effect = lambda path, frame: Path(path).write_bytes(str(frame).encode()) > 0

            target, gallery = prepare_uploads("video.mp4", [first, str(second), {"path": str(also_video_name)}], 2, max_frames=5)

        self.assertEqual([Path(path).read_bytes() for path in gallery], [b"one", b"two", b"three", b"0", b"2"])
        self.assertEqual(list_input_paths(target, 5), gallery)
        self.assertEqual(video.read.call_count, 3)
        video.release.assert_called_once_with()
        with self.assertRaisesRegex(ValueError, "limit of 4 frames"):
            list_input_paths(target, 4)

    def test_excess_images_fail_before_staging(self):
        with self.assertRaisesRegex(ValueError, "exceeds the 2-frame limit"):
            prepare_uploads(None, ["one.png", "two.png", "three.png"], max_frames=2)
        self.assertFalse(Path("demo_outputs").exists())

    def test_rejected_upload_clears_previous_gallery_and_reconstruction_target(self):
        from demo_gradio import update_gallery_on_upload

        image = self.image("previous", "view.png", b"previous upload")
        _, target, gallery, _ = update_gallery_on_upload(None, [image], 1.0, max_frames=1)
        self.assertTrue(Path(target).is_dir())
        self.assertEqual(len(gallery), 1)

        model, target, gallery, message = update_gallery_on_upload(None, [image, image], 1.0, max_frames=1)
        self.assertIsNone(model)
        self.assertEqual(target, "None")
        self.assertIsNone(gallery)
        self.assertIn("exceeds the 1-frame limit", message)

    def test_frame_write_failure_releases_video_and_removes_partial_upload(self):
        with patch("demo_inputs.cv2.VideoCapture") as capture, patch("demo_inputs.cv2.imwrite", return_value=False):
            video = capture.return_value
            video.isOpened.return_value = True
            video.get.return_value = 20
            video.read.return_value = (True, object())
            with self.assertRaisesRegex(ValueError, "could not save"):
                prepare_uploads("video.mp4", [], max_frames=3)
        video.release.assert_called_once_with()
        self.assertEqual(list(Path("demo_outputs").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
