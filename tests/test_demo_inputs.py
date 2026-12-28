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
        self.assertIsNone(target)
        self.assertIsNone(gallery)
        self.assertIn("exceeds the 1-frame limit", message)

    def test_reconstruction_and_visualization_reject_non_uploads(self):
        import gradio as gr
        from demo_gradio import gradio_demo, update_visualization

        outside = self.image("outside", "sample.png", b"unchanged").parent
        root = Path("demo_outputs").resolve()
        root.mkdir()
        (root / "input_images_link").symlink_to(outside, target_is_directory=True)
        for path in (outside, root, root / "input_images_link", root / ".." / "outside"):
            with self.subTest(path=path), patch("demo_gradio.run_model") as run, patch("demo_gradio.np.load") as load:
                with self.assertRaises(ValueError):
                    list_input_paths(str(path), 5)
                with self.assertRaises(gr.Error):
                    gradio_demo(str(path), None, 250)
                self.assertIsNone(update_visualization(str(path), 20, False, False, True, False, 1000)[0])
                run.assert_not_called()
                load.assert_not_called()

    def test_upload_rejects_links_in_inputs_and_outputs(self):
        from demo_gradio import glb_path
        from demo_inputs import upload_child, upload_directory

        source = self.image("sample", "sample.png", b"data")
        target, paths = prepare_uploads(None, [source])
        folder = upload_directory(target)
        scene = Path(glb_path(target, 20, False, False, True, False, 1000))
        self.assertEqual(scene.parent, folder)
        scene.symlink_to(source)
        with self.assertRaises(ValueError):
            glb_path(target, 20, False, False, True, False, 1000)
        (folder / "predictions.npz").symlink_to(source)
        with self.assertRaises(ValueError):
            upload_child(folder, "predictions.npz")
        Path(paths[0]).unlink()
        Path(paths[0]).symlink_to(source)
        with self.assertRaises(ValueError):
            list_input_paths(target, 5)
        Path(paths[0]).unlink()
        (folder / "images").rmdir()
        (folder / "images").symlink_to(source.parent, target_is_directory=True)
        with self.assertRaises(ValueError):
            list_input_paths(target, 5)

    def test_output_root_cannot_be_a_symlink(self):
        source = self.image("sample", "sample.png", b"data")
        Path("demo_outputs").symlink_to(source.parent, target_is_directory=True)
        with self.assertRaises(ValueError):
            prepare_uploads(None, [source])
        self.assertEqual(list(source.parent.iterdir()), [source])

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


class DemoStateTest(unittest.TestCase):
    def test_gradio_keeps_upload_target_out_of_client_parameters(self):
        from demo_gradio import build_ui

        demo = build_ui(None, 250)
        self.addCleanup(demo.close)
        endpoints = demo.get_api_info()["named_endpoints"]
        for endpoint in ("/reconstruct", "/update_visualization"):
            names = {p["parameter_name"] for p in endpoints[endpoint]["parameters"]}
            self.assertIn("conf_thres", names)
            self.assertNotIn("target_dir", names)


if __name__ == "__main__":
    unittest.main()
