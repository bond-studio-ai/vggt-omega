import asyncio
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr
import numpy as np
from fastapi import Request
from gradio.data_classes import PredictBodyInternal
from PIL import Image

import demo_gradio
from vggt_omega.utils.geometry import unproject_depth_map_to_point_map


class DemoQueueTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        demo = demo_gradio.build_ui(None, 250).queue(max_size=20)
        self.addCleanup(demo.close)
        self.queue = demo._queue
        self.queue.set_server_app(demo.app)
        self.queue.start()
        self.addCleanup(self.queue._cancel_asyncio_tasks)
        self.addCleanup(self.queue.close)
        self.functions = {fn.api_name: fn for fn in demo.fns.values()}

        directory = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(directory.name)
        source = tempfile.TemporaryDirectory(dir=self.functions["partial"].inputs[0].GRADIO_CACHE)
        self.addCleanup(source.cleanup)
        image = Path(source.name) / "view.png"
        Image.new("RGB", (4, 4)).save(image)
        self.image = {"path": str(image), "meta": {"_type": "gradio.FileData"}}
        self.completed = {}
        self.settings = [None, 20, False, False, True, False, 1000]

    async def enqueue(self, name, data, session="gallery"):
        fn = self.functions[name]
        request = Request(
            {
                "type": "http",
                "method": "POST",
                "scheme": "http",
                "server": ("test", 80),
                "path": "/gradio_api/queue/join",
                "headers": [],
                "query_string": b"",
            }
        )
        body = PredictBodyInternal(fn_index=fn._id, session_hash=session, data=data)
        ok, event, _ = await self.queue.push(body, request, None)
        self.assertTrue(ok)
        return event

    async def result(self, event, session="gallery"):
        async def wait():
            messages = self.queue.pending_messages_per_session[session]
            while event not in self.completed:
                while not messages.empty():
                    message = messages.get_nowait()
                    if message.msg.value == "process_completed":
                        self.completed[message.event_id] = message
                await asyncio.sleep(0.01)
            return self.completed.pop(event)

        return await asyncio.wait_for(wait(), timeout=10)

    async def test_resampling_discards_late_output_and_another_session_stays_independent(self):
        entered, release = threading.Event(), threading.Event()

        def run(*args):
            entered.set()
            if not release.wait(10):
                raise TimeoutError("test did not release model")
            return {"images": np.array([1])}

        with (
            patch.object(demo_gradio, "run_model", run),
            patch.object(demo_gradio, "predictions_to_glb") as render,
        ):
            render.return_value.export.side_effect = lambda file_obj: Path(file_obj).write_bytes(b"model")
            await self.result(await self.enqueue("partial", [None, [self.image], 1, None]))
            old = next(Path("demo_outputs").iterdir())
            inference = await self.enqueue("reconstruct", self.settings)
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                resampled = await self.result(await self.enqueue("partial_2", [None, [self.image], 2, None]))
                self.assertIn("Kept 1", resampled.output["data"][-1])
                self.assertTrue(old.exists())
            finally:
                release.set()
            self.assertEqual((await self.result(inference)).output["data"], [gr.skip(), gr.skip()])
            self.assertFalse(old.exists())
            await self.result(await self.enqueue("reconstruct", self.settings))
            self.assertEqual(
                (await self.result(await self.enqueue("update_visualization", self.settings))).output["data"][1],
                "Visualization updated.",
            )
            other = await self.enqueue("update_visualization", self.settings, session="other")
            self.assertIsNone((await self.result(other, session="other")).output["data"][0])
            await self.result(await self.enqueue("lambda", [None]))
            self.assertFalse(list(Path("demo_outputs").iterdir()))

    async def test_controls_wait_for_inference_and_retry_replaces_all_renders(self):
        entered, release = threading.Event(), threading.Event()
        attempts = iter([1, ValueError("failed inference"), 3])

        def run(*args):
            entered.set()
            if not release.wait(10):
                raise TimeoutError("test did not release model")
            attempt = next(attempts)
            if isinstance(attempt, Exception):
                raise attempt
            return {"images": np.array([attempt])}

        with (
            patch.object(demo_gradio, "run_model", run),
            patch.object(demo_gradio, "predictions_to_glb") as render,
        ):

            def export(predictions, **kwargs):
                return SimpleNamespace(
                    export=lambda file_obj: Path(file_obj).write_bytes(predictions["images"].tobytes())
                )

            render.side_effect = export
            await self.result(await self.enqueue("partial_1", [None, [self.image], 1, None]))
            inference = await self.enqueue("reconstruct", self.settings)
            self.assertTrue(await asyncio.to_thread(entered.wait, 5))
            alternate = [None, 30, *self.settings[2:]]
            update = await self.enqueue("update_visualization", alternate)
            release.set()
            self.assertTrue((await self.result(inference)).success)
            self.assertTrue((await self.result(update)).success)
            cached = await self.result(await self.enqueue("update_visualization", alternate))
            old_file = Path(cached.output["data"][0]["path"])
            self.assertEqual(render.call_count, 2)
            failure = await self.result(await self.enqueue("reconstruct", self.settings))
            self.assertFalse(failure.success)
            empty = await self.result(await self.enqueue("update_visualization", alternate))
            self.assertIsNone(empty.output["data"][0])
            self.assertTrue((await self.result(await self.enqueue("reconstruct", self.settings))).success)
            new = await self.result(await self.enqueue("update_visualization", alternate))
            self.assertNotEqual(old_file.read_bytes(), Path(new.output["data"][0]["path"]).read_bytes())
            [predictions] = Path("demo_outputs").rglob("predictions.npz")
            predictions.unlink()
            missing = await self.result(await self.enqueue("update_visualization", alternate))
            self.assertIsNone(missing.output["data"][0])

    async def test_example_replaces_a_delayed_upload_and_clear_invalidates_a_render(self):
        # Examples feed the same upload listeners as a user-selected video.
        session = demo_gradio.DemoSession()
        started, release = threading.Event(), threading.Event()

        def delay(*args):
            started.set()
            if not release.wait(10):
                raise TimeoutError("test did not release upload")
            return demo_gradio.update_gallery_on_upload(*args)

        upload = asyncio.create_task(session.prepare(delay, None, [self.image], 1))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 5))
            video = Path(demo_gradio.__file__).parent / demo_gradio.desert_road_video
            result = await session.prepare(demo_gradio.update_gallery_on_upload, str(video), [], 1)
            self.assertGreater(len(result[2]), 0)
        finally:
            release.set()
        self.assertEqual(await upload, gr.skip())
        self.assertEqual(len(list(Path("demo_outputs").iterdir())), 1)

        started.clear()
        release.clear()

        def delayed_render(directory):
            started.set()
            if not release.wait(10):
                raise TimeoutError("test did not release render")
            self.assertTrue(Path(directory).is_dir())
            return "old.glb", "old result"

        await session.reconstruct(lambda directory: {}, lambda directory, predictions: ("result.glb", "done"))
        render = asyncio.create_task(session.visualize(delayed_render))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 5))
            session.clear()
        finally:
            release.set()
        self.assertEqual(await render, gr.skip())
        self.assertIsNone((await session.visualize(delayed_render))[0])

    async def test_replacing_gallery_between_button_and_followup_cancels_both_actions(self):
        await self.result(await self.enqueue("partial", [None, [self.image], 1, None]))
        await self.result(await self.enqueue("clear_model3d", [None]))
        await self.result(await self.enqueue("update_visual_log", [None]))
        await self.result(await self.enqueue("partial_2", [None, [self.image], 2, None]))
        with patch.object(demo_gradio, "run_model") as predict:
            for name, data in (("update_log", [None]), ("reconstruct", self.settings),
                               ("update_visualization", self.settings)):
                result = await self.result(await self.enqueue(name, data))
                self.assertTrue(result.success)
                self.assertEqual(result.output["data"][0], gr.skip())
            predict.assert_not_called()

    async def test_initial_export_is_retryable_from_saved_predictions(self):
        await self.result(await self.enqueue("partial", [None, [self.image], 1, None]))
        with (
            patch.object(demo_gradio, "run_model", return_value={"images": np.array([1])}) as predict,
            patch.object(demo_gradio, "predictions_to_glb") as render,
        ):
            def fail(file_obj):
                Path(file_obj).write_bytes(b"partial")
                raise ValueError("failed initial export")

            render.return_value.export.side_effect = fail
            self.assertFalse((await self.result(await self.enqueue("reconstruct", self.settings))).success)
            self.assertFalse(list(Path("demo_outputs").rglob("*.glb")))
            render.return_value.export.side_effect = lambda file_obj: Path(file_obj).write_bytes(b"complete")
            retry = await self.result(await self.enqueue("update_visualization", self.settings))
            self.assertEqual(Path(retry.output["data"][0]["path"]).read_bytes(), b"complete")
            predict.assert_called_once()

    async def test_interrupted_export_is_not_cached_and_can_be_retried(self):
        await self.result(await self.enqueue("partial", [None, [self.image], 1, None]))
        with (
            patch.object(demo_gradio, "run_model", return_value={"images": np.array([1])}),
            patch.object(demo_gradio, "predictions_to_glb") as render,
        ):

            def save(file_obj):
                Path(file_obj).write_bytes(b"complete")

            def partial(file_obj):
                Path(file_obj).write_bytes(b"truncated")
                raise ValueError("failed export")

            render.return_value.export.side_effect = save
            self.assertTrue((await self.result(await self.enqueue("reconstruct", self.settings))).success)
            alternate = [None, 30, *self.settings[2:]]
            render.return_value.export.side_effect = partial
            self.assertFalse((await self.result(await self.enqueue("update_visualization", alternate))).success)
            render.return_value.export.side_effect = save
            retry = await self.result(await self.enqueue("update_visualization", alternate))
            self.assertEqual(Path(retry.output["data"][0]["path"]).read_bytes(), b"complete")
            self.assertEqual(render.call_count, 3)


class GeometryTest(unittest.TestCase):
    def test_depth_with_and_without_channel_uses_world_coordinates(self):
        depth = np.array([[[4.0, 6.0]]])
        extrinsic = np.array([[[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 2]]])
        intrinsic = np.diag([2, 2, 1])[None]
        for shape in (depth, depth[..., None]):
            world = unproject_depth_map_to_point_map(shape, extrinsic, intrinsic)
            np.testing.assert_allclose(world, [[[[-1, 0, 2], [2, 0, 4]]]])
