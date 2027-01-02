"""Own each gallery and its cached views for the lifetime of one Gradio session."""

import asyncio
import shutil
import weakref
from enum import Enum, auto
from functools import partial
from threading import Lock

import gradio as gr

from demo_inputs import upload_child, upload_directory

NO_RECONSTRUCTION = None, "No reconstruction available. Click Reconstruct first."


class Empty:
    """A fresh identity on clear also invalidates clicks made before an upload."""


class Preparing:
    """An identity for one upload, resample or example selection."""


class Phase(Enum):
    PREPARED = auto()
    RECONSTRUCTING = auto()
    PREDICTIONS_READY = auto()
    VISUALIZING = auto()


class Gallery:
    def __init__(self, directory: str):
        self.directory = directory
        self.phase = Phase.PREPARED
        self.worker = Lock()
        # Keep a replaced gallery alive until its last background call returns.
        weakref.finalize(self, shutil.rmtree, upload_directory(directory), ignore_errors=True)

    def reconstruct(self, predict, render, settings):
        # A retry invalidates every view derived from the previous predictions,
        # even when the user requests exactly the same visualization settings.
        self.phase = Phase.RECONSTRUCTING
        try:
            directory = upload_directory(self.directory)
            upload_child(directory, "predictions.npz").unlink(missing_ok=True)
            for path in directory.glob("scene_*.glb"):
                upload_child(directory, path.name).unlink(missing_ok=True)
            predictions = predict(self.directory)
        except Exception:
            self.phase = Phase.PREPARED
            raise
        self.phase = Phase.PREDICTIONS_READY
        return self.visualize(render, (predictions, *settings))

    def visualize(self, render, settings):
        if self.phase is not Phase.PREDICTIONS_READY:
            return NO_RECONSTRUCTION
        self.phase = Phase.VISUALIZING
        try:
            result = render(self.directory, *settings)
        except Exception:
            # A failed export can be retried against the same predictions.
            self.phase = Phase.PREDICTIONS_READY
            raise
        self.phase = Phase.PREDICTIONS_READY if result[0] else Phase.PREPARED
        return result


class DemoSession:
    def __init__(self):
        self.selection: Empty | Preparing | Gallery = Empty()
        self.submitted = None
        self.view_requested = None

    # Button clicks and their continuations are distinct queue events.
    # Keep only a weak reference so an abandoned click cannot pin uploads.
    def start_submit(self):
        self.submitted = weakref.ref(self.selection)

    def submit_is_current(self):
        return self.submitted is None or self.submitted() is self.selection

    def start_visualization(self):
        self.view_requested = weakref.ref(self.selection)

    def clear(self):
        self.selection = Empty()

    async def prepare(self, prepare, *inputs):
        revision = self.selection = Preparing()

        def stage():
            _, directory, paths, log = prepare(*inputs)
            return Gallery(directory) if directory else Empty(), paths, log

        try:
            gallery, paths, log = await asyncio.to_thread(stage)
        except Exception:
            if self.selection is not revision:
                return gr.skip()
            self.clear()
            raise
        if self.selection is not revision:
            return gr.skip()
        self.selection = gallery
        return None, self, paths, log

    async def reconstruct(self, predict, render, *settings):
        current = self.submit_is_current()
        self.submitted = None
        if not current:
            return gr.skip()
        gallery = self.selection
        if not isinstance(gallery, Gallery):
            raise gr.Error("Please upload images or a video first.")
        return await self._publish(gallery, partial(gallery.reconstruct, predict, render, settings))

    async def visualize(self, render, *settings):
        request, self.view_requested = self.view_requested, None
        if request is not None and request() is not self.selection:
            return gr.skip()
        gallery = self.selection
        if not isinstance(gallery, Gallery):
            return NO_RECONSTRUCTION
        return await self._publish(gallery, partial(gallery.visualize, render, settings))

    async def _publish(self, gallery: Gallery, operation):
        def execute():
            # Hold the lock in the worker. Cancelling an await does not stop a
            # running model or release its files to another reconstruction.
            with gallery.worker:
                if self.selection is gallery:
                    return operation()

        try:
            result = await asyncio.to_thread(execute)
        except Exception:
            if self.selection is not gallery:
                return gr.skip()
            raise
        return result if self.selection is gallery else gr.skip()
