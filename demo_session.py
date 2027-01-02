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


class Preparing:
    """An identity for one upload, resample or example selection."""


class Phase(Enum):
    PREPARED = auto()
    RECONSTRUCTING = auto()
    RENDERED = auto()
    VISUALIZING = auto()


class Gallery:
    def __init__(self, directory: str):
        self.directory = directory
        self.phase = Phase.PREPARED
        self.worker = Lock()
        # Keep a replaced gallery alive until its last background call returns.
        weakref.finalize(self, shutil.rmtree, upload_directory(directory), ignore_errors=True)

    def reconstruct(self, run, settings):
        # A retry invalidates every view derived from the previous predictions,
        # even when the user requests exactly the same visualization settings.
        self.phase = Phase.RECONSTRUCTING
        try:
            directory = upload_directory(self.directory)
            upload_child(directory, "predictions.npz").unlink(missing_ok=True)
            for path in directory.glob("scene_*.glb"):
                upload_child(directory, path.name).unlink(missing_ok=True)
            result = run(self.directory, **settings)
        except Exception:
            self.phase = Phase.PREPARED
            raise
        self.phase = Phase.RENDERED
        return result

    def visualize(self, render, settings):
        if self.phase is not Phase.RENDERED:
            return NO_RECONSTRUCTION
        self.phase = Phase.VISUALIZING
        try:
            result = render(self.directory, *settings)
        except Exception:
            # A failed export can be retried against the same predictions.
            self.phase = Phase.RENDERED
            raise
        self.phase = Phase.RENDERED if result[0] else Phase.PREPARED
        return result


class DemoSession:
    def __init__(self):
        self.selection: Preparing | Gallery | None = None

    def clear(self):
        self.selection = None

    async def prepare(self, prepare, *inputs):
        revision = self.selection = Preparing()

        def stage():
            _, directory, paths, log = prepare(*inputs)
            return Gallery(directory) if directory else None, paths, log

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

    async def reconstruct(self, run, **settings):
        gallery = self.selection
        if not isinstance(gallery, Gallery):
            raise gr.Error("Please upload images or a video first.")
        return await self._publish(gallery, partial(gallery.reconstruct, run, settings))

    async def visualize(self, render, *settings):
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
