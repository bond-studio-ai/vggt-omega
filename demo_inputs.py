import math
import os
import shutil
import tempfile
from itertools import islice
from pathlib import Path

import cv2


DEFAULT_MAX_FRAMES = 50


def file_path(file_data) -> str:
    if isinstance(file_data, dict):
        if "name" in file_data:
            return file_data["name"]
        if "path" in file_data:
            return file_data["path"]
        if file_data.get("video") is not None:
            return file_path(file_data["video"])
    if isinstance(file_data, os.PathLike):
        return os.fspath(file_data)
    if hasattr(file_data, "name"):
        return file_data.name
    return str(file_data)


def _stage_video(video_path: str, image_dir: Path, image_paths: list[str], sample_fps: float, max_frames: int):
    video = cv2.VideoCapture(video_path)
    try:
        if not video.isOpened():
            raise ValueError("The uploaded video could not be opened.")
        fps = video.get(cv2.CAP_PROP_FPS)
        fps = fps if math.isfinite(fps) and fps > 0 else 1.0
        interval = max(round(fps / sample_fps), 1)
        frame_index = 0
        while len(image_paths) < max_frames:
            ok, frame = video.read()
            if not ok:
                break
            if frame_index % interval == 0:
                path = str(image_dir / f"{len(image_paths):08d}-video.png")
                if not cv2.imwrite(path, frame):
                    raise ValueError("The demo could not save an extracted video frame.")
                image_paths.append(path)
            frame_index += 1
    finally:
        video.release()


def prepare_uploads(input_video, input_images, video_sample_fps=1.0, *, max_frames=DEFAULT_MAX_FRAMES):
    input_images = input_images or []
    if max_frames < 1:
        raise ValueError("The frame limit must be positive.")
    if len(input_images) > max_frames:
        raise ValueError(f"The upload exceeds the {max_frames}-frame limit. Select fewer images.")
    sample_fps = float(video_sample_fps)
    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("The video sampling rate must be positive and finite.")

    outputs = Path("demo_outputs")
    outputs.mkdir(exist_ok=True)
    target_dir = Path(tempfile.mkdtemp(prefix="input_images_", dir=outputs))
    image_dir = target_dir / "images"
    image_paths = []
    try:
        image_dir.mkdir()
        for item in input_images:
            source = Path(file_path(item))
            path = str(image_dir / f"{len(image_paths):08d}-{source.name}")
            shutil.copyfile(source, path)
            image_paths.append(path)
        if input_video is not None and len(image_paths) < max_frames:
            _stage_video(file_path(input_video), image_dir, image_paths, sample_fps, max_frames)
        if not image_paths:
            raise ValueError("No source frames were found in the upload.")
    except Exception:
        shutil.rmtree(target_dir)
        raise
    return str(target_dir), image_paths


def list_input_paths(target_dir: str, max_frames: int) -> list[str]:
    with os.scandir(Path(target_dir) / "images") as entries:
        paths = list(islice((entry.path for entry in entries if entry.is_file()), max_frames + 1))
    if len(paths) > max_frames:
        raise ValueError(f"The reconstruction exceeds the limit of {max_frames} frames.")
    if not paths:
        raise ValueError("No images found. Please upload images or a video first.")
    return sorted(paths)
