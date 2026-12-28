import math
import os
import shutil
import tempfile
from itertools import islice
from pathlib import Path

import cv2


DEFAULT_MAX_FRAMES = 50
_UPLOAD_PREFIX = "input_images_"


def _output_root() -> Path:
    root = Path.cwd() / "demo_outputs"
    if root.is_symlink():
        raise ValueError("Invalid demo output root.")
    return root


def upload_directory(target_dir: str) -> Path:
    if not isinstance(target_dir, str) or not target_dir:
        raise ValueError("Upload images or a video first.")
    target = Path(target_dir)
    if (
        target.parent != _output_root()
        or not target.name.startswith(_UPLOAD_PREFIX)
        or target.is_symlink()
        or not target.is_dir()
        or target.resolve(strict=True) != target
    ):
        raise ValueError("Invalid upload directory.")
    return target


def upload_child(parent: Path, name: str) -> Path:
    child = parent / name
    if name in ("", ".", "..") or child.name != name or child.is_symlink():
        raise ValueError("Invalid upload file.")
    return child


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

    outputs = _output_root()
    outputs.mkdir(exist_ok=True)
    target_dir = Path(tempfile.mkdtemp(prefix=_UPLOAD_PREFIX, dir=outputs))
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
    image_dir = upload_child(upload_directory(target_dir), "images")
    paths = []
    with os.scandir(image_dir) as entries:
        for entry in islice(entries, max_frames + 1):
            if not entry.is_file(follow_symlinks=False):
                raise ValueError("Unexpected entry in upload images.")
            paths.append(entry.path)
    if len(paths) > max_frames:
        raise ValueError(f"The reconstruction exceeds the limit of {max_frames} frames.")
    if not paths:
        raise ValueError("No images found. Please upload images or a video first.")
    return sorted(paths)
