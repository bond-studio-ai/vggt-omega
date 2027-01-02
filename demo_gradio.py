# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import gc
import os
from functools import partial
from pathlib import Path

import gradio as gr
import numpy as np
import torch

from demo_inputs import (
    DEFAULT_MAX_FRAMES,
    list_input_paths,
    prepare_uploads,
    upload_child,
    upload_directory,
)
from demo_session import NO_RECONSTRUCTION, DemoSession
from vggt_omega.models import VGGTOmega
from vggt_omega.utils.geometry import unproject_depth_map_to_point_map
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera
from visual_util import predictions_to_glb


def load_model(checkpoint_path: str) -> VGGTOmega:
    if not torch.cuda.is_available():
        raise gr.Error("CUDA is required to run VGGT-Omega.")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = VGGTOmega().eval()
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    return model.to("cuda")


def run_model(target_dir: str, model: VGGTOmega, image_resolution: int, max_frames=DEFAULT_MAX_FRAMES) -> dict:
    print(f"Processing images from {target_dir}")
    try:
        image_names = list_input_paths(target_dir, max_frames)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error

    images = load_and_preprocess_images(image_names, image_resolution=image_resolution).to("cuda")
    print(f"Preprocessed images shape: {tuple(images.shape)}")

    with torch.inference_mode():
        predictions = model(images)

    extrinsic, intrinsic = encoding_to_camera(
        predictions["pose_enc"],
        predictions["images"].shape[-2:],
    )
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic

    predictions_np = {}
    for key, value in predictions.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().float().cpu().numpy()
            if value.shape[0] == 1:
                value = value[0]
            predictions_np[key] = value

    predictions_np["world_points_from_depth"] = unproject_depth_map_to_point_map(
        predictions_np["depth"],
        predictions_np["extrinsic"],
        predictions_np["intrinsic"],
    )

    torch.cuda.empty_cache()
    return predictions_np


def update_gallery_on_upload(input_video, input_images, video_sample_fps, *, max_frames=DEFAULT_MAX_FRAMES):
    if not input_video and not input_images:
        return None, None, None, "Upload images or a video."
    try:
        target_dir, image_paths = prepare_uploads(input_video, input_images, video_sample_fps, max_frames=max_frames)
    except (OSError, ValueError) as error:
        return None, None, None, str(error)
    progress = f"Kept {len(image_paths)} source frames (limit {max_frames}). Click Reconstruct."
    return None, target_dir, image_paths, progress


def gradio_demo(
    target_dir,
    model,
    image_resolution,
    conf_thres=20.0,
    mask_black_bg=False,
    mask_white_bg=False,
    show_cam=True,
    mask_sky=False,
    max_points_k=1000,
    *,
    max_frames=DEFAULT_MAX_FRAMES,
):
    predictions = _predict(target_dir, model, image_resolution, max_frames)
    return _render_reconstruction(
        target_dir, predictions, conf_thres, mask_black_bg, mask_white_bg, show_cam, mask_sky, max_points_k
    )


def _predict(target_dir, model, image_resolution, max_frames):
    try:
        directory = upload_directory(target_dir)
        prediction_save_path = upload_child(directory, "predictions.npz")
    except (OSError, ValueError) as error:
        raise gr.Error("Please upload images or a video first.") from error

    gc.collect()
    torch.cuda.empty_cache()

    predictions = run_model(target_dir, model, image_resolution, max_frames)
    np.savez(prediction_save_path, **predictions)
    return predictions


def _render_reconstruction(target_dir, predictions, *settings):
    path = _export_scene(target_dir, predictions, *settings)
    gc.collect()
    torch.cuda.empty_cache()
    return path, f"Reconstruction complete: {len(predictions['images'])} frames."


def _export_scene(target_dir, predictions, conf_thres, mask_black_bg, mask_white_bg, show_cam, mask_sky, max_points_k):
    conf_thres = max(3.0, float(conf_thres))
    path = glb_path(target_dir, conf_thres, mask_black_bg, mask_white_bg, show_cam, mask_sky, max_points_k)
    scene = predictions_to_glb(
        predictions,
        conf_thres=conf_thres,
        mask_black_bg=mask_black_bg,
        mask_white_bg=mask_white_bg,
        show_cam=show_cam,
        mask_sky=mask_sky,
        target_dir=target_dir,
        max_points=int(max_points_k * 1000),
    )
    try:
        scene.export(file_obj=path)
    except Exception:
        Path(path).unlink(missing_ok=True)
        raise
    return path


def glb_path(
    target_dir,
    conf_thres,
    mask_black_bg,
    mask_white_bg,
    show_cam,
    mask_sky,
    max_points_k,
):
    filename = (
        f"scene_conf{float(conf_thres)}_black{bool(mask_black_bg)}_white{bool(mask_white_bg)}_"
        f"cam{bool(show_cam)}_sky{bool(mask_sky)}_max{int(max_points_k)}k.glb"
    )
    return str(upload_child(upload_directory(target_dir), filename))


def update_visualization(
    target_dir,
    conf_thres,
    mask_black_bg,
    mask_white_bg,
    show_cam,
    mask_sky,
    max_points_k,
):
    try:
        predictions_path = upload_child(upload_directory(target_dir), "predictions.npz")
    except (OSError, ValueError):
        return NO_RECONSTRUCTION
    if not predictions_path.is_file():
        return NO_RECONSTRUCTION

    settings = (max(3.0, float(conf_thres)), mask_black_bg, mask_white_bg, show_cam, mask_sky, max_points_k)
    glbfile = glb_path(target_dir, *settings)
    if not os.path.exists(glbfile):
        with np.load(predictions_path) as loaded:
            predictions = {key: np.array(loaded[key]) for key in loaded.files}
        _export_scene(target_dir, predictions, *settings)
    return glbfile, "Visualization updated."


def clear_model3d():
    return None


def update_log():
    return "Loading and Reconstructing..."


def update_visual_log():
    return "Updating visualization..."


# -------------------------------------------------------------------------
# Example videos
# -------------------------------------------------------------------------

snow_lift_video = "examples/snow_lift.mp4"
forest_road_video = "examples/forest_road.mp4"
lake_speedboat_video = "examples/lake_speedboat.mp4"
desert_road_video = "examples/desert_road.mp4"


def build_ui(model: VGGTOmega, image_resolution: int, max_frames=DEFAULT_MAX_FRAMES):
    prepare = partial(update_gallery_on_upload, max_frames=max_frames)
    predict = partial(_predict, model=model, image_resolution=image_resolution, max_frames=max_frames)

    def session_for(request: gr.Request) -> DemoSession:
        # Adding State as an input changes the required positional arguments
        # on raw HTTP and queue calls, even though the API schema hides it.
        if not request.session_hash:
            return DemoSession()
        return demo.state_holder[request.session_hash][session_state._id]

    async def start_submit(request: gr.Request):
        session_for(request).start_submit()
        return clear_model3d()

    async def show_submit_log(request: gr.Request):
        return update_log() if session_for(request).submit_is_current() else gr.skip()

    async def start_visualization(request: gr.Request):
        session_for(request).start_visualization()
        return update_visual_log()

    async def update_gallery(input_video, input_images, video_sample_fps, request: gr.Request):
        return await session_for(request).prepare(prepare, input_video, input_images, video_sample_fps)

    async def reconstruct(session, conf_thres, mask_black_bg, mask_white_bg, show_cam, mask_sky, max_points_k):
        return await session.reconstruct(
            predict, _render_reconstruction, conf_thres, mask_black_bg, mask_white_bg, show_cam, mask_sky, max_points_k,
        )

    async def visualize(session, conf_thres, mask_black_bg, mask_white_bg, show_cam, mask_sky, max_points_k):
        return await session.visualize(
            update_visualization, conf_thres, mask_black_bg, mask_white_bg, show_cam, mask_sky, max_points_k
        )

    async def clear_session(request: gr.Request):
        session = session_for(request)
        session.clear()
        return session

    theme = gr.themes.Ocean()
    theme.set(
        checkbox_label_background_fill_selected="*button_primary_background_fill",
        checkbox_label_text_color_selected="*button_primary_text_color",
    )

    with gr.Blocks(
        theme=theme,
        css="""
        .custom-log * {
            font-style: italic;
            font-size: 22px !important;
            background-image: linear-gradient(120deg, #0ea5e9 0%, #6ee7b7 60%, #34d399 100%);
            -webkit-background-clip: text;
            background-clip: text;
            font-weight: bold !important;
            color: transparent !important;
            text-align: center !important;
        }

        """,
    ) as demo:
        gr.HTML(
            """
        <h1>🌀 VGGT-Ω</h1>
        <p>
        <a href="https://github.com/facebookresearch/vggt-omega">🐙 GitHub Repository</a> |
        <a href="https://vggt-omega.github.io/">Project Page</a>
        </p>

        <div style="font-size: 16px; line-height: 1.5;">
        <p>Upload a video or a set of images to create a 3D reconstruction of a scene or object. VGGT-Ω takes these images and generates a 3D point cloud, along with estimated camera poses.</p>

        <h3>Getting Started:</h3>
        <ol>
            <li><strong>Upload Your Data:</strong> Use the "Upload Video" or "Upload Images" buttons on the left to provide your input. Videos will be automatically split into individual frames using the selected sampling rate.</li>
            <li><strong>Preview:</strong> Your uploaded images will appear in the gallery on the left.</li>
            <li><strong>Reconstruct:</strong> Click the "Reconstruct" button to run camera and depth inference and build the first GLB scene.</li>
            <li><strong>Visualize:</strong> The point cloud and camera poses will appear in the viewer on the right. You can rotate, pan, zoom, and download the GLB file.</li>
            <li>
            <strong>Adjust Visualization (Optional):</strong>
            After reconstruction, adjust the visualization options and click "Update Visual" to refresh the GLB without rerunning inference.
            </li>
        </ol>
        <p><strong style="color: #0ea5e9;">Please note:</strong> <span style="color: #0ea5e9; font-weight: bold;">The demo limits Max Points by default to keep the UI responsive; increase Max Points if you need a denser point cloud. Visualizing very dense point clouds may take longer due to third-party rendering, which is independent of VGGT-Ω's processing time.</span></p>
        </div>
            """
        )

        session_state = gr.State(DemoSession(), delete_callback=DemoSession.clear)

        with gr.Row():
            with gr.Column(scale=2):
                input_video = gr.Video(label="Upload Video", interactive=True)
                video_sample_fps = gr.Slider(
                    minimum=0.5,
                    maximum=2.0,
                    value=1.0,
                    step=0.1,
                    label="Video Sampling FPS",
                    interactive=True,
                )
                input_images = gr.File(file_count="multiple", label="Upload Images", interactive=True)
                image_gallery = gr.Gallery(
                    label="Preview",
                    columns=4,
                    height="300px",
                    show_download_button=True,
                    object_fit="contain",
                    preview=True,
                )

            with gr.Column(scale=4):
                with gr.Column():
                    gr.Markdown("**Reconstruction (Point Cloud and Camera Poses)**")
                    log_output = gr.Markdown(
                        "Please upload a video or images, then click Reconstruct.",
                        elem_classes=["custom-log"],
                    )
                    reconstruction_output = gr.Model3D(height=780, zoom_speed=0.2, pan_speed=0.2)

                with gr.Row():
                    submit_btn = gr.Button("Reconstruct", scale=1, variant="primary")
                    update_visual_btn = gr.Button("Update Visual", scale=1)
                    clear_btn = gr.ClearButton(
                        [input_video, input_images, reconstruction_output, log_output, image_gallery],
                        scale=1,
                    )

                clear_btn.click(clear_session, [], session_state, api_name="lambda", show_api=False)

                with gr.Row():
                    conf_thres = gr.Slider(
                        minimum=2,
                        maximum=100,
                        value=50,
                        step=0.1,
                        label="Confidence Threshold (%)",
                    )
                    max_points_k = gr.Slider(
                        minimum=500,
                        maximum=10000,
                        value=1000,
                        step=500,
                        label="Max Points (K points)",
                    )
                    with gr.Column():
                        show_cam = gr.Checkbox(label="Show Camera", value=True)
                        mask_sky = gr.Checkbox(label="Filter Sky", value=False)
                        mask_black_bg = gr.Checkbox(label="Filter Black Background", value=False)
                        mask_white_bg = gr.Checkbox(label="Filter White Background", value=False)

        # ---------------------- Examples section ----------------------
        examples = [
            [snow_lift_video, 1.0, [], 20.0, False, False, True, False, 1000],
            [forest_road_video, 1.0, [], 30.0, False, False, True, False, 1000],
            [lake_speedboat_video, 1.0, [], 50.0, False, False, True, False, 1000],
            [desert_road_video, 1.0, [], 50.0, False, False, True, True, 1000],
        ]

        gr.Markdown("Click any row to load an example.")

        gr.Examples(
            examples=examples,
            inputs=[
                input_video,
                video_sample_fps,
                input_images,
                conf_thres,
                mask_black_bg,
                mask_white_bg,
                show_cam,
                mask_sky,
                max_points_k,
            ],
            outputs=[
                reconstruction_output,
                log_output,
                session_state,
                image_gallery,
            ],
            run_on_click=False,
            cache_examples=False,
            examples_per_page=50,
        )

        # Preserve the existing Gradio API names for the three upload events.
        for source in (input_video, input_images, video_sample_fps):
            source.change(
                fn=update_gallery,
                inputs=[input_video, input_images, video_sample_fps],
                api_name="partial",
                outputs=[reconstruction_output, session_state, image_gallery, log_output],
            )

        view_inputs = [session_state, conf_thres, mask_black_bg, mask_white_bg, show_cam, mask_sky, max_points_k]
        submit_btn.click(
            fn=start_submit, api_name="clear_model3d", inputs=[], outputs=[reconstruction_output]
        ).then(
            fn=show_submit_log, api_name="update_log",
            inputs=[],
            outputs=[log_output],
        ).then(
            fn=reconstruct,
            inputs=view_inputs,
            outputs=[reconstruction_output, log_output],
        )

        update_visual_btn.click(
            fn=start_visualization, api_name="update_visual_log", inputs=[], outputs=[log_output]
        ).then(
            fn=visualize,
            api_name="update_visualization",
            inputs=view_inputs,
            outputs=[reconstruction_output, log_output],
        )

    return demo


def parse_args():
    parser = argparse.ArgumentParser(description="VGGT-Omega Gradio demo")
    parser.add_argument("--checkpoint", required=True, help="Local VGGT-Omega checkpoint path.")
    parser.add_argument("--image-resolution", type=int, default=512, help="Input image resolution. Default: 512.")
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES, help="Maximum source frames per reconstruction (default: %(default)s).")
    parser.add_argument("--server-name", default="0.0.0.0")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    if args.max_frames < 1:
        parser.error("--max-frames must be positive")
    return args


def main():
    args = parse_args()
    print(f"Loading checkpoint from {args.checkpoint}")
    model = load_model(args.checkpoint)
    demo = build_ui(model, args.image_resolution, args.max_frames)
    demo.queue(max_size=20).launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
