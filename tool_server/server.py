"""
Griptape Tool Server - server.py
Depth Estimation + Pose Extraction local inference server

Port: 8089
Usage: python server.py
"""

import base64
import io
import logging
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tool_server")

_depth_pipeline = None
_depth_last_used = 0
_pose_estimator = None
_pose_last_used = 0
_cache_lock = threading.Lock()

UNLOAD_TIMEOUT = 300


def unload_idle_models():
    while True:
        time.sleep(60)
        now = time.time()
        with _cache_lock:
            global _depth_pipeline, _depth_last_used
            global _pose_estimator, _pose_last_used
            try:
                import torch
                if _depth_pipeline is not None and now - _depth_last_used > UNLOAD_TIMEOUT:
                    _depth_pipeline.model.to("cpu")
                    torch.cuda.empty_cache()
                    logger.info("[Auto-unload] Depth model offloaded to CPU")
            except Exception:
                pass
            try:
                import torch
                if _pose_estimator is not None and now - _pose_last_used > UNLOAD_TIMEOUT and _pose_last_used > 0:
                    torch.cuda.empty_cache()
                    logger.info("[Auto-unload] Pose model offloaded to CPU")
            except Exception:
                pass


class DepthRequest(BaseModel):
    image_b64: str
    model_size: str = "small"
    colorize: bool = True


class PoseRequest(BaseModel):
    image_b64: str
    detector: str = "openpose"
    include_body: bool = True
    include_hand: bool = False
    include_face: bool = False


class DepthVideoRequest(BaseModel):
    video_path: str
    model_size: str = "small"
    colorize: bool = True
    fps: float = 0


class PoseVideoRequest(BaseModel):
    video_path: str
    include_body: bool = True
    include_hand: bool = False
    include_face: bool = False
    fps: float = 0


class ToolResponse(BaseModel):
    image_b64: str
    width: int
    height: int
    info: str = ""


class VideoResponse(BaseModel):
    video_b64: str = ""
    video_path: str = ""
    video_ext: str = "mp4"
    frame_count: int
    fps: float
    width: int
    height: int
    info: str = ""


def b64_to_pil(b64_str):
    from PIL import Image
    return Image.open(io.BytesIO(base64.b64decode(b64_str)))


def pil_to_b64(pil_img, fmt="PNG"):
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def get_device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def extract_frames(video_path: str):
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame_rgb))
    cap.release()
    return frames, fps


def frames_to_video(frames, output_path: str, fps: float):
    """Save PIL Image list as H264 video"""
    import cv2
    import numpy as np
    import subprocess
    import shutil

    if not frames:
        raise ValueError("No frames to encode")

    w, h = frames[0].size
    tmp_path = output_path + ".tmp.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(tmp_path, fourcc, fps, (w, h))
    for frame in frames:
        frame_bgr = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)
    out.release()

    # Convert to H264 using ffmpeg
    try:
        import static_ffmpeg
        static_ffmpeg.add_paths()
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", tmp_path,
             "-vcodec", "libx264", "-pix_fmt", "yuv420p",
             "-preset", "fast", "-crf", "23",
             output_path],
            capture_output=True, timeout=300
        )
        os.remove(tmp_path)
        if result.returncode != 0:
            logger.warning(f"ffmpeg H264 failed, using mp4v: {result.stderr.decode()}")
            shutil.move(tmp_path, output_path)
    except Exception as e:
        logger.warning(f"ffmpeg not available ({e}), using mp4v")
        if os.path.exists(tmp_path):
            shutil.move(tmp_path, output_path)


def load_depth_model(model_size: str):
    global _depth_pipeline, _depth_last_used
    import torch
    from transformers import pipeline as hf_pipeline
    model_map = {
        "small": "depth-anything/Depth-Anything-V2-Small-hf",
        "base":  "depth-anything/Depth-Anything-V2-Base-hf",
        "large": "depth-anything/Depth-Anything-V2-Large-hf",
    }
    model_id = model_map.get(model_size, model_map["small"])
    device = get_device()
    with _cache_lock:
        if _depth_pipeline is None:
            logger.info(f"Loading Depth Anything V2 ({model_size}) on {device}...")
            _depth_pipeline = hf_pipeline(
                task="depth-estimation", model=model_id,
                device=0 if device == "cuda" else -1,
                torch_dtype=torch.float32,
            )
            logger.info("Depth model loaded.")
        else:
            try:
                if device == "cuda":
                    _depth_pipeline.model.to(device)
            except Exception:
                pass
        _depth_last_used = time.time()
    return _depth_pipeline


def load_pose_model():
    global _pose_estimator, _pose_last_used
    with _cache_lock:
        if _pose_estimator is None:
            logger.info("Loading OpenPose estimator...")
            from controlnet_aux import OpenposeDetector
            _pose_estimator = OpenposeDetector.from_pretrained("lllyasviel/Annotators")
            logger.info("OpenPose loaded.")
        _pose_last_used = time.time()
    return _pose_estimator


def process_depth_frame(pil_image, pipeline, colorize: bool):
    import numpy as np
    from PIL import Image
    result = pipeline(pil_image)
    depth_map = result["depth"]
    if colorize:
        depth_np = np.array(depth_map)
        depth_norm = ((depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-8) * 255).astype(np.uint8)
        import cv2
        depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_INFERNO)
        depth_color_rgb = cv2.cvtColor(depth_color, cv2.COLOR_BGR2RGB)
        return Image.fromarray(depth_color_rgb).resize(pil_image.size, Image.Resampling.LANCZOS)
    else:
        return depth_map.convert("L").resize(pil_image.size, Image.Resampling.LANCZOS)


def process_pose_frame(pil_image, estimator, include_body, include_hand, include_face):
    import numpy as np
    from PIL import Image
    output = estimator(pil_image, include_body=include_body, include_hand=include_hand, include_face=include_face)
    if not isinstance(output, Image.Image):
        output = Image.fromarray(np.array(output))
    return output.resize(pil_image.size, Image.Resampling.LANCZOS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        import torch
        logger.info("=" * 50)
        logger.info("Griptape Tool Server Starting... (port 8089)")
        logger.info(f"torch version: {torch.__version__}")
        logger.info(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        logger.info(f"Auto-unload timeout: {UNLOAD_TIMEOUT}s ({UNLOAD_TIMEOUT//60} min)")
        logger.info("=" * 50)
    except Exception as e:
        logger.warning(f"torch info unavailable: {e}")
    threading.Thread(target=unload_idle_models, daemon=True).start()
    yield
    logger.info("Tool server shutting down...")


app = FastAPI(
    title="Griptape Tool Server",
    description="Depth Estimation + Pose Extraction (image & video)",
    version="1.1.0",
    lifespan=lifespan
)


@app.get("/health")
def health():
    try:
        import torch
        return {
            "status": "ok", "port": 8089,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "depth_loaded": _depth_pipeline is not None,
            "pose_loaded": _pose_estimator is not None,
            "unload_timeout_sec": UNLOAD_TIMEOUT,
        }
    except Exception:
        return {"status": "ok", "port": 8089, "torch_available": False}


@app.post("/depth", response_model=ToolResponse)
def depth(req: DepthRequest):
    pil_image = b64_to_pil(req.image_b64).convert("RGB")
    try:
        pipeline = load_depth_model(req.model_size)
        output = process_depth_frame(pil_image, pipeline, req.colorize)
        return ToolResponse(image_b64=pil_to_b64(output), width=output.width, height=output.height, info=f"model={req.model_size}")
    except Exception as e:
        logger.error(f"Depth failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/pose", response_model=ToolResponse)
def pose(req: PoseRequest):
    pil_image = b64_to_pil(req.image_b64).convert("RGB")
    try:
        estimator = load_pose_model()
        output = process_pose_frame(pil_image, estimator, req.include_body, req.include_hand, req.include_face)
        return ToolResponse(image_b64=pil_to_b64(output), width=output.width, height=output.height, info="detector=openpose")
    except Exception as e:
        logger.error(f"Pose failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/depth_video", response_model=VideoResponse)
def depth_video(req: DepthVideoRequest):
    try:
        if not os.path.exists(req.video_path):
            raise ValueError(f"Video file not found: {req.video_path}")
        frames, orig_fps = extract_frames(req.video_path)
        fps = req.fps if req.fps > 0 else orig_fps
        if not frames:
            raise ValueError(f"No frames extracted from: {req.video_path}")
        logger.info(f"Depth video: {len(frames)} frames, {fps:.2f} fps")
        pipeline = load_depth_model(req.model_size)
        processed = []
        for i, frame in enumerate(frames):
            processed.append(process_depth_frame(frame.convert("RGB"), pipeline, req.colorize))
            if (i + 1) % 10 == 0:
                logger.info(f"  Depth: {i+1}/{len(frames)} frames")
        out_dir = os.path.dirname(req.video_path)
        out_name = os.path.splitext(os.path.basename(req.video_path))[0] + "_depth.mp4"
        out_path = os.path.join(out_dir, out_name)
        frames_to_video(processed, out_path, fps)
        w, h = processed[0].size
        logger.info(f"Depth video complete: {len(processed)} frames -> {out_path}")
        return VideoResponse(video_path=out_path, video_ext="mp4", frame_count=len(processed), fps=fps, width=w, height=h, info=f"model={req.model_size}")
    except Exception as e:
        logger.error(f"Depth video failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/pose_video", response_model=VideoResponse)
def pose_video(req: PoseVideoRequest):
    try:
        if not os.path.exists(req.video_path):
            raise ValueError(f"Video file not found: {req.video_path}")
        frames, orig_fps = extract_frames(req.video_path)
        fps = req.fps if req.fps > 0 else orig_fps
        if not frames:
            raise ValueError(f"No frames extracted from: {req.video_path}")
        logger.info(f"Pose video: {len(frames)} frames, {fps:.2f} fps")
        estimator = load_pose_model()
        processed = []
        for i, frame in enumerate(frames):
            processed.append(process_pose_frame(frame.convert("RGB"), estimator, req.include_body, req.include_hand, req.include_face))
            if (i + 1) % 10 == 0:
                logger.info(f"  Pose: {i+1}/{len(frames)} frames")
        out_dir = os.path.dirname(req.video_path)
        out_name = os.path.splitext(os.path.basename(req.video_path))[0] + "_pose.mp4"
        out_path = os.path.join(out_dir, out_name)
        frames_to_video(processed, out_path, fps)
        w, h = processed[0].size
        logger.info(f"Pose video complete: {len(processed)} frames -> {out_path}")
        return VideoResponse(video_path=out_path, video_ext="mp4", frame_count=len(processed), fps=fps, width=w, height=h, info=f"body={req.include_body},hand={req.include_hand},face={req.include_face}")
    except Exception as e:
        logger.error(f"Pose video failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8089, log_level="info")
