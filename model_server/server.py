"""
Griptape Local Model Server
FLUX.2-klein + LaMa + Real-ESRGAN + FLUX.1-Kontext local inference server

Usage:
    python server.py
"""

import io
import logging
import random
import os
import base64
import time
import threading
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("model_server")

# Pipeline cache
_pipelines = {}
_pipeline_times = {}
_lama_model = None
_lama_last_used = 0
_kontext_pipeline = None
_kontext_last_used = 0
_esrgan_model = None
_esrgan_last_used = 0
_cache_lock = threading.Lock()
_cancel_event = threading.Event()
_current_task_id = None

KONTEXT_MODEL_PATH = r"C:\Foundry\Griptape\models\FLUX.1-Kontext-dev"

UNLOAD_TIMEOUT = 300  # 5 minutes


def unload_idle_pipelines():
    """Background thread: offload idle pipelines from GPU after timeout"""
    while True:
        time.sleep(60)
        now = time.time()
        with _cache_lock:
            import torch
            for key in list(_pipeline_times.keys()):
                if now - _pipeline_times[key] > UNLOAD_TIMEOUT:
                    if key in _pipelines:
                        try:
                            _pipelines[key].to("cpu")
                            torch.cuda.empty_cache()
                            logger.info(f"[Auto-unload] Offloaded to CPU: {key}")
                        except Exception as e:
                            logger.warning(f"Could not offload {key}: {e}")
            global _lama_model, _lama_last_used
            if _lama_model is not None and now - _lama_last_used > UNLOAD_TIMEOUT:
                try:
                    _lama_model.model.to("cpu")
                    torch.cuda.empty_cache()
                    logger.info("[Auto-unload] LaMa offloaded to CPU")
                except Exception:
                    pass
            global _kontext_pipeline, _kontext_last_used
            if _kontext_pipeline is not None and now - _kontext_last_used > UNLOAD_TIMEOUT:
                if _current_task_id is None:
                    try:
                        _kontext_pipeline.to("cpu")
                        torch.cuda.empty_cache()
                        logger.info("[Auto-unload] Kontext offloaded to CPU")
                    except Exception:
                        pass
            global _esrgan_model, _esrgan_last_used
            if _esrgan_model is not None and now - _esrgan_last_used > UNLOAD_TIMEOUT:
                try:
                    _esrgan_model.to("cpu")
                    torch.cuda.empty_cache()
                    logger.info("[Auto-unload] Real-ESRGAN offloaded to CPU")
                except Exception:
                    pass


# Request / Response Models

class GenerateRequest(BaseModel):
    model_id: str = "black-forest-labs/FLUX.2-klein-4B"
    prompt: str
    width: int = 1024
    height: int = 1024
    num_inference_steps: int = 8
    guidance_scale: float = 0.0
    seed: int = -1
    lora_path: str = ""
    lora_scale: float = 0.8


class InpaintRequest(BaseModel):
    model_id: str = "black-forest-labs/FLUX.2-klein-4B"
    prompt: str
    image_b64: str
    mask_b64: str
    num_inference_steps: int = 8
    guidance_scale: float = 0.0
    seed: int = -1
    lora_path: str = ""
    lora_scale: float = 0.8


class RemoveRequest(BaseModel):
    image_b64: str
    mask_b64: str


class UpscaleRequest(BaseModel):
    image_b64: str
    model: str = "RealESRGAN_x4plus"
    tile_size: int = 512


class KontextRequest(BaseModel):
    prompt: str
    image_b64: str
    num_inference_steps: int = 28
    guidance_scale: float = 3.5
    strength: float = 1.0
    seed: int = -1
    width: int = 0
    height: int = 0


class ImageResponse(BaseModel):
    image_b64: str
    seed_used: int
    width: int
    height: int


# Helpers

def b64_to_pil(b64_str):
    from PIL import Image
    return Image.open(io.BytesIO(base64.b64decode(b64_str)))


def pil_to_b64(pil_img, fmt="PNG"):
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def get_pipeline(model_id, pipeline_class, torch_dtype, device):
    import torch
    cache_key = f"{model_id}_{pipeline_class.__name__}_{torch_dtype}_{device}"
    with _cache_lock:
        if cache_key not in _pipelines:
            logger.info(f"Loading {pipeline_class.__name__} from {model_id}...")
            pipe = pipeline_class.from_pretrained(model_id, torch_dtype=torch_dtype)
            pipe.to(device)
            try:
                pipe.enable_attention_slicing()
                pipe.enable_vae_slicing()
                pipe.enable_vae_tiling()
            except Exception:
                pass
            _pipelines[cache_key] = pipe
            logger.info(f"Pipeline loaded and cached: {cache_key}")
        else:
            pipe = _pipelines[cache_key]
            try:
                pipe.to(device)
            except Exception:
                pass
        _pipeline_times[cache_key] = time.time()
    return _pipelines[cache_key]


# Lifespan

@asynccontextmanager
async def lifespan(app: FastAPI):
    import torch
    logger.info("=" * 50)
    logger.info("Griptape Local Model Server Starting...")
    logger.info(f"torch version: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    logger.info(f"Auto-unload timeout: {UNLOAD_TIMEOUT}s ({UNLOAD_TIMEOUT//60} min)")
    logger.info("=" * 50)
    threading.Thread(target=unload_idle_pipelines, daemon=True).start()
    yield
    logger.info("Server shutting down...")


# App

app = FastAPI(
    title="Griptape Local Model Server",
    description="FLUX.2-klein + LaMa + Real-ESRGAN + Kontext local inference server",
    version="1.2.0",
    lifespan=lifespan
)


@app.get("/health")
def health():
    import torch
    loaded = [{"key": k, "idle_sec": int(time.time() - ts)} for k, ts in _pipeline_times.items()]
    return {
        "status": "ok",
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "loaded_pipelines": loaded,
        "unload_timeout_sec": UNLOAD_TIMEOUT,
        "busy": _current_task_id is not None,
        "current_task_id": _current_task_id,
    }


@app.post("/cancel")
def cancel():
    global _current_task_id
    _cancel_event.set()
    logger.info(f"[Cancel] Cancel requested for task: {_current_task_id}")
    return {"status": "cancel_requested", "task_id": _current_task_id}


@app.post("/generate", response_model=ImageResponse)
def generate(req: GenerateRequest):
    import torch
    global _current_task_id
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = req.seed if req.seed >= 0 else random.randint(0, 2**32 - 1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    model_lower = req.model_id.lower()
    is_klein = "klein" in model_lower or "flux.2" in model_lower
    torch_dtype = torch.float16 if is_klein else torch.bfloat16

    task_id = f"generate_{int(time.time())}_{seed}"
    _current_task_id = task_id
    _cancel_event.clear()
    logger.info(f"[Task] Starting: {task_id}")

    def cancel_callback(pipe, step, timestep, kwargs):
        if _cancel_event.is_set():
            logger.info(f"[Cancel] Stopping at step {step} (task: {task_id})")
            pipe._interrupt = True
        return kwargs

    try:
        if is_klein:
            from diffusers import Flux2KleinPipeline
            pipeline_class = Flux2KleinPipeline
        else:
            from diffusers import FluxPipeline
            pipeline_class = FluxPipeline
        pipe = get_pipeline(req.model_id, pipeline_class, torch_dtype, device)
        if req.lora_path and os.path.exists(req.lora_path):
            pipe.load_lora_weights(req.lora_path, adapter_name="lora")
            pipe.set_adapters("lora", adapter_weights=float(req.lora_scale))
        logger.info(f"Generating: {req.width}x{req.height}, steps={req.num_inference_steps}, seed={seed}")
        result = pipe(
            prompt=req.prompt,
            width=req.width,
            height=req.height,
            num_inference_steps=req.num_inference_steps,
            guidance_scale=0.0 if is_klein else req.guidance_scale,
            generator=generator,
            callback_on_step_end=cancel_callback,
        )
        img = result.images[0]
        logger.info(f"Generation complete: {img.width}x{img.height}")
        return ImageResponse(image_b64=pil_to_b64(img), seed_used=seed, width=img.width, height=img.height)
    except Exception as e:
        logger.error(f"Generate failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _current_task_id = None
        _cancel_event.clear()


@app.post("/inpaint", response_model=ImageResponse)
def inpaint(req: InpaintRequest):
    import torch
    import numpy as np
    from PIL import Image
    global _current_task_id
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = req.seed if req.seed >= 0 else random.randint(0, 2**32 - 1)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    task_id = f"inpaint_{int(time.time())}_{seed}"
    _current_task_id = task_id
    _cancel_event.clear()
    logger.info(f"[Task] Starting: {task_id}")

    def cancel_callback(pipe, step, timestep, kwargs):
        if _cancel_event.is_set():
            logger.info(f"[Cancel] Stopping at step {step} (task: {task_id})")
            pipe._interrupt = True
        return kwargs

    pil_image = b64_to_pil(req.image_b64).convert("RGB")
    pil_mask = b64_to_pil(req.mask_b64).convert("L")
    orig_w, orig_h = pil_image.size
    width = (orig_w // 32) * 32 or 32
    height = (orig_h // 32) * 32 or 32
    if width != orig_w or height != orig_h:
        pil_image = pil_image.resize((width, height), Image.Resampling.LANCZOS)
    pil_mask = pil_mask.resize((width, height), Image.Resampling.NEAREST)
    mask_np = (np.array(pil_mask) > 127).astype(np.uint8) * 255
    pil_mask_binary = Image.fromarray(mask_np, mode="L")
    try:
        from diffusers import Flux2KleinInpaintPipeline
        pipe = get_pipeline(req.model_id, Flux2KleinInpaintPipeline, torch.bfloat16, device)
        try:
            pil_mask_binary = pipe.mask_processor.blur(pil_mask_binary, blur_factor=12)
        except Exception:
            pass
        logger.info(f"Inpainting: {width}x{height}, steps={req.num_inference_steps}")
        result = pipe(
            prompt=req.prompt, image=pil_image, mask_image=pil_mask_binary,
            height=height, width=width, num_inference_steps=req.num_inference_steps,
            guidance_scale=0.0, strength=1.0, generator=generator,
            callback_on_step_end=cancel_callback,
        )
        img = result.images[0]
        logger.info(f"Inpaint complete: {img.width}x{img.height}")
        return ImageResponse(image_b64=pil_to_b64(img), seed_used=seed, width=img.width, height=img.height)
    except Exception as e:
        logger.error(f"Inpaint failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _current_task_id = None
        _cancel_event.clear()


@app.post("/remove", response_model=ImageResponse)
def remove(req: RemoveRequest):
    global _lama_model, _lama_last_used
    import torch
    import numpy as np
    from PIL import Image
    pil_image = b64_to_pil(req.image_b64).convert("RGB")
    pil_mask = b64_to_pil(req.mask_b64).convert("L")
    if pil_mask.size != pil_image.size:
        pil_mask = pil_mask.resize(pil_image.size, Image.Resampling.NEAREST)
    mask_np = (np.array(pil_mask) > 127).astype(np.uint8) * 255
    pil_mask_binary = Image.fromarray(mask_np, mode="L")
    try:
        from simple_lama_inpainting import SimpleLama
        with _cache_lock:
            if _lama_model is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                logger.info(f"Loading LaMa on {device}...")
                _lama_model = SimpleLama(device=torch.device(device))
                logger.info("LaMa loaded.")
            else:
                try:
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    _lama_model.model.to(device)
                    _lama_model.device = torch.device(device)
                except Exception:
                    pass
            _lama_last_used = time.time()
        logger.info("Running LaMa removal...")
        result = _lama_model(pil_image, pil_mask_binary)
        logger.info(f"LaMa complete: {result.size}")
        return ImageResponse(image_b64=pil_to_b64(result), seed_used=0, width=result.width, height=result.height)
    except Exception as e:
        logger.error(f"Remove failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────────────────────
# Real-ESRGAN: torch only (basicsr/realesrgan 패키지 불필요)
# RRDBNet 아키텍처와 타일 추론을 직접 구현
# ─────────────────────────────────────────────────────────────────────────────

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualDenseBlock(nn.Module):
    """RDB: 5개 conv + dense skip connections"""
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat,                 num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch,   num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2*num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3*num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4*num_grow_ch, num_feat,    3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        for m in [self.conv1, self.conv2, self.conv3, self.conv4, self.conv5]:
            nn.init.kaiming_normal_(m.weight)
            m.weight.data *= 0.1
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual in Residual Dense Block"""
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """Real-ESRGAN Generator (torch only 구현 — basicsr/realesrgan 패키지 불필요)

    모델별 num_in_ch:
      x4plus / x4plus_anime_6B : num_in_ch=3  (일반 입력)
      x2plus                   : num_in_ch=12 (pixel_unshuffle 입력, 3 * 2^2)
    """
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64,
                 num_block=23, num_grow_ch=32, scale=4):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body       = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body  = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        # 항상 2단계 2x upsample
        # x4plus: 2x × 2x = 4x
        # x2plus: pixel_unshuffle(÷2) 입력 → 2x × 2x → 원본 × 2
        self.conv_up1  = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2  = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr   = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu     = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def _load_esrgan_weights(model: RRDBNet, pth_path: str, device: torch.device) -> RRDBNet:
    """다양한 .pth 저장 형식 대응 (params_ema / params / 직접 state_dict)"""
    ckpt = torch.load(pth_path, map_location="cpu", weights_only=False)
    if "params_ema" in ckpt:
        state = ckpt["params_ema"]
    elif "params" in ckpt:
        state = ckpt["params"]
    else:
        state = ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    model.to(device)
    return model


def _esrgan_tile_infer(
    model: RRDBNet,
    img_tensor: "torch.Tensor",
    tile: int,
    tile_pad: int,
    scale: int,
    half: bool,
    device: torch.device,
    out_size: "tuple[int,int] | None" = None,
) -> "torch.Tensor":
    """타일 단위 추론 (VRAM 절약). tile=0 이면 전체 이미지 한번에 처리.

    out_size: (out_H, out_W) — pixel_unshuffle 입력 시 원본×scale 크기를 명시적으로 전달
    tile_pad: 32 권장 (너무 작으면 타일 경계 이음매 발생)
    """
    if tile == 0:
        inp = img_tensor.half().to(device) if half else img_tensor.to(device)
        with torch.no_grad():
            return model(inp).float().cpu()

    b, c, h, w = img_tensor.shape
    out_h = out_size[0] if out_size else h * scale
    out_w = out_size[1] if out_size else w * scale
    output = torch.zeros(b, 3, out_h, out_w, dtype=torch.float32)

    tiles_x = math.ceil(w / tile)
    tiles_y = math.ceil(h / tile)

    for yi in range(tiles_y):
        for xi in range(tiles_x):
            # 타일 범위 (패딩 제외)
            in_x1 = xi * tile
            in_y1 = yi * tile
            in_x2 = min(in_x1 + tile, w)
            in_y2 = min(in_y1 + tile, h)

            # 패딩 포함 입력 범위
            pad_x1 = max(in_x1 - tile_pad, 0)
            pad_y1 = max(in_y1 - tile_pad, 0)
            pad_x2 = min(in_x2 + tile_pad, w)
            pad_y2 = min(in_y2 + tile_pad, h)

            tile_in = img_tensor[:, :, pad_y1:pad_y2, pad_x1:pad_x2]
            inp = tile_in.half().to(device) if half else tile_in.to(device)
            with torch.no_grad():
                tile_out = model(inp).float().cpu()

            # 실제 출력 배율
            s_x = tile_out.shape[3] / (pad_x2 - pad_x1)
            s_y = tile_out.shape[2] / (pad_y2 - pad_y1)

            # 패딩 오프셋
            left_pad   = in_x1 - pad_x1
            top_pad    = in_y1 - pad_y1
            right_pad  = pad_x2 - in_x2
            bottom_pad = pad_y2 - in_y2

            # 출력 타일에서 유효 영역
            ox1 = round(left_pad   * s_x)
            oy1 = round(top_pad    * s_y)
            ox2 = tile_out.shape[3] - round(right_pad  * s_x)
            oy2 = tile_out.shape[2] - round(bottom_pad * s_y)

            # 출력 버퍼 대상 위치
            out_x1 = round(in_x1 * s_x)
            out_y1 = round(in_y1 * s_y)
            out_x2 = min(round(in_x2 * s_x), out_w)
            out_y2 = min(round(in_y2 * s_y), out_h)

            copy_h = min(oy2 - oy1, out_y2 - out_y1)
            copy_w = min(ox2 - ox1, out_x2 - out_x1)
            if copy_h > 0 and copy_w > 0:
                output[:, :, out_y1:out_y1+copy_h, out_x1:out_x1+copy_w] = \
                    tile_out[:, :, oy1:oy1+copy_h, ox1:ox1+copy_w]

    return output


# ─────────────────────────────────────────────────────────────────────────────


@app.post("/upscale", response_model=ImageResponse)
def upscale(req: UpscaleRequest):
    """Real-ESRGAN 업스케일 (torch only — basicsr/realesrgan 패키지 불필요)

    model:
      RealESRGAN_x4plus         : 일반 사진/렌더 4x (권장)
      RealESRGAN_x4plus_anime_6B: 애니/일러스트 4x
      RealESRGAN_x2plus         : 일반 사진 2x (빠름)
    tile_size: 0=전체 한번에, 512=권장
    """
    global _esrgan_model, _esrgan_last_used
    import torch
    import numpy as np
    from PIL import Image

    MODEL_CFG = {
        "RealESRGAN_x4plus":         {"scale": 4, "num_block": 23, "num_in_ch": 3},
        "RealESRGAN_x4plus_anime_6B": {"scale": 4, "num_block": 6,  "num_in_ch": 3},
        "RealESRGAN_x2plus":          {"scale": 2, "num_block": 23, "num_in_ch": 12},  # pixel-unshuffle
    }
    cfg    = MODEL_CFG.get(req.model, MODEL_CFG["RealESRGAN_x4plus"])
    scale  = cfg["scale"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    half   = device.type == "cuda"

    pil_image = b64_to_pil(req.image_b64).convert("RGB")
    orig_w, orig_h = pil_image.size
    logger.info(f"[Upscale] {orig_w}x{orig_h} → {req.model} x{scale}, tile={req.tile_size}, half={half}")

    try:
        with _cache_lock:
            cache_key = req.model
            if _esrgan_model is not None and getattr(_esrgan_model, "_esrgan_name", None) != cache_key:
                logger.info(f"[Upscale] Model changed → unloading: {_esrgan_model._esrgan_name}")
                try:
                    _esrgan_model.to("cpu")
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                _esrgan_model = None

            if _esrgan_model is None:
                model_dir  = r"C:\Foundry\Griptape\models\realesrgan"
                model_path = os.path.join(model_dir, f"{req.model}.pth")
                os.makedirs(model_dir, exist_ok=True)

                if not os.path.exists(model_path):
                    logger.info(f"[Upscale] Downloading {req.model}.pth ...")
                    import urllib.request
                    url_map = {
                        "RealESRGAN_x4plus":          "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
                        "RealESRGAN_x4plus_anime_6B": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
                        "RealESRGAN_x2plus":          "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
                    }
                    urllib.request.urlretrieve(url_map[req.model], model_path)
                    logger.info(f"[Upscale] Downloaded → {model_path}")

                logger.info(f"[Upscale] Loading {req.model} on {device} (half={half}) ...")
                net = RRDBNet(
                    num_in_ch=cfg["num_in_ch"], num_out_ch=3,
                    num_feat=64, num_block=cfg["num_block"],
                    num_grow_ch=32, scale=scale,
                )
                net = _load_esrgan_weights(net, model_path, device)
                if half:
                    net = net.half()
                net._esrgan_name = cache_key
                _esrgan_model = net
                logger.info(f"[Upscale] {req.model} loaded.")
            else:
                _esrgan_model.to(device)

            _esrgan_last_used = time.time()

        # PIL → tensor [1,3,H,W] 0~1
        img_np = np.array(pil_image).astype(np.float32) / 255.0
        img_t  = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)

        # x2plus: pixel_unshuffle 전처리 [1,3,H,W] → [1,12,H/2,W/2]
        if cfg["num_in_ch"] == 12:
            img_t = F.pixel_unshuffle(img_t, downscale_factor=2)

        # 출력 크기 = 원본 × scale (pixel_unshuffle 후 H/W 변경되므로 명시)
        out_size = (orig_h * scale, orig_w * scale)

        out_t = _esrgan_tile_infer(
            model=_esrgan_model,
            img_tensor=img_t,
            tile=req.tile_size,
            tile_pad=32,
            scale=scale,
            half=half,
            device=device,
            out_size=out_size,
        )

        out_np = out_t.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()
        out_np = (out_np * 255.0).round().astype(np.uint8)
        result = Image.fromarray(out_np)

        logger.info(f"[Upscale] Done: {orig_w}x{orig_h} → {result.width}x{result.height}")
        return ImageResponse(
            image_b64=pil_to_b64(result),
            seed_used=0,
            width=result.width,
            height=result.height,
        )

    except Exception as e:
        logger.error(f"[Upscale] Failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/kontext", response_model=ImageResponse)
def kontext(req: KontextRequest):
    """FLUX.1-Kontext-dev: 레퍼런스 이미지 + 프롬프트 → 스타일/외형 유지 이미지 생성"""
    global _kontext_pipeline, _kontext_last_used, _current_task_id
    import torch
    from PIL import Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = req.seed if req.seed >= 0 else random.randint(0, 2**32 - 1)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    task_id = f"kontext_{int(time.time())}_{seed}"
    _current_task_id = task_id
    _cancel_event.clear()
    logger.info(f"[Task] Kontext starting: {task_id}")

    def cancel_callback(pipe, step, timestep, kwargs):
        if _cancel_event.is_set():
            logger.info(f"[Cancel] Kontext stopping at step {step}")
            pipe._interrupt = True
        return kwargs

    try:
        ref_image = b64_to_pil(req.image_b64).convert("RGB")
        orig_w, orig_h = ref_image.size

        if req.width > 0 and req.height > 0:
            out_w, out_h = (req.width // 16) * 16, (req.height // 16) * 16
        else:
            out_w, out_h = (orig_w // 16) * 16, (orig_h // 16) * 16

        logger.info(f"Kontext: {orig_w}x{orig_h} → {out_w}x{out_h}, steps={req.num_inference_steps}, seed={seed}")
        logger.info(f"  prompt: {req.prompt[:80]}...")

        with _cache_lock:
            if _kontext_pipeline is None:
                logger.info(f"Loading FLUX.1-Kontext-dev from {KONTEXT_MODEL_PATH}...")
                from diffusers import FluxKontextInpaintPipeline
                pipe = FluxKontextInpaintPipeline.from_pretrained(
                    KONTEXT_MODEL_PATH,
                    torch_dtype=torch.bfloat16,
                )
                try:
                    logger.info("Applying int8 quantization to transformer...")
                    from torchao.quantization import quantize_, Int8WeightOnlyConfig
                    quantize_(pipe.transformer, Int8WeightOnlyConfig())
                    logger.info("int8 quantization applied. Moving to GPU...")
                    pipe.to("cuda")
                    logger.info("Kontext pipeline on GPU (full, no offload).")
                except Exception as e:
                    logger.warning(f"int8 quantization failed ({e}), falling back to model_cpu_offload")
                    pipe.enable_model_cpu_offload()
                _kontext_pipeline = pipe
                logger.info("Kontext pipeline loaded.")
            else:
                try:
                    _kontext_pipeline.to(device)
                except Exception:
                    pass
            _kontext_last_used = time.time()

        import numpy as np
        from PIL import Image as PILImage
        mask = PILImage.fromarray(
            np.ones((ref_image.height, ref_image.width), dtype=np.uint8) * 255, mode="L"
        )

        result = _kontext_pipeline(
            image=ref_image,
            mask_image=mask,
            prompt=req.prompt,
            height=out_h,
            width=out_w,
            strength=req.strength,
            num_inference_steps=req.num_inference_steps,
            guidance_scale=req.guidance_scale,
            generator=generator,
            callback_on_step_end=cancel_callback,
        )
        img = result.images[0]
        logger.info(f"Kontext complete: {img.width}x{img.height}")
        return ImageResponse(image_b64=pil_to_b64(img), seed_used=seed, width=img.width, height=img.height)

    except Exception as e:
        logger.error(f"Kontext failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _current_task_id = None
        _cancel_event.clear()


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8088, log_level="info")
