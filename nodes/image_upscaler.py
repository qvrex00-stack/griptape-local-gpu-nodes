from __future__ import annotations

import base64
import io
import logging
from typing import Any

from griptape.artifacts import ImageUrlArtifact
from griptape_nodes.exe_types.core_types import ParameterMode
from griptape_nodes.exe_types.node_types import AsyncResult, BaseNode
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.exe_types.param_types.parameter_image import ParameterImage
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.traits.options import Options

logger = logging.getLogger("griptape_nodes")

__all__ = ["ImageUpscaler"]

SERVER_URL = "http://127.0.0.1:8088"

MODEL_OPTIONS = [
    "RealESRGAN_x4plus",
    "RealESRGAN_x4plus_anime_6B",
    "RealESRGAN_x2plus",
]

SCALE_OPTIONS = ["2x", "4x"]


class ImageUpscaler(BaseNode):
    """
    Real-ESRGAN 이미지 업스케일러 (via local model server).

    - RealESRGAN_x4plus        : 일반 사진/렌더 4x 업스케일 (선명, 노이즈 제거)
    - RealESRGAN_x4plus_anime_6B: 애니/일러스트 4x 업스케일 (선 살림)
    - RealESRGAN_x2plus        : 일반 사진 2x 업스케일 (빠름)
    """

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        super().__init__(name, metadata)
        self.category = "Image Nodes"
        self.description = "Upscale images using Real-ESRGAN (via local model server). Fast, high-quality, no prompt needed."

        self.add_parameter(
            ParameterImage(
                name="input_image",
                tooltip="Image to upscale",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )
        )

        self.add_parameter(
            ParameterString(
                name="scale",
                default_value="4x",
                tooltip=(
                    "업스케일 배율\n"
                    "2x = 원본의 2배 해상도\n"
                    "4x = 원본의 4배 해상도"
                ),
                allow_output=False,
                traits={Options(choices=SCALE_OPTIONS)},
                ui_options={"display_name": "Scale"},
            )
        )

        self.add_parameter(
            ParameterString(
                name="model",
                default_value=MODEL_OPTIONS[0],
                tooltip=(
                    "Real-ESRGAN model\n"
                    "x4plus         : 일반 사진/렌더 (권장)\n"
                    "x4plus_anime_6B: 애니/일러스트\n"
                    "x2plus         : 2x 전용 (빠름, 2x 선택 시 권장)"
                ),
                allow_output=False,
                traits={Options(choices=MODEL_OPTIONS)},
                ui_options={"display_name": "Model"},
            )
        )

        self.add_parameter(
            ParameterImage(
                name="output",
                tooltip="Upscaled image",
                allowed_modes={ParameterMode.OUTPUT, ParameterMode.PROPERTY},
                settable=False,
                pulse_on_run=True,
            )
        )

        self._output_file = ProjectFileParameter(
            node=self,
            name="output_file",
            default_filename="upscaled.png",
        )
        self._output_file.add_parameter()

    def process(self) -> AsyncResult[None]:
        self.parameter_output_values["output"] = None

        import requests
        from PIL import Image
        from griptape_nodes.files.file import File

        image_param = self.get_parameter_value("input_image")
        scale_str   = self.get_parameter_value("scale") or "4x"
        model       = self.get_parameter_value("model") or MODEL_OPTIONS[0]

        if not image_param:
            raise ValueError("input_image is required.")

        # "2x" / "4x" → 정수
        scale_int = int(scale_str.replace("x", ""))

        # scale과 model 조합 검증 및 자동 보정
        if scale_int == 2 and "x4" in model:
            logger.warning(
                f"[Upscaler] scale=2x 인데 model={model} (4x 모델)입니다. "
                "RealESRGAN_x2plus로 자동 변경합니다."
            )
            model = "RealESRGAN_x2plus"
        elif scale_int == 4 and model == "RealESRGAN_x2plus":
            logger.warning(
                "[Upscaler] scale=4x 인데 model=RealESRGAN_x2plus (2x 모델)입니다. "
                "RealESRGAN_x4plus로 자동 변경합니다."
            )
            model = "RealESRGAN_x4plus"

        # 서버 헬스체크
        try:
            requests.get(f"{SERVER_URL}/health", timeout=3)
        except Exception:
            raise RuntimeError(
                "Model server is not running!\n"
                "Please start: C:\\Foundry\\Griptape\\model_server\\start_server.bat"
            )

        # 이미지 → PIL → base64
        def resolve_pil(param_val):
            image_path = None
            if isinstance(param_val, str):
                image_path = param_val
            elif hasattr(param_val, "value"):
                image_path = param_val.value
            elif isinstance(param_val, dict) and "value" in param_val:
                image_path = param_val["value"]
            if image_path:
                try:
                    resolved = File(image_path).resolve()
                    path = resolved.location if hasattr(resolved, "location") else str(resolved)
                except Exception:
                    path = image_path
                return Image.open(path)
            raise ValueError("Could not extract image.")

        pil_image = resolve_pil(image_param).convert("RGB")
        orig_w, orig_h = pil_image.size

        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        image_b64 = base64.b64encode(buf.getvalue()).decode()

        payload = {
            "image_b64": image_b64,
            "model": model,
            "tile_size": 512,   # 내부 고정값, RTX 5090 기준 최적
        }

        logger.info(
            f"ImageUpscaler: {orig_w}x{orig_h} → {scale_str} "
            f"({orig_w * scale_int}x{orig_h * scale_int}), model={model}"
        )

        try:
            resp = requests.post(f"{SERVER_URL}/upscale", json=payload, timeout=300)
            resp.raise_for_status()
        except Exception as e:
            raise RuntimeError(f"Upscale request failed: {e}")

        result    = resp.json()
        img_bytes = base64.b64decode(result["image_b64"])
        out_w     = result.get("width", 0)
        out_h     = result.get("height", 0)

        dest  = self._output_file.build_file()
        saved = dest.write_bytes(img_bytes)

        url_artifact = ImageUrlArtifact(saved.location)
        self.set_parameter_value("output", url_artifact)
        self.publish_update_to_parameter("output", url_artifact)
        logger.info(
            f"Upscale success: {orig_w}x{orig_h} → {out_w}x{out_h}, saved={saved.name}"
        )
