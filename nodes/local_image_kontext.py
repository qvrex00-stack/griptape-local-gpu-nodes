from __future__ import annotations

import base64
import io
import logging
import random
from typing import Any

from griptape.artifacts import ImageUrlArtifact
from griptape_nodes.exe_types.core_types import ParameterMode, ControlParameterInput, ControlParameterOutput
from griptape_nodes.exe_types.node_types import AsyncResult, BaseNode
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.exe_types.param_types.parameter_bool import ParameterBool
from griptape_nodes.exe_types.param_types.parameter_float import ParameterFloat
from griptape_nodes.exe_types.param_types.parameter_image import ParameterImage
from griptape_nodes.exe_types.param_types.parameter_int import ParameterInt
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.files.file import File
from griptape_nodes.traits.clamp import Clamp

logger = logging.getLogger("griptape_nodes")

__all__ = ["LocalImageKontext"]

SERVER_URL = "http://127.0.0.1:8088"


def resolve_pil(param_val):
    from PIL import Image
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


class LocalImageKontext(BaseNode):
    """
    FLUX.1-Kontext-dev: reference image + prompt -> style-consistent image generation

    FLUX family model - negative_prompt not supported.
    Use guidance_scale and strength to control transformation intensity.
    """

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        super().__init__(name, metadata)
        self.category = "Image Nodes"
        self.description = (
            "FLUX.1-Kontext-dev: reference image + prompt -> style-consistent image. "
            "Supports illustration, 3D render, photo."
        )

        flow_in = ControlParameterInput(
            name="exec_in",
            tooltip="Input flow for looping/sequencing"
        )
        flow_in.ui_options = {"display_name": "Flow In"}
        self.add_parameter(flow_in)

        flow_out = ControlParameterOutput(
            name="exec_out",
            tooltip="Output flow for looping/sequencing"
        )
        flow_out.ui_options = {"display_name": "Flow Out"}
        self.add_parameter(flow_out)

        self.add_parameter(
            ParameterImage(
                name="reference_image",
                tooltip=(
                    "Reference image (required)\n"
                    "The style/appearance/character of this image is maintained while transforming per prompt.\n"
                    "Supports illustration, 3D render, and photo."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )
        )
        self.add_parameter(
            ParameterString(
                name="prompt",
                tooltip=(
                    "Transformation description\n"
                    "e.g. 'The cat is wearing a wizard hat'\n"
                    "Describe ONLY what changes. Model maintains everything else.\n\n"
                    "FLUX family - negative_prompt not supported."
                ),
                multiline=True,
                placeholder_text="The cat is wearing a wizard hat",
                allow_output=False,
            )
        )

        self.add_parameter(
            ParameterInt(
                name="num_inference_steps",
                default_value=28,
                tooltip="Inference steps (recommended: 28~50)",
                allow_output=False,
                traits={Clamp(min_val=1, max_val=100)},
            )
        )
        self.add_parameter(
            ParameterFloat(
                name="strength",
                default_value=1.0,
                tooltip=(
                    "Init Image Creativity (same as ComfyUI strength)\n"
                    "1.0 = fully regenerate (maximum change)\n"
                    "0.7 = keep 30% of original\n"
                    "0.5 = keep 50% of original (precise editing)\n"
                    "0.3 = keep 70% of original (subtle adjustment)"
                ),
                allow_output=False,
                traits={Clamp(min_val=0.0, max_val=1.0)},
            )
        )
        self.add_parameter(
            ParameterFloat(
                name="guidance_scale",
                default_value=3.5,
                tooltip=(
                    "Transformation intensity\n"
                    "2.5 = close to original\n"
                    "3.5 = balanced (default)\n"
                    "5.0~7.0 = strong transformation"
                ),
                allow_output=False,
                traits={Clamp(min_val=1.0, max_val=10.0)},
            )
        )
        self.add_parameter(
            ParameterInt(
                name="width",
                default_value=0,
                tooltip=(
                    "Output width (0 = Auto Resize to Optimal Bucket)\n"
                    "FLUX is trained up to 1MP and auto-snaps to best resolutions.\n"
                    "Examples: 1024x1024 (1:1), 832x1248 (2:3), 1248x832 (3:2), 768x1344 (9:16)"
                ),
                allow_output=False,
                traits={Clamp(min_val=0, max_val=2048)},
            )
        )
        self.add_parameter(
            ParameterInt(
                name="height",
                default_value=0,
                tooltip=(
                    "Output height (0 = Auto Resize to Optimal Bucket)\n"
                    "Leave as 0 for optimal quality and composition."
                ),
                allow_output=False,
                traits={Clamp(min_val=0, max_val=2048)},
            )
        )
        self.add_parameter(
            ParameterBool(
                name="randomize_seed",
                default_value=True,
                tooltip="Randomize seed on each run",
                allow_output=False,
            )
        )
        self.add_parameter(
            ParameterInt(
                name="seed",
                default_value=42,
                tooltip="Random seed",
                allow_output=False,
            )
        )

        self.add_parameter(
            ParameterImage(
                name="output",
                tooltip="Generated image",
                allowed_modes={ParameterMode.OUTPUT, ParameterMode.PROPERTY},
                settable=False,
                pulse_on_run=True,
            )
        )

        self._output_file = ProjectFileParameter(
            node=self,
            name="output_file",
            default_filename="kontext_output.png",
        )
        self._output_file.add_parameter()

    def process(self) -> AsyncResult[None]:
        self.parameter_output_values["output"] = None

        import requests

        ref_image_param = self.get_parameter_value("reference_image")
        prompt          = self.get_parameter_value("prompt") or ""
        steps           = self.get_parameter_value("num_inference_steps") or 28
        strength        = self.get_parameter_value("strength")
        guidance        = self.get_parameter_value("guidance_scale") or 3.5
        width           = self.get_parameter_value("width") or 0
        height          = self.get_parameter_value("height") or 0
        seed            = self.get_parameter_value("seed") or 42

        if strength is None:
            strength = 1.0

        if not ref_image_param:
            raise ValueError("reference_image is required.")
        if not prompt:
            raise ValueError("prompt is required.")

        try:
            requests.get(f"{SERVER_URL}/health", timeout=3)
        except Exception:
            raise RuntimeError(
                "Model server is not running! "
                "Please start model_server/server.py (port 8088)"
            )

        pil_ref = resolve_pil(ref_image_param).convert("RGB")

        def pil_to_b64(img):
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode()

        payload = {
            "prompt": prompt,
            "image_b64": pil_to_b64(pil_ref),
            "num_inference_steps": steps,
            "strength": float(strength),
            "guidance_scale": float(guidance),
            "seed": seed,
            "width": width,
            "height": height,
        }

        logger.info(
            f"LocalImageKontext: {pil_ref.size}, steps={steps}, "
            f"strength={strength}, guidance={guidance}, seed={seed}"
        )
        logger.info(f"  prompt: {prompt[:80]}")

        try:
            resp = requests.post(
                f"{SERVER_URL}/kontext",
                json=payload,
                timeout=1800,
            )
            resp.raise_for_status()
        except requests.exceptions.Timeout:
            try:
                requests.post(f"{SERVER_URL}/cancel", timeout=3)
            except Exception:
                pass
            raise RuntimeError("Kontext timed out (30min). Cancel signal sent.")
        except Exception as e:
            raise RuntimeError(f"Server request failed: {e}")

        result    = resp.json()
        img_bytes = base64.b64decode(result["image_b64"])
        dest      = self._output_file.build_file()
        saved     = dest.write_bytes(img_bytes)

        url_artifact = ImageUrlArtifact(saved.location)
        self.set_parameter_value("output", url_artifact)
        self.publish_update_to_parameter("output", url_artifact)
        logger.info(f"Kontext success: {saved.name} (seed={result['seed_used']})")

    def validate_before_workflow_run(self) -> list[Exception] | None:
        if self.get_parameter_value("randomize_seed"):
            import random
            self.set_parameter_value("seed", random.randint(0, 2**32 - 1))
        if hasattr(super(), "validate_before_workflow_run"):
            return super().validate_before_workflow_run()
        return None

    def get_next_control_output(self):
        return self.get_parameter_by_name("exec_out")
