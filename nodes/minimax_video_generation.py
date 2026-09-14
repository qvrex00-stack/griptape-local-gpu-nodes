from __future__ import annotations

import logging
import random
from typing import Any

from griptape_nodes.exe_types.core_types import Parameter, ParameterGroup, ParameterMode
from griptape_nodes.exe_types.node_types import AsyncResult, BaseNode
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.exe_types.param_types.parameter_bool import ParameterBool
from griptape_nodes.exe_types.param_types.parameter_float import ParameterFloat
from griptape_nodes.exe_types.param_types.parameter_image import ParameterImage
from griptape_nodes.exe_types.param_types.parameter_int import ParameterInt
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.traits.options import Options

logger = logging.getLogger("griptape_nodes")

__all__ = ["MinimaxVideoGeneration"]

VIDEO_GEN_SERVER_URL = "http://127.0.0.1:8090"
GENERATION_MODES = ["Auto", "T2V", "I2V", "FL2VA", "R2V"]
RESOLUTION_OPTIONS = ["960x544", "544x960", "720x480", "480x720", "832x624", "624x832", "720x720"]


class MinimaxVideoGeneration(BaseNode):
    """Generate video locally with MiniMax-H3 FL2VA via video_gen_server (port 8090).
    Supports T2V, I2V, FL2VA, R2V, and Auto modes.
    """

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        super().__init__(name, metadata)
        self.category = "Video Nodes"
        self.description = "Generate video locally with MiniMax-H3 FL2VA (via video_gen_server, port 8090)."

        self.add_parameter(ParameterString(
            name="generation_mode", default_value="Auto",
            tooltip="Auto/T2V/I2V/FL2VA/R2V",
            allow_output=False, traits={Options(choices=GENERATION_MODES)},
            ui_options={"display_name": "Generation Mode"},
        ))
        self.add_parameter(ParameterString(
            name="prompt", tooltip="Motion and scene description.",
            multiline=True, placeholder_text="A dramatic aerial shot over misty mountains...",
            allow_output=False,
        ))
        self.add_parameter(ParameterImage(
            name="first_frame", tooltip="First-frame image (I2V / FL2VA modes).",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            ui_options={"display_name": "First Frame (optional)"},
        ))
        self.add_parameter(ParameterImage(
            name="last_frame", tooltip="Last-frame image (FL2VA mode only).",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            ui_options={"display_name": "Last Frame (optional)"},
        ))

        with ParameterGroup(name="Resolution", ui_options={"collapsed": False}) as res_group:
            ParameterString(
                name="resolution_preset", default_value="960x544",
                tooltip="Output resolution (WxH, multiples of 32).",
                allow_output=False, traits={Options(choices=RESOLUTION_OPTIONS)},
                ui_options={"display_name": "Resolution Preset"},
            )
            ParameterInt(name="width", default_value=960, tooltip="Custom width (overrides preset).",
                         allow_output=False, min_val=256, max_val=1920, step=32)
            ParameterInt(name="height", default_value=544, tooltip="Custom height (overrides preset).",
                         allow_output=False, min_val=256, max_val=1920, step=32)
        self.add_node_element(res_group)

        self.add_parameter(ParameterFloat(
            name="duration_seconds", default_value=5.0,
            tooltip="Video duration in seconds (5-15 recommended).",
            allow_output=False, min_val=1.0, max_val=15.0,
        ))
        self.add_parameter(ParameterInt(
            name="num_inference_steps", default_value=30,
            tooltip="Denoising steps (more = higher quality, slower).",
            allow_output=False, min_val=10, max_val=100,
        ))
        self.add_parameter(ParameterBool(
            name="randomize_seed", default_value=True,
            tooltip="Pick a fresh random seed on every run.", allow_output=False,
        ))
        self.add_parameter(ParameterInt(
            name="seed", default_value=42,
            tooltip="Random seed (used when randomize_seed is off).", allow_output=False,
        ))
        self.add_parameter(ParameterString(
            name="server_url", default_value=VIDEO_GEN_SERVER_URL,
            tooltip="video_gen_server base URL (default: http://127.0.0.1:8090).",
            allow_output=False, ui_options={"display_name": "Server URL"},
        ))
        self.add_parameter(Parameter(
            name="video", default_value=None, tooltip="Generated video.",
            type="VideoUrlArtifact", output_type="VideoUrlArtifact",
            allowed_modes={ParameterMode.OUTPUT}, settable=False,
            ui_options={"pulse_on_run": True},
        ))
        self._output_file = ProjectFileParameter(
            node=self, name="output_file", default_filename="minimax_output.mp4",
        )
        self._output_file.add_parameter()

    def _artifact_to_local_path(self, artifact: Any) -> str | None:
        if artifact is None:
            return None
        loc = None
        if isinstance(artifact, str):
            loc = artifact
        elif isinstance(artifact, dict):
            loc = artifact.get("value") or artifact.get("url") or artifact.get("path")
        else:
            for attr in ("value", "url", "location", "path"):
                if hasattr(artifact, attr):
                    try:
                        val = getattr(artifact, attr)
                        if val:
                            loc = str(val)
                            break
                    except Exception:
                        pass
            if not loc:
                loc = str(artifact)

        if not loc or not isinstance(loc, str):
            return None

        if "localhost" in loc and "/staticfiles/" in loc:
            filename = loc.split("/staticfiles/")[-1].split("?")[0]
            import os
            local_path = os.path.join("C:/Foundry/Griptape/inputs", filename)
            if os.path.exists(local_path):
                return local_path

        for prefix in ("file:///", "file://"):
            if loc.startswith(prefix):
                loc = loc[len(prefix):]
                break
        return loc or None

    def process(self) -> AsyncResult[None]:
        import requests
        from griptape.artifacts import VideoUrlArtifact

        self.parameter_output_values["video"] = None

        server_url = (self.get_parameter_value("server_url") or VIDEO_GEN_SERVER_URL).rstrip("/")
        prompt = self.get_parameter_value("prompt") or ""
        mode = self.get_parameter_value("generation_mode") or "Auto"
        duration = float(self.get_parameter_value("duration_seconds") or 5.0)
        steps = int(self.get_parameter_value("num_inference_steps") or 30)
        randomize = self.get_parameter_value("randomize_seed")
        seed = int(self.get_parameter_value("seed") or 42)

        if randomize:
            seed = random.randint(0, 2**32 - 1)
            self.set_parameter_value("seed", seed)

        preset = self.get_parameter_value("resolution_preset") or "960x544"
        w_param = int(self.get_parameter_value("width") or 960)
        h_param = int(self.get_parameter_value("height") or 544)
        try:
            pw, ph = (int(x) for x in preset.split("x"))
        except ValueError:
            pw, ph = 960, 544
        width = (w_param // 32) * 32
        height = (h_param // 32) * 32

        first_frame_path = self._artifact_to_local_path(self.get_parameter_value("first_frame"))
        last_frame_path = self._artifact_to_local_path(self.get_parameter_value("last_frame"))

        if not prompt.strip():
            raise ValueError(f"{self.name}: Prompt is required.")

        try:
            requests.get(f"{server_url}/health", timeout=5)
        except Exception:
            raise RuntimeError(
                f"{self.name}: video_gen_server not reachable at {server_url}. "
                "Ensure video_gen_server/server.py is running on port 8090."
            )

        payload = {
            "prompt": prompt,
            "generation_mode": mode,
            "first_frame_path": first_frame_path or "",
            "last_frame_path": last_frame_path or "",
            "reference_paths": None,
            "width": width,
            "height": height,
            "duration_seconds": duration,
            "num_inference_steps": steps,
            "seed": seed,
        }
        logger.info("[MinimaxVideoGeneration] %s %dx%d %.1fs %dsteps seed=%d first_frame=%s",
                    mode, width, height, duration, steps, seed, first_frame_path)

        try:
            resp = requests.post(f"{server_url}/minimax/generate", json=payload, timeout=1800)
            resp.raise_for_status()
        except requests.exceptions.Timeout:
            raise RuntimeError(f"{self.name}: Request timed out (30 min). Check GPU / server logs.")
        except requests.exceptions.HTTPError as exc:
            detail = ""
            try:
                detail = exc.response.json().get("detail", "")
            except Exception:
                pass
            raise RuntimeError(f"{self.name}: Server error - {exc} {detail}") from exc
        except Exception as exc:
            raise RuntimeError(f"{self.name}: Request failed - {exc}") from exc

        result = resp.json()
        video_path: str = result["video_path"]
        logger.info("[MinimaxVideoGeneration] Done in %ss -> %s",
                    result.get("elapsed_seconds", "?"), video_path)

        dest = self._output_file.build_file()
        import shutil
        shutil.copy2(video_path, dest.location)

        video_artifact = VideoUrlArtifact(dest.location)
        self.parameter_output_values["video"] = video_artifact
        self.publish_update_to_parameter("video", video_artifact)
