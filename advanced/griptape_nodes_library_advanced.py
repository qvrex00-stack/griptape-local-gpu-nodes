import logging

from griptape_nodes.node_library.advanced_node_library import AdvancedNodeLibrary
from griptape_nodes.node_library.library_registry import Library, LibrarySchema
from griptape_nodes.retained_mode.events.base_events import RequestPayload, ResultPayload
from griptape_nodes.retained_mode.events.workflow_events import (
    PublishWorkflowRegisteredEventData,
    PublishWorkflowRequest,
)
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes

from griptape_nodes_library.publish_workflow.local_publish_options import get_local_publish_options

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("griptape_nodes")


def _publish_workflow_request_handler(request: RequestPayload) -> ResultPayload:
    if not isinstance(request, PublishWorkflowRequest):
        msg = f"Expected PublishWorkflowRequest, got {type(request).__name__}"
        raise TypeError(msg)
    from griptape_nodes_library.publish_workflow.local_publisher import LocalPublisher

    publisher = LocalPublisher(
        workflow_name=request.workflow_name,
        metadata=request.metadata,
        pickle_control_flow_result=request.pickle_control_flow_result,
    )
    return publisher.publish_workflow()


class GriptapeNodesLibraryAdvanced(AdvancedNodeLibrary):
    """Advanced library implementation for the default Griptape Nodes Library."""

    def before_library_nodes_loaded(self, library_data: LibrarySchema, library: Library) -> None:  # noqa: ARG002
        msg = f"Starting to load nodes for '{library_data.name}' library..."
        logger.info(msg)

    def after_library_nodes_loaded(self, library_data: LibrarySchema, library: Library) -> None:  # noqa: ARG002
        GriptapeNodes.LibraryManager().on_register_event_handler(
            request_type=PublishWorkflowRequest,
            handler=_publish_workflow_request_handler,
            library_data=library_data,
            event_data=PublishWorkflowRegisteredEventData(
                start_flow_node_type="StartFlow",
                start_flow_node_library_name=library_data.name,
                end_flow_node_type="EndFlow",
                end_flow_node_library_name=library_data.name,
                get_publish_options=get_local_publish_options,
            ),
        )
        # model_server (port 8088) 자동 시작
        _start_server(
            name="ModelServer",
            env_key="GRIPTAPE_MODEL_SERVER_DIR",
            default_rel_path=("model_server",),  # griptape_dir/model_server
            health_url="http://127.0.0.1:8088/health",
        )


def _start_server(name: str, env_key: str, default_rel_path: tuple, health_url: str) -> None:
    """범용 로컬 서버 자동 시작 헬퍼"""
    import subprocess
    import sys
    import os
    import threading

    # 서버 디렉토리 결정
    custom = os.environ.get(env_key)
    if custom:
        server_dir = os.path.normpath(custom)
    else:
        # 이 파일 위치 기준으로 griptape_dir 역산
        # advanced/ → model_server_lib/ → libraries/ → griptape_dir/
        this_dir = os.path.dirname(os.path.abspath(__file__))
        griptape_dir = os.path.normpath(os.path.join(this_dir, "..", "..", ".."))
        server_dir = os.path.normpath(os.path.join(griptape_dir, *default_rel_path))

    if sys.platform == "win32":
        python = os.path.join(server_dir, ".venv", "Scripts", "python.exe")
    else:
        python = os.path.join(server_dir, ".venv", "bin", "python")

    script = os.path.join(server_dir, "server.py")

    # 이미 실행 중이면 스킵
    try:
        import urllib.request
        urllib.request.urlopen(health_url, timeout=2)
        logger.info(f"[{name}] Already running at {health_url}")
        return
    except Exception:
        pass

    if not os.path.exists(python) or not os.path.exists(script):
        logger.warning(f"[{name}] Not found at: {server_dir}")
        logger.warning(f"[{name}] Set {env_key} or run install.py")
        return

    def _run():
        try:
            logger.info(f"[{name}] Starting from: {server_dir}")
            kwargs = {"cwd": server_dir}
            if sys.platform == "win32":
                kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE
            subprocess.Popen([python, script], **kwargs)
            logger.info(f"[{name}] Started at {health_url}")
        except Exception as e:
            logger.warning(f"[{name}] Failed to start: {e}")

    threading.Thread(target=_run, daemon=True).start()
