"""FastAPI application entry-point.

Lifespan:
    On startup, the MCP server subprocess is started via langchain-mcp-adapters.
    MCP tools are loaded once and stored in app.state.tools so routes can access
    them without re-initialising per request.

    On shutdown, the MCP client connection is closed cleanly.
"""

import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langchain_mcp_adapters.client import MultiServerMCPClient

from creative_ops.api.routes import router
from creative_ops.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()

    # Start MCP server as a stdio subprocess.
    # The server process exposes generate_image, generate_video, validate_image.
    mcp_client = MultiServerMCPClient(
        {
            "creative": {
                "command": sys.executable,
                "args": ["-m", "creative_ops.mcp.server"],
                "transport": "stdio",
                "env": {
                    "MODAL_IMAGE_ENDPOINT": s.modal_image_endpoint,
                    "MODAL_VIDEO_ENDPOINT": s.modal_video_endpoint,
                },
            }
        }
    )

    raw_tools = await mcp_client.get_tools()
    # Convert list → dict for easy lookup by name
    tools: dict = {t.name: t for t in raw_tools}
    app.state.tools = tools
    print(f"✓ MCP tools loaded: {list(tools.keys())}")
    yield
    # MCP subprocess is cleaned up automatically when app exits


def create_app() -> FastAPI:
    import os
    import sys

    from gradio.routes import mount_gradio_app

    # Ensure project root is on sys.path so 'ui' package is importable.
    # main.py lives at src/creative_ops/api/main.py → root is 3 levels up.
    _project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

    from ui.app import demo as gradio_demo

    app = FastAPI(
        title="CreativeOps Agent API",
        description="Multi-agent orchestrator for AI creative content generation",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router, prefix="/workflow")
    mount_gradio_app(app, gradio_demo, path="/ui")
    return app


app = create_app()
