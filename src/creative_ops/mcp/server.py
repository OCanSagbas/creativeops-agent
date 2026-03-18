"""MCP (Model Context Protocol) server exposing creative generation tools.

This server wraps the self-hosted Modal GPU endpoints as MCP tools so that
any LangGraph agent can call them through a standardised tool interface without
knowing the underlying HTTP implementation.

Transport: stdio (runs as a subprocess of the FastAPI app at startup)

Tools exposed:
    generate_image   – calls the FLUX.1-schnell Modal endpoint
    generate_video   – calls the LTX-Video Modal endpoint
    validate_image   – validates image dimensions/format locally (Pillow)

Run standalone (for testing):
    python -m creative_ops.mcp.server
"""

import asyncio
import base64
import io
import json
import os

import httpx
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

# Read endpoint URLs from environment (set by the parent FastAPI process)
IMAGE_ENDPOINT = os.environ.get("MODAL_IMAGE_ENDPOINT", "http://localhost:9001/generate")
VIDEO_ENDPOINT = os.environ.get("MODAL_VIDEO_ENDPOINT", "http://localhost:9002/generate")

# HTTP timeout: inference can take up to 3 minutes for video
HTTP_TIMEOUT = httpx.Timeout(300.0, connect=10.0)

server = Server("creative-ops-mcp")


# ── Tool schemas ──────────────────────────────────────────────────────────────

TOOLS: list[Tool] = [
    Tool(
        name="generate_image",
        description=(
            "Generate an image using FLUX.1-schnell (self-hosted on Modal A10G GPU). "
            "Accepts a text prompt and optional style parameters. "
            "Returns a base64-encoded PNG and generation metadata including GPU cost."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Full text prompt for image generation",
                },
                "width": {
                    "type": "integer",
                    "default": 1024,
                    "description": "Image width in pixels (must be multiple of 64)",
                },
                "height": {
                    "type": "integer",
                    "default": 1024,
                    "description": "Image height in pixels (must be multiple of 64)",
                },
                "num_inference_steps": {
                    "type": "integer",
                    "default": 4,
                    "description": "Number of denoising steps (4 recommended for schnell)",
                },
                "guidance_scale": {
                    "type": "number",
                    "default": 0.0,
                    "description": "CFG guidance scale (0.0 for FLUX schnell)",
                },
                "seed": {
                    "type": "integer",
                    "description": "Random seed for reproducibility (optional)",
                },
            },
            "required": ["prompt"],
        },
    ),
    Tool(
        name="generate_video",
        description=(
            "Generate a video from an input image using LTX-Video-0.9.7-distilled (self-hosted on Modal L40S GPU). "
            "Takes a base64-encoded image and a motion prompt describing camera/subject movement. "
            "Returns a base64-encoded MP4 and generation metadata including GPU cost."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "image_base64": {
                    "type": "string",
                    "description": "Base64-encoded input image (PNG or JPEG)",
                },
                "motion_prompt": {
                    "type": "string",
                    "description": "Text describing desired motion, camera movement, and effects",
                },
                "num_frames": {
                    "type": "integer",
                    "default": 81,
                    "description": "Number of video frames to generate",
                },
                "fps": {
                    "type": "integer",
                    "default": 16,
                    "description": "Output video frames per second",
                },
                "guidance_scale": {
                    "type": "number",
                    "default": 5.0,
                    "description": "CFG guidance scale",
                },
                "seed": {
                    "type": "integer",
                    "description": "Random seed for reproducibility (optional)",
                },
            },
            "required": ["image_base64", "motion_prompt"],
        },
    ),
    Tool(
        name="validate_image",
        description=(
            "Validate an image's dimensions, format, and integrity before video generation. "
            "Accepts a base64-encoded image or a URL. "
            "Returns validation status, dimensions, and format."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "image_base64": {
                    "type": "string",
                    "description": "Base64-encoded image to validate",
                },
                "image_url": {
                    "type": "string",
                    "description": "URL of the image to validate (alternative to image_base64)",
                },
                "min_width": {
                    "type": "integer",
                    "default": 256,
                    "description": "Minimum acceptable width in pixels",
                },
                "min_height": {
                    "type": "integer",
                    "default": 256,
                    "description": "Minimum acceptable height in pixels",
                },
            },
        },
    ),
]


# ── Tool handlers ─────────────────────────────────────────────────────────────


@server.list_tools()
async def list_tools() -> list[Tool]:
    return TOOLS


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "generate_image":
        result = await _generate_image(arguments)
    elif name == "generate_video":
        result = await _generate_video(arguments)
    elif name == "validate_image":
        result = await _validate_image(arguments)
    else:
        result = {"error": f"Unknown tool: {name}"}

    return [TextContent(type="text", text=json.dumps(result))]


async def _generate_image(args: dict) -> dict:
    """Call the Modal FLUX.1-schnell endpoint."""
    payload = {
        "prompt": args["prompt"],
        "width": args.get("width", 1024),
        "height": args.get("height", 1024),
        "num_inference_steps": args.get("num_inference_steps", 4),
        "guidance_scale": args.get("guidance_scale", 0.0),
    }
    if "seed" in args:
        payload["seed"] = args["seed"]

    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT, follow_redirects=True) as client:
        response = await client.post(IMAGE_ENDPOINT, json=payload)
        response.raise_for_status()
        return response.json()


async def _generate_video(args: dict) -> dict:
    """Call the Modal LTX-Video endpoint."""
    payload = {
        "image_base64": args["image_base64"],
        "motion_prompt": args["motion_prompt"],
        "num_frames": args.get("num_frames", 81),
        "fps": args.get("fps", 16),
        "guidance_scale": args.get("guidance_scale", 5.0),
    }
    if "seed" in args:
        payload["seed"] = args["seed"]

    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT, follow_redirects=True) as client:
        response = await client.post(VIDEO_ENDPOINT, json=payload)
        response.raise_for_status()
        return response.json()


async def _validate_image(args: dict) -> dict:
    """Validate image locally using Pillow — no GPU needed."""
    from PIL import Image, UnidentifiedImageError

    min_width = args.get("min_width", 256)
    min_height = args.get("min_height", 256)

    try:
        if "image_base64" in args and args["image_base64"]:
            img_bytes = base64.b64decode(args["image_base64"])
        elif "image_url" in args and args["image_url"]:
            async with httpx.AsyncClient(timeout=httpx.Timeout(30.0), follow_redirects=True) as client:
                resp = await client.get(args["image_url"])
                resp.raise_for_status()
                img_bytes = resp.content
        else:
            return {"valid": False, "error": "Either image_base64 or image_url must be provided"}

        img = Image.open(io.BytesIO(img_bytes))
        width, height = img.size
        fmt = img.format or "UNKNOWN"

        # Auto-convert unsupported formats (MPO, TIFF, BMP, etc.) to JPEG
        converted_base64 = None
        if fmt not in ("PNG", "JPEG", "WEBP"):
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=95)
            converted_base64 = base64.b64encode(buf.getvalue()).decode()
            fmt = "JPEG"  # treat as JPEG after conversion

        issues = []
        if width < min_width:
            issues.append(f"Width {width}px is below minimum {min_width}px")
        if height < min_height:
            issues.append(f"Height {height}px is below minimum {min_height}px")

        result = {
            "valid": len(issues) == 0,
            "width": width,
            "height": height,
            "format": fmt,
            "mode": img.mode,
            "issues": issues,
        }
        if converted_base64:
            result["converted_base64"] = converted_base64
        return result

    except UnidentifiedImageError:
        return {"valid": False, "error": "Cannot identify image format"}
    except Exception as exc:
        return {"valid": False, "error": str(exc)}


# ── Entry-point ───────────────────────────────────────────────────────────────


async def main() -> None:
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())
