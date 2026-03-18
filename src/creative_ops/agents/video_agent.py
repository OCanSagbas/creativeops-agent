"""Video generation agent nodes.

validate_image_node  – calls the validate_image MCP tool (Pillow-based, no GPU)
generate_video_node  – tunes motion parameters with LLM, then calls the
                       generate_video MCP tool → LTX-Video Modal endpoint
"""

import base64
import json
import time

import httpx
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from creative_ops.config import get_settings
from creative_ops.graphs.state import GenerationMetadata, WorkflowBState
from creative_ops.observability.langfuse_setup import (
    log_error,
    log_gpu_cost,
    log_llm_cost,
    log_tool_call,
)

# ── Agent system prompt ───────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are an AI video generation specialist with deep expertise in LTX-Video image-to-video pipelines.

Your role is to tune motion and timing parameters based on the motion prompt to achieve the most coherent and
visually compelling video.

Parameter guidelines:
- num_frames (controls duration at 16 fps):
    • Quick action / burst shot     → 49  frames (~3 s)
    • Standard clip                 → 81  frames (~5 s)  ← default
    • Slow, atmospheric movement    → 97  frames (~6 s)
- fps: 16 for standard motion; 24 for smoother, cinematic footage.
- guidance_scale (motion adherence vs. creativity):
    • Strong, literal motion        → 6.0 – 7.0
    • Balanced                      → 4.0 – 5.0  ← default
    • Creative / loose              → 3.0

Analyse the motion prompt and the input image dimensions, then return optimal
parameters with a one-sentence reasoning."""


# ── Pydantic schema for structured LLM output ─────────────────────────────────


class VideoGenerationParams(BaseModel):
    num_frames: int = Field(default=81, description="Number of video frames to generate (49–97)")
    fps: int = Field(default=16, description="Output frames per second (16 or 24)")
    guidance_scale: float = Field(default=5.0, description="CFG guidance scale (3.0–7.0)")
    reasoning: str = Field(description="One-sentence explanation of parameter choices")


# ── Parameter tuning via LLM ──────────────────────────────────────────────────


async def _tune_video_params(
    motion_prompt: str,
    image_width: int,
    image_height: int,
    trace_id: str = "unknown",
) -> VideoGenerationParams:
    """Ask the LLM to select LTX-Video parameters for this motion prompt."""
    s = get_settings()
    llm = ChatGoogleGenerativeAI(
        model=s.gemini_model,
        google_api_key=s.gemini_api_key,
        temperature=0,
    ).with_structured_output(VideoGenerationParams)

    message = HumanMessage(
        content=(
            f"System: {_SYSTEM_PROMPT}\n\n"
            f"Motion prompt:           {motion_prompt}\n"
            f"Input image dimensions:  {image_width} x {image_height} px\n\n"
            f"Return optimal LTX-Video video generation parameters."
        )
    )

    response = await llm.ainvoke([message])
    result: VideoGenerationParams = response

    # Log LLM token usage if available
    if hasattr(response, "response_metadata"):
        usage = response.response_metadata.get("usage", {})
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
        if input_tokens > 0 or output_tokens > 0:
            log_llm_cost(
                trace_id=trace_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model=s.gemini_model,
            )

    return result


async def validate_image_node(
    state: WorkflowBState,
    tools: dict,
) -> WorkflowBState:
    """Validate the input image dimensions and format."""
    trace_id = state.get("run_id", "unknown")
    validate_image = tools["validate_image"]

    tool_input: dict = {}
    if state.get("image_base64"):
        tool_input["image_base64"] = state["image_base64"]
    elif state.get("image_url"):
        tool_input["image_url"] = state["image_url"]
    else:
        error_msg = "No input image provided"
        log_error(trace_id=trace_id, error_message=error_msg, tool_name="validate_image")
        return {**state, "image_valid": False, "error": error_msg}

    try:
        result_raw = await validate_image.ainvoke(tool_input)
    except Exception as exc:
        error_msg = f"Image validation failed: {str(exc)}"
        log_error(trace_id=trace_id, error_message=error_msg, tool_name="validate_image")
        return {**state, "image_valid": False, "error": error_msg}

    if hasattr(result_raw, "content"):
        result = json.loads(result_raw.content)
    elif isinstance(result_raw, str):
        result = json.loads(result_raw)
    else:
        result = result_raw

    # Use converted image if format was unsupported (e.g. MPO → JPEG)
    updated_image_b64 = result.get("converted_base64") or state.get("image_base64", "")

    if not result.get("valid"):
        error_msg = result.get("error", str(result.get("issues", [])))
        log_error(trace_id=trace_id, error_message=error_msg, tool_name="validate_image")

    return {
        **state,
        "image_base64": updated_image_b64,
        "image_valid": result.get("valid", False),
        "image_width": result.get("width", 0),
        "image_height": result.get("height", 0),
        "image_format": result.get("format", "UNKNOWN"),
        "validation_issues": result.get("issues", []),
        "error": None if result.get("valid") else result.get("error", str(result.get("issues", []))),
    }


async def generate_video_node(
    state: WorkflowBState,
    tools: dict,
) -> WorkflowBState:
    """Tune motion parameters with LLM, then invoke the generate_video MCP tool."""
    trace_id = state.get("run_id", "unknown")

    if not state.get("image_valid", False):
        error_msg = f"Image validation failed. {state.get('validation_issues')}"
        log_error(trace_id=trace_id, error_message=error_msg, tool_name="validate_image")
        return {**state, "error": f"Cannot generate video: {error_msg}"}

    generate_video = tools["generate_video"]

    # Prefer base64 over URL for Modal endpoint
    image_b64 = state.get("image_base64", "")
    if not image_b64 and state.get("image_url"):
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.get(state["image_url"])
                resp.raise_for_status()
                image_b64 = base64.b64encode(resp.content).decode()
        except Exception as exc:
            error_msg = f"Failed to fetch image from URL: {str(exc)}"
            log_error(trace_id=trace_id, error_message=error_msg, tool_name="image_fetch")
            return {**state, "error": error_msg}

    # Append QA feedback to motion prompt on retries
    motion_prompt = state["motion_prompt"]
    qa_result = state.get("qa_result")
    if qa_result and not qa_result["passed"] and qa_result.get("feedback"):
        motion_prompt = (
            f"{motion_prompt}. "
            f"Previous attempt feedback: {qa_result['feedback']}. "
            f"Fix these issues: {', '.join(qa_result.get('issues', []))}."
        )

    # 1. Parameter tuning — agent decides num_frames, fps, guidance from the motion prompt
    params = await _tune_video_params(
        motion_prompt=motion_prompt,
        image_width=state.get("image_width", 1024),
        image_height=state.get("image_height", 1024),
        trace_id=trace_id,
    )

    # Time the tool invocation
    call_start = time.time()

    try:
        result_raw = await generate_video.ainvoke(
            {
                "image_base64": image_b64,
                "motion_prompt": motion_prompt,
                "num_frames": params.num_frames,
                "fps": params.fps,
                "guidance_scale": params.guidance_scale,
            }
        )
    except Exception as exc:
        error_msg = f"Tool invocation failed: {str(exc)}"
        log_error(trace_id=trace_id, error_message=error_msg, tool_name="generate_video")
        return {**state, "error": f"Video generation failed: {error_msg}"}

    call_latency_ms = int((time.time() - call_start) * 1000)

    if hasattr(result_raw, "content"):
        result = json.loads(result_raw.content)
    elif isinstance(result_raw, str):
        result = json.loads(result_raw)
    else:
        result = result_raw

    if "error" in result:
        error_msg = result["error"]
        log_error(trace_id=trace_id, error_message=error_msg, tool_name="generate_video")
        # Return error in state instead of raising — allows graph to exit cleanly
        return {**state, "error": f"Video generation failed: {error_msg}"}

    metadata = GenerationMetadata(
        model_id=result.get("model_id", "Lightricks/LTX-Video-0.9.7-distilled"),
        num_frames=result.get("num_frames", params.num_frames),
        fps=result.get("fps", params.fps),
        duration_seconds=result.get("duration_seconds", 0.0),
        guidance_scale=result.get("guidance_scale", params.guidance_scale),
        seed=result.get("seed"),
        inference_time_ms=result.get("inference_time_ms", 0),
        gpu_cost_usd=result.get("gpu_cost_usd", 0.0),
    )

    # Log tool invocation latency and cost
    log_tool_call(
        trace_id=trace_id,
        tool_name="generate_video",
        latency_ms=call_latency_ms,
        cost_usd=metadata["gpu_cost_usd"],
    )

    log_gpu_cost(
        trace_id=trace_id,
        cost_usd=metadata["gpu_cost_usd"],
        tool_name="generate_video",
    )

    return {
        **state,
        "video_base64": result["video_base64"],
        "generation_metadata": metadata,
    }
