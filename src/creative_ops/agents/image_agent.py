"""Image generation agent node.

Manages prompt engineering, model selection, and parameter tuning for
FLUX.1-schnell (self-hosted on Modal A10G GPU).

The agent uses an LLM to analyse the creative brief and decide optimal
generation parameters (dimensions, inference steps) before calling the
generate_image MCP tool.

Tools used:
    generate_image  (MCP tool, loaded at runtime via langchain-mcp-adapters)
"""

import json
import time

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from creative_ops.config import get_settings
from creative_ops.graphs.state import GenerationMetadata, WorkflowAState
from creative_ops.observability.langfuse_setup import (
    log_error,
    log_gpu_cost,
    log_llm_cost,
    log_tool_call,
)

# ── Agent system prompt ───────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are an AI image generation specialist with deep expertise in SDXL-Lightning diffusion models.

Your role is to select optimal generation parameters based on the creative brief.

Parameter guidelines:
- width / height (must be multiples of 8):
    • Square composition (default)    → 1024 x 1024
    • Landscape / environment scene   → 1280 x 768
    • Portrait / character close-up   → 768 x 1280
    • Cinematic wide-shot             → 1344 x 768
- num_inference_steps: 4 for standard quality (SDXL-Lightning is distilled — do not exceed 8).
- guidance_scale: Always 0.0 for SDXL-Lightning (distilled model).

Analyse the style, subject and environment and return the optimal parameters
with a one-sentence reasoning."""


# ── Pydantic schema for structured LLM output ─────────────────────────────────


class ImageGenerationParams(BaseModel):
    width: int = Field(default=1024, description="Image width in pixels (multiple of 64)")
    height: int = Field(default=1024, description="Image height in pixels (multiple of 64)")
    num_inference_steps: int = Field(default=4, description="Denoising steps (4–8)")
    guidance_scale: float = Field(default=0.0, description="CFG scale (always 0.0 for FLUX schnell)")
    reasoning: str = Field(description="One-sentence explanation of parameter choices")


# ── Parameter tuning via LLM ──────────────────────────────────────────────────


async def _tune_params(
    enriched_prompt: str,
    style: str,
    subject: str,
    environment: str,
    trace_id: str = "unknown",
) -> ImageGenerationParams:
    """Ask the LLM to select generation parameters for this creative brief."""
    s = get_settings()
    llm = ChatGoogleGenerativeAI(
        model=s.gemini_model,
        google_api_key=s.gemini_api_key,
        temperature=0,
    ).with_structured_output(ImageGenerationParams)

    message = HumanMessage(
        content=(
            f"System: {_SYSTEM_PROMPT}\n\n"
            f"Creative brief:\n"
            f"  Style:       {style}\n"
            f"  Subject:     {subject}\n"
            f"  Environment: {environment}\n"
            f"  Full prompt: {enriched_prompt}\n\n"
            f"Return optimal FLUX.1-schnell generation parameters."
        )
    )

    response = await llm.ainvoke([message])
    result: ImageGenerationParams = response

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


# ── Agent node ────────────────────────────────────────────────────────────────


async def generate_image_node(
    state: WorkflowAState,
    tools: dict,  # injected by the graph at build time
) -> WorkflowAState:
    """Tune generation parameters with LLM, then invoke the generate_image MCP tool."""
    _t0_node = time.perf_counter()
    trace_id = state.get("run_id", "unknown")

    # 1. Parameter tuning — agent decides width, height, steps from the brief
    _t0_llm = time.perf_counter()
    params = await _tune_params(
        enriched_prompt=state["enriched_prompt"],
        style=state.get("style", ""),
        subject=state.get("subject", ""),
        environment=state.get("environment", ""),
        trace_id=trace_id,
    )
    print(f"[TIMING] _tune_params (LLM): {int((time.perf_counter() - _t0_llm) * 1000)}ms")

    generate_image = tools["generate_image"]

    # Time the tool invocation
    _t0_modal = time.perf_counter()
    call_start = time.time()

    try:
        result_raw = await generate_image.ainvoke(
            {
                "prompt": state["enriched_prompt"],
                "width": params.width,
                "height": params.height,
                "num_inference_steps": params.num_inference_steps,
                "guidance_scale": params.guidance_scale,
            }
        )
    except Exception as exc:
        error_msg = f"Tool invocation failed: {str(exc)}"
        log_error(trace_id=trace_id, error_message=error_msg, tool_name="generate_image")
        return {**state, "error": f"Image generation failed: {error_msg}"}

    call_latency_ms = int((time.time() - call_start) * 1000)
    print(f"[TIMING] modal_http_call (cold start + inference): {int((time.perf_counter() - _t0_modal) * 1000)}ms")

    # MCP TextContent comes back as a JSON string inside .content
    if hasattr(result_raw, "content"):
        result = json.loads(result_raw.content)
    elif isinstance(result_raw, str):
        result = json.loads(result_raw)
    else:
        result = result_raw

    if "error" in result:
        error_msg = result["error"]
        log_error(trace_id=trace_id, error_message=error_msg, tool_name="generate_image")
        # Return error in state instead of raising — allows graph to exit cleanly
        return {**state, "error": f"Image generation failed: {error_msg}"}

    metadata = GenerationMetadata(
        model_id=result.get("model_id", "flux-1-schnell"),
        width=result.get("width", params.width),
        height=result.get("height", params.height),
        num_inference_steps=result.get("num_inference_steps", params.num_inference_steps),
        guidance_scale=result.get("guidance_scale", params.guidance_scale),
        seed=result.get("seed"),
        inference_time_ms=result.get("inference_time_ms", 0),
        gpu_cost_usd=result.get("gpu_cost_usd", 0.0),
    )
    print(f"[TIMING] modal_gpu_inference_only: {metadata['inference_time_ms']}ms")

    # Log tool invocation latency and cost
    log_tool_call(
        trace_id=trace_id,
        tool_name="generate_image",
        latency_ms=call_latency_ms,
        cost_usd=metadata["gpu_cost_usd"],
    )

    # Log GPU cost to Langfuse as a custom score event
    log_gpu_cost(
        trace_id=trace_id,
        cost_usd=metadata["gpu_cost_usd"],
        tool_name="generate_image",
    )

    print(f"[TIMING] generate_image_node total: {int((time.perf_counter() - _t0_node) * 1000)}ms")
    return {
        **state,
        "image_base64": result["image_base64"],
        "generation_metadata": metadata,
    }
