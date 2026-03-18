"""Orchestrator agent nodes.

parse_brief_node  – uses Gemini structured output to extract style/subject/environment
                    from the raw creative brief, then builds an enriched prompt.

assemble_output_node – collects generation metadata, QA result, and costs into
                       the final response dict.
"""

import time

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from creative_ops.config import get_settings
from creative_ops.graphs.state import CostBreakdown, WorkflowAState
from creative_ops.observability.langfuse_setup import (
    get_trace_url,
    log_llm_cost,
    log_workflow_summary,
)

# ── Pydantic schema for structured LLM output ─────────────────────────────────


class BriefParams(BaseModel):
    style: str = Field(description="Visual style (e.g. cyberpunk, watercolor, photorealistic)")
    subject: str = Field(description="Main subject of the image (person, object, scene)")
    environment: str = Field(description="Setting or background environment")
    enriched_prompt: str = Field(
        description=(
            "A single, optimised image generation prompt combining style, subject, "
            "and environment with FLUX-specific best practices. Should be descriptive, "
            "under 200 words, and avoid negative prompts."
        )
    )


# Running total of LLM token costs — accumulated per workflow run
# Cost estimates based on Gemini 2.0 Flash pricing (as of 2026):
# Input: $0.075 / 1M tokens, Output: $0.30 / 1M tokens
_INPUT_COST_PER_TOKEN = 0.075 / 1_000_000
_OUTPUT_COST_PER_TOKEN = 0.30 / 1_000_000


def _estimate_llm_cost(usage: dict | None) -> float:
    if not usage:
        return 0.0
    input_tokens = usage.get("input_tokens", usage.get("prompt_token_count", 0))
    output_tokens = usage.get("output_tokens", usage.get("candidates_token_count", 0))
    return round(
        input_tokens * _INPUT_COST_PER_TOKEN + output_tokens * _OUTPUT_COST_PER_TOKEN,
        6,
    )


async def parse_brief_node(state: WorkflowAState) -> WorkflowAState:
    """Extract structured params from the creative brief using Gemini."""
    _t0 = time.perf_counter()
    s = get_settings()
    llm = ChatGoogleGenerativeAI(
        model=s.gemini_model,
        google_api_key=s.gemini_api_key,
        temperature=0,
    ).with_structured_output(BriefParams)

    system_prompt = (
        "You are a creative director and prompt engineer. "
        "Analyse the user's creative brief and extract key visual parameters. "
        "Build an optimised FLUX.1 image generation prompt from those parameters."
    )

    messages = [
        HumanMessage(content=f"System: {system_prompt}\n\nCreative brief: {state['brief']}"),
    ]

    response = await llm.ainvoke(messages)
    result: BriefParams = response

    # Extract token usage from response metadata if available
    if hasattr(response, "response_metadata"):
        usage = response.response_metadata.get("usage", {})
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
        if input_tokens > 0 or output_tokens > 0:
            log_llm_cost(
                trace_id=state.get("run_id", "unknown"),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model=s.gemini_model,
            )

    # If we are in a retry pass, append QA feedback to the enriched prompt
    qa_result = state.get("qa_result")
    enriched = result.enriched_prompt
    if qa_result and not qa_result["passed"] and qa_result.get("feedback"):
        enriched = (
            f"{result.enriched_prompt}. "
            f"Previous attempt feedback: {qa_result['feedback']}. "
            f"Issues to fix: {', '.join(qa_result.get('issues', []))}."
        )

    print(f"[TIMING] parse_brief_node: {int((time.perf_counter() - _t0) * 1000)}ms")
    return {
        **state,
        "style": result.style,
        "subject": result.subject,
        "environment": result.environment,
        "enriched_prompt": enriched,
    }


async def assemble_output_node(state: WorkflowAState) -> WorkflowAState:
    """Compute cost breakdown and attach trace URL."""
    gpu_cost = state.get("generation_metadata", {}).get("gpu_cost_usd", 0.0)
    # LLM cost is approximate — Langfuse tracks exact token usage via callbacks
    llm_cost = 0.002  # conservative estimate for parse_brief + qa_review calls

    cost = CostBreakdown(
        llm_cost_usd=round(llm_cost, 6),
        gpu_cost_usd=round(gpu_cost, 6),
        total_usd=round(llm_cost + gpu_cost, 6),
    )

    # Log workflow summary with cost breakdown
    run_id = state.get("run_id", "unknown")
    retry_count = state.get("retry_count", 0)
    log_workflow_summary(
        trace_id=run_id,
        total_cost_usd=cost["total_usd"],
        llm_cost_usd=cost["llm_cost_usd"],
        gpu_cost_usd=cost["gpu_cost_usd"],
        retry_count=retry_count,
        workflow_status="completed",
    )

    return {
        **state,
        "cost_breakdown": cost,
        "trace_url": get_trace_url(run_id),
    }
