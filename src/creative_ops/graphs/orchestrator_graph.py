"""Top-level Orchestrator Graph.

Single entry point for all creative workflows. The orchestrator receives a
unified user request and routes it to the appropriate specialist agent:

    - Workflow A (image generation): user provides a text creative brief
    - Workflow B (image-to-video):   user provides an input image + motion prompt

Graph topology:
    START
      └─► route_request
            ├─► [workflow_type="image"]  run_image_workflow ─► merge_output ─► END
            └─► [workflow_type="video"]  run_video_workflow ─► merge_output ─► END

Routing logic:
    Deterministic (no LLM needed): if `image` is present → video workflow,
    otherwise → image workflow. The routing node also validates that required
    fields for the chosen workflow are present and returns an error if not.
"""

from functools import partial

from langgraph.graph import END, START, StateGraph

from creative_ops.graphs.state import OrchestratorState
from creative_ops.graphs.workflow_a import build_workflow_a
from creative_ops.graphs.workflow_b import build_workflow_b

# ── Routing node ──────────────────────────────────────────────────────────────


def route_request_node(state: OrchestratorState) -> OrchestratorState:
    """Determine which workflow to delegate to based on input fields.

    Decision rules:
        - `image` present (URL or base64) → Workflow B (video generation)
        - `brief` present, no `image`     → Workflow A (image generation)
        - Neither present                 → error
    """
    has_image = bool(state.get("image", "").strip())
    has_brief = bool(state.get("brief", "").strip())
    has_motion = bool(state.get("motion_prompt", "").strip())

    if has_image and has_motion:
        return {**state, "workflow_type": "video"}

    if has_image and not has_motion:
        return {
            **state,
            "workflow_type": "video",
            "error": "motion_prompt is required for image-to-video workflow",
        }

    if has_brief:
        return {**state, "workflow_type": "image"}

    return {
        **state,
        "workflow_type": "error",
        "error": "Provide either (brief) for image generation or (image + motion_prompt) for video generation.",
    }


def _route_edge(state: OrchestratorState) -> str:
    wf = state.get("workflow_type", "error")
    if wf == "image":
        return "image"
    if wf == "video":
        return "video"
    return "abort"


# ── Sub-workflow runner nodes ─────────────────────────────────────────────────


async def run_image_workflow_node(
    state: OrchestratorState,
    tools: dict,
    langfuse_callbacks: list,
) -> OrchestratorState:
    """Invoke Workflow A and merge its result into OrchestratorState."""
    from creative_ops.graphs.state import WorkflowAState

    sub_graph = build_workflow_a(tools)
    sub_state: WorkflowAState = {
        "brief": state["brief"],
        "run_id": state.get("run_id", ""),
        "retries": 0,
    }

    result = await sub_graph.ainvoke(
        sub_state,
        config={"callbacks": langfuse_callbacks},
    )

    meta = result.get("generation_metadata", {})
    cost = result.get("cost_breakdown", {})
    qa = result.get("qa_result", {})

    return {
        **state,
        "image_result": result,
        "output_base64": result.get("image_base64", ""),
        "output_type": "image",
        "model_used": meta.get("model_id", "unknown"),
        "generation_params": {
            "width": meta.get("width"),
            "height": meta.get("height"),
            "num_inference_steps": meta.get("num_inference_steps"),
            "guidance_scale": meta.get("guidance_scale"),
            "seed": meta.get("seed"),
            "inference_time_ms": meta.get("inference_time_ms"),
        },
        "qa_score": qa.get("score", 0.0),
        "qa_feedback": qa.get("feedback", ""),
        "retries_used": result.get("retries", 0),
        "cost_breakdown": cost,
        "trace_url": result.get("trace_url", ""),
        "error": result.get("error"),
    }


async def run_video_workflow_node(
    state: OrchestratorState,
    tools: dict,
    langfuse_callbacks: list,
) -> OrchestratorState:
    """Invoke Workflow B and merge its result into OrchestratorState."""
    from creative_ops.graphs.state import WorkflowBState

    # Normalise image input: accept URL or raw base64
    image_val = state.get("image", "")
    if image_val.startswith("http://") or image_val.startswith("https://"):
        image_b64, image_url = "", image_val
    else:
        image_b64, image_url = image_val, ""

    sub_graph = build_workflow_b(tools)
    sub_state: WorkflowBState = {
        "image_base64": image_b64,
        "image_url": image_url,
        "motion_prompt": state.get("motion_prompt", ""),
        "run_id": state.get("run_id", ""),
        "retries": 0,
    }

    result = await sub_graph.ainvoke(
        sub_state,
        config={"callbacks": langfuse_callbacks},
    )

    meta = result.get("generation_metadata", {})
    cost = result.get("cost_breakdown", {})
    qa = result.get("qa_result", {})

    return {
        **state,
        "video_result": result,
        "output_base64": result.get("video_base64", ""),
        "output_type": "video",
        "model_used": meta.get("model_id", "unknown"),
        "generation_params": {
            "num_frames": meta.get("num_frames"),
            "fps": meta.get("fps"),
            "duration_seconds": meta.get("duration_seconds"),
            "guidance_scale": meta.get("guidance_scale"),
            "seed": meta.get("seed"),
            "inference_time_ms": meta.get("inference_time_ms"),
        },
        "qa_score": qa.get("score", 0.0),
        "qa_feedback": qa.get("feedback", ""),
        "retries_used": result.get("retries", 0),
        "cost_breakdown": cost,
        "trace_url": result.get("trace_url", ""),
        "error": result.get("error"),
    }


def abort_node(state: OrchestratorState) -> OrchestratorState:
    """Terminal node for invalid requests — returns error without touching agents."""
    return {
        **state,
        "cost_breakdown": {"llm_cost_usd": 0.0, "gpu_cost_usd": 0.0, "total_usd": 0.0},
    }


# ── Graph builder ─────────────────────────────────────────────────────────────


def build_orchestrator(tools: dict, langfuse_callbacks: list | None = None) -> StateGraph:
    """Build and compile the top-level orchestrator graph.

    Args:
        tools:              Dict of MCP tool name → LangChain BaseTool
        langfuse_callbacks: Langfuse callback handlers for tracing

    Returns:
        Compiled LangGraph graph ready for .ainvoke()
    """
    callbacks = langfuse_callbacks or []
    graph = StateGraph(OrchestratorState)

    graph.add_node("route_request", route_request_node)
    graph.add_node(
        "run_image_workflow",
        partial(run_image_workflow_node, tools=tools, langfuse_callbacks=callbacks),
    )
    graph.add_node(
        "run_video_workflow",
        partial(run_video_workflow_node, tools=tools, langfuse_callbacks=callbacks),
    )
    graph.add_node("abort", abort_node)

    graph.add_edge(START, "route_request")
    graph.add_conditional_edges(
        "route_request",
        _route_edge,
        {
            "image": "run_image_workflow",
            "video": "run_video_workflow",
            "abort": "abort",
        },
    )
    graph.add_edge("run_image_workflow", END)
    graph.add_edge("run_video_workflow", END)
    graph.add_edge("abort", END)

    return graph.compile()
