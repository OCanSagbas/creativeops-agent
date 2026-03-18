"""Workflow B — Image-to-Video Pipeline.

Graph topology:
    START
      └─► validate_image
            ├─► [invalid] END  (with error in state)
            └─► [valid]   generate_video
                            └─► qa_review
                                  ├─► [passed=True OR retries >= max]  assemble_output ─► END
                                  └─► [passed=False AND retries < max] generate_video (retry)
"""

from functools import partial

from langgraph.graph import END, START, StateGraph

from creative_ops.agents.qa_agent import qa_review_video_node
from creative_ops.agents.video_agent import generate_video_node, validate_image_node
from creative_ops.config import get_settings
from creative_ops.graphs.state import CostBreakdown, WorkflowBState


def _route_after_validation(state: WorkflowBState) -> str:
    """Route to video generation if image is valid, otherwise abort."""
    return "valid" if state.get("image_valid", False) else "invalid"


def _should_retry(state: WorkflowBState) -> str:
    s = get_settings()
    qa = state.get("qa_result")
    retries = state.get("retries", 0)

    if state.get("error"):
        return "done"  # Hard error — do not retry
    if qa and not qa["passed"] and retries < s.max_retries:
        return "retry"
    return "done"


def _increment_retries(state: WorkflowBState) -> WorkflowBState:
    return {**state, "retries": state.get("retries", 0) + 1}


def _abort_invalid_image(state: WorkflowBState) -> WorkflowBState:
    """Terminal node for invalid image input — attach cost breakdown and exit."""
    issues = state.get("validation_issues", [])
    return {
        **state,
        "cost_breakdown": CostBreakdown(
            llm_cost_usd=0.0,
            gpu_cost_usd=0.0,
            total_usd=0.0,
        ),
        "error": f"Image validation failed: {issues}",
    }


def _assemble_video_output(state: WorkflowBState) -> WorkflowBState:
    """Compute cost breakdown for video workflow."""
    from creative_ops.observability.langfuse_setup import get_trace_url

    gpu_cost = state.get("generation_metadata", {}).get("gpu_cost_usd", 0.0)
    llm_cost = 0.001  # QA vision call approximate cost

    cost = CostBreakdown(
        llm_cost_usd=round(llm_cost, 6),
        gpu_cost_usd=round(gpu_cost, 6),
        total_usd=round(llm_cost + gpu_cost, 6),
    )

    return {
        **state,
        "cost_breakdown": cost,
        "trace_url": get_trace_url(state.get("run_id", "unknown")),
    }


def build_workflow_b(tools: dict) -> StateGraph:
    """Build and compile Workflow B.

    Args:
        tools: Dict of MCP tool name → LangChain BaseTool

    Returns:
        Compiled LangGraph graph ready for .ainvoke()
    """
    graph = StateGraph(WorkflowBState)

    # ── Add nodes ──────────────────────────────────────────────────────────────
    graph.add_node("validate_image", partial(validate_image_node, tools=tools))
    graph.add_node("generate_video", partial(generate_video_node, tools=tools))
    graph.add_node("qa_review", qa_review_video_node)
    graph.add_node("increment_retries", _increment_retries)
    graph.add_node("assemble_output", _assemble_video_output)
    graph.add_node("abort_invalid", _abort_invalid_image)

    # ── Add edges ──────────────────────────────────────────────────────────────
    graph.add_edge(START, "validate_image")

    graph.add_conditional_edges(
        "validate_image",
        _route_after_validation,
        {
            "valid": "generate_video",
            "invalid": "abort_invalid",
        },
    )

    graph.add_edge("abort_invalid", END)
    graph.add_edge("generate_video", "qa_review")

    graph.add_conditional_edges(
        "qa_review",
        _should_retry,
        {
            "retry": "increment_retries",
            "done": "assemble_output",
        },
    )

    graph.add_edge("increment_retries", "generate_video")
    graph.add_edge("assemble_output", END)

    return graph.compile()
