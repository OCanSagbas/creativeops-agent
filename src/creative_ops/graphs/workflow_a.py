"""Workflow A — Stylized Image Generation Pipeline.

Graph topology:
    START
      └─► parse_brief
            └─► generate_image
                  └─► qa_review
                        ├─► [passed=True OR retries >= max]  assemble_output ─► END
                        └─► [passed=False AND retries < max] generate_image  (retry loop)

Retry logic:
    On each retry, `retries` counter increments and the QA feedback is appended
    to `enriched_prompt` inside `parse_brief_node` so the next generation is guided
    by the previous QA critique.
"""

from functools import partial

from langgraph.graph import END, START, StateGraph

from creative_ops.agents.image_agent import generate_image_node
from creative_ops.agents.orchestrator import assemble_output_node, parse_brief_node
from creative_ops.agents.qa_agent import qa_review_image_node
from creative_ops.config import get_settings
from creative_ops.graphs.state import WorkflowAState


def _should_retry(state: WorkflowAState) -> str:
    """Conditional edge: retry generation if QA failed and retries remain.
    Never retry on hard errors (e.g. Modal exception).
    """
    s = get_settings()
    qa = state.get("qa_result")
    retries = state.get("retries", 0)

    if state.get("error"):
        return "done"  # Hard error — do not retry
    if qa and not qa["passed"] and retries < s.max_retries:
        return "retry"
    return "done"


def _increment_retries(state: WorkflowAState) -> WorkflowAState:
    """Thin node that increments the retry counter before re-generation."""
    return {**state, "retries": state.get("retries", 0) + 1}


def build_workflow_a(tools: dict) -> StateGraph:
    """Build and compile Workflow A.

    Args:
        tools: Dict of MCP tool name → LangChain BaseTool, e.g.
               {"generate_image": <tool>, "validate_image": <tool>, ...}

    Returns:
        Compiled LangGraph graph ready for .ainvoke()
    """
    graph = StateGraph(WorkflowAState)

    # ── Add nodes ──────────────────────────────────────────────────────────────
    graph.add_node("parse_brief", parse_brief_node)
    graph.add_node(
        "generate_image",
        partial(generate_image_node, tools=tools),
    )
    graph.add_node("qa_review", qa_review_image_node)
    graph.add_node("increment_retries", _increment_retries)
    graph.add_node("assemble_output", assemble_output_node)

    # ── Add edges ──────────────────────────────────────────────────────────────
    graph.add_edge(START, "parse_brief")
    graph.add_edge("parse_brief", "generate_image")
    graph.add_edge("generate_image", "qa_review")

    # Conditional: after QA, either retry or finish
    graph.add_conditional_edges(
        "qa_review",
        _should_retry,
        {
            "retry": "increment_retries",
            "done": "assemble_output",
        },
    )

    # On retry: go back to generate_image (enriched_prompt already has QA feedback
    # from parse_brief_node — no need to re-parse the brief from scratch)
    graph.add_edge("increment_retries", "generate_image")
    graph.add_edge("assemble_output", END)

    return graph.compile()
