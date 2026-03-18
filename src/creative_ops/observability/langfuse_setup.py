"""Langfuse observability setup.

Usage:
    handler = get_langfuse_handler(run_id="wf-a-abc123", workflow="workflow_a")
    graph.ainvoke(state, config={"callbacks": [handler]})
    log_gpu_cost(trace_id=run_id, cost_usd=0.012, tool_name="generate_image")
"""

from langfuse import Langfuse
from langfuse.callback import CallbackHandler

from creative_ops.config import get_settings


def _build_client() -> Langfuse:
    s = get_settings()
    return Langfuse(
        public_key=s.langfuse_public_key,
        secret_key=s.langfuse_secret_key,
        host=s.langfuse_host,
    )


def get_langfuse_handler(run_id: str, workflow: str) -> CallbackHandler:
    """Return a LangChain callback handler tied to a specific trace."""
    s = get_settings()
    return CallbackHandler(
        public_key=s.langfuse_public_key,
        secret_key=s.langfuse_secret_key,
        host=s.langfuse_host,
        trace_name=workflow,
        session_id=run_id,
        tags=[workflow],
    )


def log_gpu_cost(trace_id: str, cost_usd: float, tool_name: str) -> None:
    """Attach a GPU cost score to an existing Langfuse trace."""
    try:
        client = _build_client()
        client.score(
            trace_id=trace_id,
            name="gpu_cost_usd",
            value=cost_usd,
            comment=f"GPU inference cost for tool: {tool_name}",
        )
        client.flush()
    except Exception:
        # Observability must never crash the main workflow
        pass


def log_llm_cost(
    trace_id: str,
    input_tokens: int,
    output_tokens: int,
    model: str,
    cost_usd: float | None = None,
) -> None:
    """Log LLM token usage and estimated cost to Langfuse trace."""
    try:
        # Estimate cost if not provided (Gemini 2.0 Flash pricing)
        if cost_usd is None:
            input_cost_per_token = 0.075 / 1_000_000
            output_cost_per_token = 0.30 / 1_000_000
            cost_usd = input_tokens * input_cost_per_token + output_tokens * output_cost_per_token

        client = _build_client()

        # Log individual token counts
        client.score(
            trace_id=trace_id,
            name="llm_input_tokens",
            value=input_tokens,
            comment=f"Input tokens for {model}",
        )
        client.score(
            trace_id=trace_id,
            name="llm_output_tokens",
            value=output_tokens,
            comment=f"Output tokens for {model}",
        )

        # Log total LLM cost
        client.score(
            trace_id=trace_id,
            name="llm_cost_usd",
            value=cost_usd,
            comment=f"LLM cost for {model} ({input_tokens} in + {output_tokens} out tokens)",
        )
        client.flush()
    except Exception:
        pass


def log_tool_call(
    trace_id: str,
    tool_name: str,
    latency_ms: int,
    cost_usd: float | None = None,
) -> None:
    """Log tool invocation latency and cost."""
    try:
        client = _build_client()

        client.score(
            trace_id=trace_id,
            name=f"{tool_name}_latency_ms",
            value=latency_ms,
            comment=f"Inference latency for {tool_name}",
        )

        if cost_usd is not None:
            client.score(
                trace_id=trace_id,
                name=f"{tool_name}_cost_usd",
                value=cost_usd,
                comment=f"Inference cost for {tool_name}",
            )

        client.flush()
    except Exception:
        pass


def log_error(
    trace_id: str,
    error_message: str,
    tool_name: str | None = None,
) -> None:
    """Log workflow or tool error to Langfuse trace."""
    try:
        client = _build_client()

        score_name = f"{tool_name}_error" if tool_name else "workflow_error"

        client.score(
            trace_id=trace_id,
            name=score_name,
            value=1.0,  # Binary: error occurred
            comment=error_message,
        )
        client.flush()
    except Exception:
        pass


def log_workflow_summary(
    trace_id: str,
    total_cost_usd: float,
    llm_cost_usd: float,
    gpu_cost_usd: float,
    retry_count: int = 0,
    workflow_status: str = "completed",
) -> None:
    """Log workflow completion summary with cost breakdown."""
    try:
        client = _build_client()

        client.score(
            trace_id=trace_id,
            name="workflow_total_cost_usd",
            value=total_cost_usd,
            comment=f"Total cost: ${total_cost_usd:.6f}",
        )
        client.score(
            trace_id=trace_id,
            name="workflow_llm_cost_usd",
            value=llm_cost_usd,
            comment=f"LLM cost: ${llm_cost_usd:.6f}",
        )
        client.score(
            trace_id=trace_id,
            name="workflow_gpu_cost_usd",
            value=gpu_cost_usd,
            comment=f"GPU cost: ${gpu_cost_usd:.6f}",
        )

        if retry_count > 0:
            client.score(
                trace_id=trace_id,
                name="workflow_retries",
                value=retry_count,
                comment=f"QA retry attempts: {retry_count}",
            )

        client.score(
            trace_id=trace_id,
            name="workflow_status",
            value=1.0 if workflow_status == "completed" else 0.0,
            comment=f"Workflow status: {workflow_status}",
        )

        client.flush()
    except Exception:
        pass


def get_trace_url(trace_id: str) -> str:
    s = get_settings()
    return f"{s.langfuse_host}/trace/{trace_id}"
