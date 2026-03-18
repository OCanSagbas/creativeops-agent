"""LangGraph state schemas for both creative workflows."""

from typing_extensions import TypedDict


class GenerationMetadata(TypedDict, total=False):
    model_id: str
    width: int
    height: int
    num_inference_steps: int
    guidance_scale: float
    seed: int | None
    inference_time_ms: int
    gpu_cost_usd: float
    num_frames: int
    fps: int
    duration_seconds: float


class QAResult(TypedDict):
    score: float  # 0.0 – 1.0
    passed: bool
    feedback: str
    issues: list[str]


class CostBreakdown(TypedDict):
    llm_cost_usd: float
    gpu_cost_usd: float
    total_usd: float


# ── Workflow A: Stylized Image Generation ─────────────────────────────────────


class WorkflowAState(TypedDict, total=False):
    # Input
    brief: str
    run_id: str

    # Parsed by OrchestratorAgent
    style: str
    subject: str
    environment: str
    enriched_prompt: str  # assembled from parsed params + any QA feedback

    # Set by ImageAgent
    image_base64: str
    generation_metadata: GenerationMetadata

    # Set by QAAgent
    qa_result: QAResult

    # Retry tracking
    retries: int  # starts at 0, max = settings.max_retries

    # Final output
    cost_breakdown: CostBreakdown
    trace_url: str
    error: str | None


# ── Workflow B: Image-to-Video ────────────────────────────────────────────────


class WorkflowBState(TypedDict, total=False):
    # Input
    image_base64: str
    image_url: str
    motion_prompt: str
    run_id: str

    # Set by VideoAgent (validation)
    image_valid: bool
    image_width: int
    image_height: int
    image_format: str
    validation_issues: list[str]

    # Set by VideoAgent (generation)
    video_base64: str
    generation_metadata: GenerationMetadata

    # Set by QAAgent
    qa_result: QAResult

    # Retry tracking
    retries: int

    # Final output
    cost_breakdown: CostBreakdown
    trace_url: str
    error: str | None


# ── Top-level Orchestrator (unified entry point) ──────────────────────────────


class OrchestratorState(TypedDict, total=False):
    """Unified state for the top-level orchestrator graph.

    The orchestrator receives a single user request, determines which workflow
    to delegate to (A = image generation, B = image-to-video), runs that
    sub-workflow, and surfaces the final result.
    """

    # ── Raw user input ────────────────────────────────────────────────────────
    run_id: str
    brief: str  # Workflow A: text creative brief
    image: str  # Workflow B: URL or base64-encoded image
    motion_prompt: str  # Workflow B: camera/motion description

    # ── Routing decision ──────────────────────────────────────────────────────
    workflow_type: str  # "image" | "video" — set by route_request_node

    # ── Merged results (one of image_result / video_result will be populated) ─
    image_result: dict  # Final WorkflowAState dict
    video_result: dict  # Final WorkflowBState dict

    # ── Shared output fields (surfaced to API) ────────────────────────────────
    output_base64: str  # image_base64 or video_base64
    output_type: str  # "image" | "video"
    model_used: str
    generation_params: dict
    qa_score: float
    qa_feedback: str
    retries_used: int
    cost_breakdown: CostBreakdown
    trace_url: str
    error: str | None
