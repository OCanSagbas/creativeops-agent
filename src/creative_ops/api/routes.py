"""API route handlers.

Primary endpoint  POST /workflow/run  — unified orchestrator, routes to image or
video workflow automatically based on the fields in the request body.

Legacy endpoints  POST /workflow/image  and  POST /workflow/video  are kept for
backward compatibility and direct workflow invocation.

All endpoints:
    1. Generate a unique run_id for tracing
    2. Attach a Langfuse callback handler
    3. Invoke the appropriate LangGraph graph
    4. Return a structured response with output, QA score, cost, and trace URL
"""

import base64
import uuid
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from creative_ops.graphs.orchestrator_graph import build_orchestrator
from creative_ops.graphs.workflow_a import build_workflow_a
from creative_ops.graphs.workflow_b import build_workflow_b
from creative_ops.observability.langfuse_setup import get_langfuse_handler

router = APIRouter()


# ── Unified request / response (primary endpoint) ─────────────────────────────


class CreativeRequest(BaseModel):
    """Single request model accepted by the unified /workflow/run endpoint.

    Routing rules (applied by the orchestrator):
        - brief only               → Workflow A (image generation)
        - image + motion_prompt    → Workflow B (image-to-video)
    """

    brief: str | None = Field(
        default=None,
        description="Creative brief for image generation (Workflow A)",
        examples=["Generate a cyberpunk portrait of a samurai in a neon-lit Tokyo alley"],
    )
    image: str | None = Field(
        default=None,
        description="Input image — URL or base64-encoded string (Workflow B)",
    )
    motion_prompt: str | None = Field(
        default=None,
        description="Motion and camera movement description (Workflow B)",
        examples=["Slow camera pan to the right with subtle particle effects"],
    )


class CostBreakdownResponse(BaseModel):
    llm_cost_usd: float
    gpu_cost_usd: float
    total_usd: float


class CreativeResponse(BaseModel):
    run_id: str
    workflow_type: str  # "image" | "video"
    output_base64: str  # base64-encoded PNG (image) or MP4 (video)
    output_type: str
    model_used: str
    generation_params: dict[str, Any]
    qa_score: float
    qa_feedback: str
    retries_used: int
    cost_breakdown: CostBreakdownResponse
    trace_url: str


# ── Request / Response models (legacy endpoints) ───────────────────────────────


class WorkflowARequest(BaseModel):
    brief: str = Field(
        ...,
        description="Creative brief describing the desired image",
        examples=["Generate a cyberpunk portrait of a samurai in a neon-lit Tokyo alley"],
    )


class WorkflowBRequest(BaseModel):
    image: str = Field(
        ...,
        description="Input image — either a URL (http/https) or a base64-encoded string",
    )
    motion_prompt: str = Field(
        ...,
        description="Motion and camera movement description",
        examples=["Slow camera pan to the right with subtle particle effects"],
    )


class WorkflowAResponse(BaseModel):
    run_id: str
    image_base64: str
    model_used: str
    generation_params: dict[str, Any]
    qa_score: float
    qa_feedback: str
    retries_used: int
    cost_breakdown: CostBreakdownResponse
    trace_url: str


class WorkflowBResponse(BaseModel):
    run_id: str
    video_base64: str
    model_used: str
    generation_params: dict[str, Any]
    qa_score: float
    qa_feedback: str
    retries_used: int
    cost_breakdown: CostBreakdownResponse
    trace_url: str


# ── Helpers ───────────────────────────────────────────────────────────────────


async def _url_to_base64(url: str) -> str:
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return base64.b64encode(resp.content).decode()


# ── Routes ────────────────────────────────────────────────────────────────────


@router.post("/image", response_model=WorkflowAResponse)
async def run_workflow_a(request_body: WorkflowARequest, request: Request):
    """Workflow A: Stylized Image Generation.

    Steps:
        1. Parse creative brief → style, subject, environment
        2. Generate image via FLUX.1-schnell (Modal A10G)
        3. QA review via Gemini vision (max 2 retries)
        4. Return approved image + metadata + cost breakdown
    """
    tools = request.app.state.tools
    run_id = f"wf-a-{uuid.uuid4().hex[:12]}"
    langfuse_handler = get_langfuse_handler(run_id=run_id, workflow="workflow_a")

    workflow = build_workflow_a(tools)

    initial_state = {
        "brief": request_body.brief,
        "run_id": run_id,
        "retries": 0,
    }

    try:
        final_state = await workflow.ainvoke(
            initial_state,
            config={"callbacks": [langfuse_handler], "run_id": run_id},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if final_state.get("error"):
        raise HTTPException(status_code=422, detail=final_state["error"])

    meta = final_state.get("generation_metadata", {})
    qa = final_state.get("qa_result", {})
    cost = final_state.get("cost_breakdown", {})

    return WorkflowAResponse(
        run_id=run_id,
        image_base64=final_state.get("image_base64", ""),
        model_used=meta.get("model_id", "unknown"),
        generation_params={
            "width": meta.get("width"),
            "height": meta.get("height"),
            "num_inference_steps": meta.get("num_inference_steps"),
            "guidance_scale": meta.get("guidance_scale"),
            "seed": meta.get("seed"),
            "inference_time_ms": meta.get("inference_time_ms"),
        },
        qa_score=qa.get("score", 0.0),
        qa_feedback=qa.get("feedback", ""),
        retries_used=final_state.get("retries", 0),
        cost_breakdown=CostBreakdownResponse(
            llm_cost_usd=cost.get("llm_cost_usd", 0.0),
            gpu_cost_usd=cost.get("gpu_cost_usd", 0.0),
            total_usd=cost.get("total_usd", 0.0),
        ),
        trace_url=final_state.get("trace_url", ""),
    )


# ── Unified orchestrator endpoint (primary) ───────────────────────────────────


@router.post("/run", response_model=CreativeResponse)
async def run_workflow(request_body: CreativeRequest, request: Request):
    """Unified creative workflow endpoint — orchestrator decides routing.

    The orchestrator agent inspects the request fields and delegates to the
    appropriate specialist agent:

        brief only              → Workflow A: Stylized Image Generation
            1. Parse brief → style, subject, environment
            2. Image Agent generates via FLUX.1-schnell (Modal A10G)
            3. QA Agent reviews via Gemini vision (max 2 retries)

        image + motion_prompt   → Workflow B: Image-to-Video
            1. Video Agent validates image dimensions/format
            2. Video Agent generates via LTX-Video-0.9.7-distilled (Modal L40S)
            3. QA Agent reviews first frame via Gemini vision (max 2 retries)

    Returns a unified response regardless of which workflow ran.
    """
    tools = request.app.state.tools
    run_id = f"wf-{uuid.uuid4().hex[:12]}"
    langfuse_handler = get_langfuse_handler(run_id=run_id, workflow="orchestrator")

    orchestrator = build_orchestrator(
        tools=tools,
        langfuse_callbacks=[langfuse_handler],
    )

    initial_state = {
        "run_id": run_id,
        "brief": request_body.brief or "",
        "image": request_body.image or "",
        "motion_prompt": request_body.motion_prompt or "",
    }

    try:
        final_state = await orchestrator.ainvoke(
            initial_state,
            config={"callbacks": [langfuse_handler], "run_id": run_id},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if final_state.get("error"):
        raise HTTPException(status_code=422, detail=final_state["error"])

    cost = final_state.get("cost_breakdown", {})

    return CreativeResponse(
        run_id=run_id,
        workflow_type=final_state.get("workflow_type", "unknown"),
        output_base64=final_state.get("output_base64", ""),
        output_type=final_state.get("output_type", "unknown"),
        model_used=final_state.get("model_used", "unknown"),
        generation_params=final_state.get("generation_params", {}),
        qa_score=final_state.get("qa_score", 0.0),
        qa_feedback=final_state.get("qa_feedback", ""),
        retries_used=final_state.get("retries_used", 0),
        cost_breakdown=CostBreakdownResponse(
            llm_cost_usd=cost.get("llm_cost_usd", 0.0),
            gpu_cost_usd=cost.get("gpu_cost_usd", 0.0),
            total_usd=cost.get("total_usd", 0.0),
        ),
        trace_url=final_state.get("trace_url", ""),
    )


@router.post("/video", response_model=WorkflowBResponse)
async def run_workflow_b(request_body: WorkflowBRequest, request: Request):
    """Workflow B: Image-to-Video Pipeline.

    Steps:
        1. Validate input image dimensions and format
        2. Generate video via LTX-Video-0.9.7-distilled (Modal L40S)
        3. QA review via Gemini vision on first frame (max 2 retries)
        4. Return approved video + metadata + cost breakdown
    """
    tools = request.app.state.tools
    run_id = f"wf-b-{uuid.uuid4().hex[:12]}"
    langfuse_handler = get_langfuse_handler(run_id=run_id, workflow="workflow_b")

    workflow = build_workflow_b(tools)

    # Normalise input: accept either URL or raw base64
    image_b64 = ""
    image_url = ""

    if request_body.image.startswith("http://") or request_body.image.startswith("https://"):
        image_url = request_body.image
    else:
        image_b64 = request_body.image

    initial_state = {
        "image_base64": image_b64,
        "image_url": image_url,
        "motion_prompt": request_body.motion_prompt,
        "run_id": run_id,
        "retries": 0,
    }

    try:
        final_state = await workflow.ainvoke(
            initial_state,
            config={"callbacks": [langfuse_handler], "run_id": run_id},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if final_state.get("error"):
        raise HTTPException(status_code=422, detail=final_state["error"])

    meta = final_state.get("generation_metadata", {})
    qa = final_state.get("qa_result", {})
    cost = final_state.get("cost_breakdown", {})

    return WorkflowBResponse(
        run_id=run_id,
        video_base64=final_state.get("video_base64", ""),
        model_used=meta.get("model_id", "unknown"),
        generation_params={
            "num_frames": meta.get("num_frames"),
            "fps": meta.get("fps"),
            "duration_seconds": meta.get("duration_seconds"),
            "guidance_scale": meta.get("guidance_scale"),
            "seed": meta.get("seed"),
            "inference_time_ms": meta.get("inference_time_ms"),
        },
        qa_score=qa.get("score", 0.0),
        qa_feedback=qa.get("feedback", ""),
        retries_used=final_state.get("retries", 0),
        cost_breakdown=CostBreakdownResponse(
            llm_cost_usd=cost.get("llm_cost_usd", 0.0),
            gpu_cost_usd=cost.get("gpu_cost_usd", 0.0),
            total_usd=cost.get("total_usd", 0.0),
        ),
        trace_url=final_state.get("trace_url", ""),
    )
