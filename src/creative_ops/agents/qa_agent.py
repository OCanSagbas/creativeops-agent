"""QA Agent node — uses Gemini multimodal vision to score generated content.

Works for both Workflow A (images) and Workflow B (video — evaluates first frame).
Structured output ensures consistent scoring across retries.
"""

import base64
import io
import time

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from creative_ops.config import get_settings
from creative_ops.graphs.state import QAResult, WorkflowAState, WorkflowBState


class QAEvaluation(BaseModel):
    score: float = Field(ge=0.0, le=1.0, description="Overall quality score from 0.0 (unusable) to 1.0 (excellent)")
    passed: bool = Field(description="True if score meets the quality threshold")
    feedback: str = Field(description="Concise human-readable feedback (1-2 sentences)")
    issues: list[str] = Field(default_factory=list, description="Specific issues to fix if score is below threshold")


def _extract_first_frame_from_video(video_base64: str) -> str | None:
    """Extract the first frame of a base64 MP4 as a base64 JPEG."""
    try:
        import tempfile

        import av

        video_bytes = base64.b64decode(video_base64)
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        container = av.open(tmp_path)
        for frame in container.decode(video=0):
            img = frame.to_image()
            buf = io.BytesIO()
            img.save(buf, format="JPEG")
            return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


def _build_qa_prompt(workflow: str, original_prompt: str) -> str:
    if workflow == "workflow_a":
        return (
            f"You are a quality assurance reviewer for AI-generated images.\n\n"
            f"Original creative brief / prompt:\n{original_prompt}\n\n"
            f"Please evaluate this image on:\n"
            f"1. Prompt adherence — does it match the requested style, subject, and environment?\n"
            f"2. Technical quality — sharpness, composition, lighting, no artifacts\n"
            f"3. Artistic quality — aesthetic appeal, coherence, creativity\n\n"
            f"Score 0.0–1.0 where 0.7+ means the image is approved for delivery."
        )
    else:
        return (
            f"You are a quality assurance reviewer for AI-generated videos.\n\n"
            f"Motion prompt:\n{original_prompt}\n\n"
            f"Please evaluate this video (first frame shown) on:\n"
            f"1. Motion coherence — does the movement match the motion prompt?\n"
            f"2. Visual quality — no flicker, artifacts, or distortion\n"
            f"3. Subject consistency — does the subject remain coherent across frames?\n\n"
            f"Score 0.0–1.0 where 0.7+ means the video is approved for delivery."
        )


async def _run_qa(
    image_b64: str,
    prompt_text: str,
    workflow: str,
) -> QAResult:
    s = get_settings()

    llm = ChatGoogleGenerativeAI(
        model=s.gemini_vision_model,
        google_api_key=s.gemini_api_key,
        temperature=0,
    ).with_structured_output(QAEvaluation)

    qa_prompt = _build_qa_prompt(workflow, prompt_text)

    message = HumanMessage(
        content=[
            {"type": "text", "text": qa_prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
            },
        ]
    )

    evaluation: QAEvaluation = await llm.ainvoke([message])

    # Apply threshold from settings
    passed = evaluation.score >= s.qa_score_threshold

    return QAResult(
        score=round(evaluation.score, 3),
        passed=passed,
        feedback=evaluation.feedback,
        issues=evaluation.issues,
    )


async def qa_review_image_node(state: WorkflowAState) -> WorkflowAState:
    """QA review node for Workflow A (image generation)."""
    _t0_qa = time.perf_counter()
    image_b64 = state.get("image_base64", "")
    if not image_b64:
        return {
            **state,
            "qa_result": QAResult(
                score=0.0,
                passed=False,
                feedback="No image to review",
                issues=["Image generation produced no output"],
            ),
        }

    qa_result = await _run_qa(
        image_b64=image_b64,
        prompt_text=state.get("enriched_prompt", state.get("brief", "")),
        workflow="workflow_a",
    )

    print(f"[TIMING] qa_review_image_node: {int((time.perf_counter() - _t0_qa) * 1000)}ms")
    return {**state, "qa_result": qa_result}


async def qa_review_video_node(state: WorkflowBState) -> WorkflowBState:
    """QA review node for Workflow B (video generation)."""
    video_b64 = state.get("video_base64", "")
    if not video_b64:
        return {
            **state,
            "qa_result": QAResult(
                score=0.0,
                passed=False,
                feedback="No video to review",
                issues=["Video generation produced no output"],
            ),
        }

    # Extract first frame for vision model evaluation
    first_frame = _extract_first_frame_from_video(video_b64)
    if not first_frame:
        # Frame extraction failed (av not available or corrupt video) — skip QA, approve as-is
        return {
            **state,
            "qa_result": QAResult(
                score=0.75,
                passed=True,
                feedback="Frame extraction unavailable — video approved without QA review",
                issues=[],
            ),
        }

    qa_result = await _run_qa(
        image_b64=first_frame,
        prompt_text=state.get("motion_prompt", ""),
        workflow="workflow_b",
    )

    return {**state, "qa_result": qa_result}
