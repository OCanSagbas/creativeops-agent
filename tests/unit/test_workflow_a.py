"""Unit tests for Workflow A — Stylized Image Generation Pipeline.

All external calls (Modal endpoints, Gemini LLM, Langfuse) are mocked so
tests run offline with no API keys required.
"""

import base64
import io
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image

from creative_ops.config import Settings


@pytest.fixture
def mock_settings():
    return Settings(
        gemini_api_key="test-key",
        modal_image_endpoint="http://mock-modal/image",
        modal_video_endpoint="http://mock-modal/video",
        langfuse_public_key="",
        langfuse_secret_key="",
        qa_score_threshold=0.7,
        max_retries=2,
    )


@pytest.fixture
def sample_image_b64() -> str:
    """Create a minimal 64x64 white PNG as base64."""
    img = Image.new("RGB", (64, 64), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def mock_image_tool(sample_image_b64):
    tool = AsyncMock()
    tool.name = "generate_image"
    tool.ainvoke = AsyncMock(
        return_value=MagicMock(
            content=f'{{"image_base64": "{sample_image_b64}", "model_id": "flux-1-schnell", "width": 1024, "height": 1024, "num_inference_steps": 4, "guidance_scale": 0.0, "seed": null, "inference_time_ms": 7500, "gpu_cost_usd": 0.0023}}'
        )
    )
    return tool


# ── parse_brief_node tests ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_parse_brief_extracts_params(mock_settings):
    """parse_brief_node should extract style, subject, environment and build enriched_prompt."""
    from pydantic import BaseModel

    class FakeBriefParams(BaseModel):
        style: str = "cyberpunk"
        subject: str = "samurai"
        environment: str = "Tokyo alley"
        enriched_prompt: str = "A cyberpunk samurai in a neon-lit Tokyo alley, highly detailed"

    with (
        patch("creative_ops.config.get_settings", return_value=mock_settings),
        patch("creative_ops.agents.orchestrator.ChatGoogleGenerativeAI") as mock_llm_cls,
    ):
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value.ainvoke = AsyncMock(return_value=FakeBriefParams())
        mock_llm_cls.return_value = mock_llm

        from creative_ops.agents.orchestrator import parse_brief_node

        state = {
            "brief": "Generate a cyberpunk portrait of a samurai in a neon-lit Tokyo alley",
            "run_id": "test-123",
        }
        result = await parse_brief_node(state)

        assert result["style"] == "cyberpunk"
        assert result["subject"] == "samurai"
        assert result["environment"] == "Tokyo alley"
        assert "enriched_prompt" in result
        assert len(result["enriched_prompt"]) > 0


@pytest.mark.asyncio
async def test_parse_brief_appends_qa_feedback(mock_settings):
    """On retry, parse_brief_node should append QA feedback to the enriched prompt."""
    from pydantic import BaseModel

    class FakeBriefParams(BaseModel):
        style: str = "photorealistic"
        subject: str = "portrait"
        environment: str = "studio"
        enriched_prompt: str = "Photorealistic studio portrait"

    with (
        patch("creative_ops.config.get_settings", return_value=mock_settings),
        patch("creative_ops.agents.orchestrator.ChatGoogleGenerativeAI") as mock_llm_cls,
    ):
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value.ainvoke = AsyncMock(return_value=FakeBriefParams())
        mock_llm_cls.return_value = mock_llm

        from creative_ops.agents.orchestrator import parse_brief_node

        state = {
            "brief": "A studio portrait",
            "run_id": "test-456",
            "qa_result": {
                "score": 0.4,
                "passed": False,
                "feedback": "Image is too dark",
                "issues": ["increase brightness", "add fill light"],
            },
        }
        result = await parse_brief_node(state)

        assert "too dark" in result["enriched_prompt"]
        assert "brightness" in result["enriched_prompt"]


# ── generate_image_node tests ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_generate_image_stores_base64(mock_image_tool, mock_settings, sample_image_b64):
    """generate_image_node should store image_base64 and generation_metadata."""
    with (
        patch("creative_ops.config.get_settings", return_value=mock_settings),
        patch("creative_ops.agents.image_agent.log_gpu_cost"),
    ):
        from creative_ops.agents.image_agent import generate_image_node

        state = {"enriched_prompt": "Test prompt", "run_id": "test-789"}
        tools = {"generate_image": mock_image_tool}

        result = await generate_image_node(state, tools=tools)

        assert result["image_base64"] == sample_image_b64
        assert result["generation_metadata"]["model_id"] == "flux-1-schnell"
        assert result["generation_metadata"]["gpu_cost_usd"] == 0.0023


# ── QA agent tests ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_qa_passes_when_score_above_threshold(mock_settings, sample_image_b64):
    """qa_review_image_node should set passed=True when score >= threshold."""
    from pydantic import BaseModel

    class FakeQA(BaseModel):
        score: float = 0.85
        passed: bool = True
        feedback: str = "Excellent image quality"
        issues: list = []

    with (
        patch("creative_ops.config.get_settings", return_value=mock_settings),
        patch("creative_ops.agents.qa_agent.ChatGoogleGenerativeAI") as mock_llm_cls,
    ):
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value.ainvoke = AsyncMock(return_value=FakeQA())
        mock_llm_cls.return_value = mock_llm

        from creative_ops.agents.qa_agent import qa_review_image_node

        state = {
            "image_base64": sample_image_b64,
            "enriched_prompt": "Test prompt",
            "run_id": "test-qa",
        }
        result = await qa_review_image_node(state)

        assert result["qa_result"]["passed"] is True
        assert result["qa_result"]["score"] == 0.85


@pytest.mark.asyncio
async def test_qa_fails_when_score_below_threshold(mock_settings, sample_image_b64):
    """qa_review_image_node should set passed=False when score < threshold."""
    from pydantic import BaseModel

    class FakeQA(BaseModel):
        score: float = 0.45
        passed: bool = False
        feedback: str = "Image lacks detail"
        issues: list = ["add more detail", "improve lighting"]

    with (
        patch("creative_ops.config.get_settings", return_value=mock_settings),
        patch("creative_ops.agents.qa_agent.ChatGoogleGenerativeAI") as mock_llm_cls,
    ):
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value.ainvoke = AsyncMock(return_value=FakeQA())
        mock_llm_cls.return_value = mock_llm

        from creative_ops.agents.qa_agent import qa_review_image_node

        state = {
            "image_base64": sample_image_b64,
            "enriched_prompt": "Test prompt",
            "run_id": "test-qa2",
        }
        result = await qa_review_image_node(state)

        assert result["qa_result"]["passed"] is False
        assert len(result["qa_result"]["issues"]) == 2


# ── Retry logic tests ─────────────────────────────────────────────────────────


def test_should_retry_returns_retry_when_failed_and_retries_remaining(mock_settings):
    """_should_retry should return 'retry' when QA failed and retries < max."""
    with patch("creative_ops.config.get_settings", return_value=mock_settings):
        from creative_ops.graphs.workflow_a import _should_retry

        state = {
            "qa_result": {"score": 0.4, "passed": False, "feedback": "bad", "issues": []},
            "retries": 1,
        }
        assert _should_retry(state) == "retry"


def test_should_retry_returns_done_when_max_retries_reached(mock_settings):
    """_should_retry should return 'done' when retries == max_retries."""
    with patch("creative_ops.config.get_settings", return_value=mock_settings):
        from creative_ops.graphs.workflow_a import _should_retry

        state = {
            "qa_result": {"score": 0.4, "passed": False, "feedback": "bad", "issues": []},
            "retries": 2,  # == max_retries
        }
        assert _should_retry(state) == "done"


def test_should_retry_returns_done_when_qa_passed(mock_settings):
    """_should_retry should return 'done' when QA passed regardless of retry count."""
    with patch("creative_ops.config.get_settings", return_value=mock_settings):
        from creative_ops.graphs.workflow_a import _should_retry

        state = {
            "qa_result": {"score": 0.9, "passed": True, "feedback": "great", "issues": []},
            "retries": 0,
        }
        assert _should_retry(state) == "done"
