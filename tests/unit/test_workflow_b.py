"""Unit tests for Workflow B — Image-to-Video Pipeline."""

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
def valid_image_b64() -> str:
    img = Image.new("RGB", (512, 512), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def tiny_image_b64() -> str:
    """Image below the minimum dimension threshold."""
    img = Image.new("RGB", (100, 100), color=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


# ── validate_image_node tests ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_validate_image_passes_valid_image():
    """validate_image_node should set image_valid=True for a valid 512x512 JPEG."""
    mock_tool = AsyncMock()
    mock_tool.name = "validate_image"
    mock_tool.ainvoke = AsyncMock(
        return_value=MagicMock(
            content='{"valid": true, "width": 512, "height": 512, "format": "JPEG", "mode": "RGB", "issues": []}'
        )
    )

    from creative_ops.agents.video_agent import validate_image_node

    state = {"image_base64": "fake_b64", "run_id": "test-v1"}
    result = await validate_image_node(state, tools={"validate_image": mock_tool})

    assert result["image_valid"] is True
    assert result["image_width"] == 512
    assert result["image_height"] == 512
    assert result["validation_issues"] == []


@pytest.mark.asyncio
async def test_validate_image_fails_too_small():
    """validate_image_node should set image_valid=False for undersized images."""
    mock_tool = AsyncMock()
    mock_tool.name = "validate_image"
    mock_tool.ainvoke = AsyncMock(
        return_value=MagicMock(
            content='{"valid": false, "width": 100, "height": 100, "format": "JPEG", "mode": "RGB", "issues": ["Width 100px is below minimum 256px", "Height 100px is below minimum 256px"]}'
        )
    )

    from creative_ops.agents.video_agent import validate_image_node

    state = {"image_base64": "fake_b64", "run_id": "test-v2"}
    result = await validate_image_node(state, tools={"validate_image": mock_tool})

    assert result["image_valid"] is False
    assert len(result["validation_issues"]) == 2


@pytest.mark.asyncio
async def test_validate_image_missing_input():
    """validate_image_node should return error if neither image_base64 nor image_url provided."""
    mock_tool = AsyncMock()

    from creative_ops.agents.video_agent import validate_image_node

    state = {"run_id": "test-v3"}
    result = await validate_image_node(state, tools={"validate_image": mock_tool})

    assert result["image_valid"] is False
    assert "No input image" in result["error"]


# ── generate_video_node tests ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_generate_video_skips_when_invalid(mock_settings):
    """generate_video_node should short-circuit if image is invalid."""
    with patch("creative_ops.config.get_settings", return_value=mock_settings):
        from creative_ops.agents.video_agent import generate_video_node

        state = {
            "image_valid": False,
            "validation_issues": ["too small"],
            "motion_prompt": "pan left",
            "run_id": "test-vid1",
        }
        result = await generate_video_node(state, tools={})

        assert "error" in result
        assert "validation failed" in result["error"]


@pytest.mark.asyncio
async def test_generate_video_calls_tool_with_base64(mock_settings, valid_image_b64):
    """generate_video_node should call the generate_video tool when image is valid."""
    mock_tool = AsyncMock()
    mock_tool.name = "generate_video"
    mock_tool.ainvoke = AsyncMock(
        return_value=MagicMock(
            content='{"video_base64": "dGVzdA==", "model_id": "Lightricks/LTX-Video-0.9.7-distilled", "num_frames": 81, "fps": 24, "duration_seconds": 4.04, "guidance_scale": 1.0, "seed": null, "inference_time_ms": 45000, "gpu_cost_usd": 0.0262}'
        )
    )

    with (
        patch("creative_ops.config.get_settings", return_value=mock_settings),
        patch("creative_ops.agents.video_agent.log_gpu_cost"),
    ):
        from creative_ops.agents.video_agent import generate_video_node

        state = {
            "image_base64": valid_image_b64,
            "image_valid": True,
            "motion_prompt": "slow pan right",
            "run_id": "test-vid2",
        }
        result = await generate_video_node(state, tools={"generate_video": mock_tool})

        assert result["video_base64"] == "dGVzdA=="
        assert result["generation_metadata"]["model_id"] == "Lightricks/LTX-Video-0.9.7-distilled"
        assert result["generation_metadata"]["gpu_cost_usd"] == 0.0524


# ── Workflow B routing tests ──────────────────────────────────────────────────


def test_route_after_validation_valid(mock_settings):
    from creative_ops.graphs.workflow_b import _route_after_validation

    assert _route_after_validation({"image_valid": True}) == "valid"


def test_route_after_validation_invalid(mock_settings):
    from creative_ops.graphs.workflow_b import _route_after_validation

    assert _route_after_validation({"image_valid": False}) == "invalid"


def test_route_after_validation_missing(mock_settings):
    from creative_ops.graphs.workflow_b import _route_after_validation

    assert _route_after_validation({}) == "invalid"
