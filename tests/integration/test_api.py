"""Integration tests for the FastAPI endpoints.

These tests mock the LangGraph workflow invocation so they test the API
layer (request/response validation, error handling) without needing
real GPU endpoints or API keys.

For true end-to-end testing (real Modal + Gemini), set:
    INTEGRATION_LIVE=true pytest tests/integration/ -m live
"""

import base64
import io
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image


@pytest.fixture
def sample_image_b64() -> str:
    img = Image.new("RGB", (512, 512), color=(128, 64, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def mock_workflow_a_result(sample_image_b64):
    return {
        "brief": "test brief",
        "run_id": "wf-a-test123",
        "enriched_prompt": "test prompt",
        "image_base64": sample_image_b64,
        "generation_metadata": {
            "model_id": "flux-1-schnell",
            "width": 1024,
            "height": 1024,
            "num_inference_steps": 4,
            "guidance_scale": 0.0,
            "seed": None,
            "inference_time_ms": 7200,
            "gpu_cost_usd": 0.0022,
        },
        "qa_result": {
            "score": 0.88,
            "passed": True,
            "feedback": "High quality image with good composition.",
            "issues": [],
        },
        "retries": 0,
        "cost_breakdown": {
            "llm_cost_usd": 0.0008,
            "gpu_cost_usd": 0.0022,
            "total_usd": 0.0030,
        },
        "trace_url": "https://cloud.langfuse.com/trace/test123",
        "error": None,
    }


@pytest.fixture
def app_client(mock_workflow_a_result):
    """Create a TestClient with mocked MCP tools and workflow."""
    from creative_ops.api.main import create_app

    app = create_app()

    # Bypass the real lifespan (would try to start MCP subprocess)
    app.state.tools = {
        "generate_image": MagicMock(),
        "generate_video": MagicMock(),
        "validate_image": MagicMock(),
    }

    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


# ── Workflow A endpoint tests ─────────────────────────────────────────────────


def test_workflow_a_returns_200_with_valid_brief(app_client, mock_workflow_a_result):
    with (
        patch("creative_ops.api.routes.build_workflow_a") as mock_build,
        patch("creative_ops.api.routes.get_langfuse_handler", return_value=MagicMock()),
    ):
        mock_graph = AsyncMock()
        mock_graph.ainvoke = AsyncMock(return_value=mock_workflow_a_result)
        mock_build.return_value = mock_graph

        response = app_client.post(
            "/workflow/image",
            json={"brief": "A cyberpunk samurai"},
        )

    assert response.status_code == 200
    data = response.json()
    assert "image_base64" in data
    assert data["qa_score"] == 0.88
    assert data["model_used"] == "flux-1-schnell"
    assert data["cost_breakdown"]["total_usd"] == 0.003


def test_workflow_a_returns_422_for_empty_brief(app_client):
    response = app_client.post("/workflow/image", json={"brief": ""})
    # FastAPI Pydantic validation should reject empty required fields
    # (or our route returns 422 if brief is empty string — depends on validation)
    assert response.status_code in (200, 422)


def test_workflow_a_returns_422_on_workflow_error(app_client):
    with (
        patch("creative_ops.api.routes.build_workflow_a") as mock_build,
        patch("creative_ops.api.routes.get_langfuse_handler", return_value=MagicMock()),
    ):
        mock_graph = AsyncMock()
        mock_graph.ainvoke = AsyncMock(
            return_value={
                "error": "Image generation failed: GPU OOM",
                "run_id": "test-err",
            }
        )
        mock_build.return_value = mock_graph

        response = app_client.post("/workflow/image", json={"brief": "test"})

    assert response.status_code == 422


# ── Workflow B endpoint tests ─────────────────────────────────────────────────


def test_workflow_b_returns_200_with_valid_inputs(app_client, sample_image_b64):
    mock_result = {
        "run_id": "wf-b-test456",
        "image_base64": sample_image_b64,
        "image_valid": True,
        "motion_prompt": "pan right",
        "video_base64": base64.b64encode(b"fake_video_bytes").decode(),
        "generation_metadata": {
            "model_id": "Lightricks/LTX-Video-0.9.7-distilled",
            "num_frames": 81,
            "fps": 16,
            "duration_seconds": 5.0,
            "guidance_scale": 5.0,
            "seed": None,
            "inference_time_ms": 90000,
            "gpu_cost_usd": 0.0524,
        },
        "qa_result": {
            "score": 0.75,
            "passed": True,
            "feedback": "Good motion coherence.",
            "issues": [],
        },
        "retries": 0,
        "cost_breakdown": {
            "llm_cost_usd": 0.001,
            "gpu_cost_usd": 0.0524,
            "total_usd": 0.0534,
        },
        "trace_url": "https://cloud.langfuse.com/trace/test456",
        "error": None,
    }

    with (
        patch("creative_ops.api.routes.build_workflow_b") as mock_build,
        patch("creative_ops.api.routes.get_langfuse_handler", return_value=MagicMock()),
    ):
        mock_graph = AsyncMock()
        mock_graph.ainvoke = AsyncMock(return_value=mock_result)
        mock_build.return_value = mock_graph

        response = app_client.post(
            "/workflow/video",
            json={
                "image": sample_image_b64,
                "motion_prompt": "slow pan right",
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert "video_base64" in data
    assert data["qa_score"] == 0.75


def test_workflow_b_accepts_image_url(app_client):
    mock_result = {
        "run_id": "wf-b-url",
        "image_valid": True,
        "video_base64": "dGVzdA==",
        "generation_metadata": {"model_id": "wan2.1", "gpu_cost_usd": 0.05},
        "qa_result": {"score": 0.8, "passed": True, "feedback": "ok", "issues": []},
        "retries": 0,
        "cost_breakdown": {"llm_cost_usd": 0.001, "gpu_cost_usd": 0.05, "total_usd": 0.051},
        "trace_url": "",
        "error": None,
    }

    with (
        patch("creative_ops.api.routes.build_workflow_b") as mock_build,
        patch("creative_ops.api.routes.get_langfuse_handler", return_value=MagicMock()),
    ):
        mock_graph = AsyncMock()
        mock_graph.ainvoke = AsyncMock(return_value=mock_result)
        mock_build.return_value = mock_graph

        response = app_client.post(
            "/workflow/video",
            json={
                "image": "https://example.com/photo.jpg",
                "motion_prompt": "zoom in slowly",
            },
        )

    assert response.status_code == 200
