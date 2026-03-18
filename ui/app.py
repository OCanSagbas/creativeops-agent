"""Gradio demo UI for CreativeOps Agent.

Single unified interface — user writes a creative brief and optionally uploads
an image. The orchestrator agent decides which workflow to run:
    - brief only            → Workflow A (image generation with FLUX.1)
    - brief + image upload  → Workflow B (image-to-video with LTX-Video)

Talks to the FastAPI backend (default: http://localhost:8000).
Set API_BASE_URL env var to point at the deployed Cloud Run URL.
"""

import base64
import io
import os
import tempfile

import gradio as gr
import httpx
from PIL import Image

_port = os.environ.get("PORT", "8080")
API_BASE_URL = os.environ.get("API_BASE_URL", f"http://localhost:{_port}")
HTTP_TIMEOUT = httpx.Timeout(600.0, connect=10.0)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _base64_to_pil(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def _base64_to_video_file(b64: str) -> str:
    video_bytes = base64.b64decode(b64)
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.write(video_bytes)
    tmp.close()
    return tmp.name


def _format_cost(cost: dict) -> str:
    return (
        "| Item | Cost |\n"
        "|------|------|\n"
        f"| LLM (Gemini) | ${cost.get('llm_cost_usd', 0):.6f} |\n"
        f"| GPU inference | ${cost.get('gpu_cost_usd', 0):.6f} |\n"
        f"| **Total** | **${cost.get('total_usd', 0):.6f}** |"
    )


# ── Unified handler ───────────────────────────────────────────────────────────


def run_workflow(brief: str, image_file):
    """
    Single entry point. Orchestrator decides the workflow:
      - brief only         -> Workflow A (image generation)
      - brief + image file -> Workflow B (image-to-video)
    """
    if not brief.strip():
        yield (
            gr.update(visible=False),
            gr.update(visible=False),
            "❌ Please enter a creative brief.",
            "",
            "",
            "",
        )
        return

    payload: dict = {"brief": brief}
    if image_file is not None:
        with open(image_file, "rb") as f:
            payload["image"] = base64.b64encode(f.read()).decode()
        status_msg = "⏳ Running Workflow B… (video generation may take 60–120s)"
    else:
        status_msg = "⏳ Running Workflow A… (first run may take 15–30s)"

    yield (gr.update(visible=False), gr.update(visible=False), status_msg, "", "", "")

    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            resp = client.post(f"{API_BASE_URL}/workflow/run", json=payload)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as e:
        yield (
            gr.update(visible=False),
            gr.update(visible=False),
            f"❌ API Error {e.response.status_code}: {e.response.text}",
            "",
            "",
            "",
        )
        return
    except Exception as e:
        yield (gr.update(visible=False), gr.update(visible=False), f"❌ Error: {e}", "", "", "")
        return

    workflow_type = data.get("workflow_type", "image")

    passed = data["qa_score"] >= 0.7
    qa_info = (
        f"**QA Score:** {data['qa_score']:.2f} / 1.00\n"
        f"**Result:** {'✅ Passed' if passed else '⚠️ Low score'}\n"
        f"**Feedback:** {data['qa_feedback']}\n"
        f"**Retries:** {data['retries_used']}\n"
        f"**Model:** {data['model_used']}\n"
        f"**Workflow:** {workflow_type.upper()}"
    )
    cost_md = _format_cost(data["cost_breakdown"])
    trace_md = f"[Langfuse trace]({data['trace_url']})" if data.get("trace_url") else ""
    params_md = "  \n".join(f"**{k}:** {v}" for k, v in data["generation_params"].items() if v is not None)

    if workflow_type == "video":
        video_path = _base64_to_video_file(data["output_base64"])
        yield (
            gr.update(value=None, visible=False),
            gr.update(value=video_path, visible=True),
            qa_info,
            cost_md,
            trace_md,
            params_md,
        )
    else:
        image = _base64_to_pil(data["output_base64"])
        yield (
            gr.update(value=image, visible=True),
            gr.update(value=None, visible=False),
            qa_info,
            cost_md,
            trace_md,
            params_md,
        )


# ── Gradio layout ─────────────────────────────────────────────────────────────

with gr.Blocks(title="CreativeOps Agent", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # CreativeOps Agent
        Multi-agent AI creative content generation — LangGraph + Gemini + FLUX.1 + LTX-Video

        The orchestrator analyzes the brief and automatically routes to the correct workflow:
        - **Brief only** → Workflow A — image generation with FLUX.1
        - **Brief + image upload** → Workflow B — image-to-video with LTX-Video
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            brief_input = gr.Textbox(
                label="Creative Brief",
                placeholder="e.g. A cyberpunk samurai portrait standing in neon-lit Tokyo streets",
                lines=5,
            )
            image_input = gr.Image(
                label="Source Image (optional — upload to trigger video generation)",
                type="filepath",
            )
            run_btn = gr.Button("🚀 Generate", variant="primary", size="lg")

        with gr.Column(scale=2):
            image_output = gr.Image(label="Generated Image", type="pil", visible=False)
            video_output = gr.Video(label="Generated Video", visible=False)

    with gr.Row():
        with gr.Column():
            qa_output = gr.Markdown(label="QA Review")
        with gr.Column():
            cost_output = gr.Markdown(label="Cost Breakdown")

    with gr.Row():
        trace_output = gr.Markdown(label="Langfuse Trace")
        params_output = gr.Markdown(label="Generation Parameters")

    run_btn.click(
        fn=run_workflow,
        inputs=[brief_input, image_input],
        outputs=[image_output, video_output, qa_output, cost_output, trace_output, params_output],
    )


if __name__ == "__main__":
    import uvicorn

    # When run directly, start the full FastAPI app (which mounts Gradio at /ui).
    # Access the UI at http://localhost:8000/ui
    # This mirrors the Cloud Run deployment exactly.
    print("Starting CreativeOps Agent at http://localhost:8000")
    print("Gradio UI: http://localhost:8000/ui")
    uvicorn.run(
        "creative_ops.api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
