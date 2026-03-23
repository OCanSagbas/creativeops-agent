# CreativeOps Agent

A production-grade multi-agent orchestrator that handles AI-powered creative content generation workflows. The system receives high-level creative briefs, decomposes them into executable steps, and coordinates between multiple AI models and tools to produce final image and video outputs.

> **Live API:** `https://creative-ops-agent-464276378211.us-central1.run.app`
> **Demo UI:** `https://creative-ops-agent-464276378211.us-central1.run.app/ui/`
> **Loom Video:** _[link will be added after recording]_

---

## Architecture Overview

```
                        ┌─────────────────────────────────────┐
                        │           FastAPI REST API          │
                        │   POST /workflow/image              │
                        │   POST /workflow/video              │
                        └──────────────┬──────────────────────┘
                                       │
                        ┌──────────────▼──────────────────────┐
                        │        LangGraph Orchestrator       │
                        │                                     │
                        │  ┌─────────────┐  ┌──────────────┐  │
                        │  │ Workflow A  │  │  Workflow B  │  │
                        │  │ (Image Gen) │  │ (Img→Video)  │  │
                        │  └──────┬──────┘  └──────┬───────┘  │
                        └─────────┼────────────────┼──────────┘
                                  │                │
                    ┌─────────────▼────────────────▼──────────┐
                    │            Agent Nodes                  │
                    │                                         │
                    │  OrchestratorAgent  ImageAgent          │
                    │  VideoAgent         QAAgent (vision)    │
                    └─────────────────────┬───────────────────┘
                                          │  tool calls
                    ┌─────────────────────▼───────────────────┐
                    │           MCP Server (stdio)            │
                    │                                         │
                    │  generate_image  generate_video         │
                    │  validate_image                         │
                    └──────────┬────────────────────┬─────────┘
                               │                    │
               ┌───────────────▼──┐      ┌──────────▼───────────┐
               │  Modal Endpoint  │      │   Modal Endpoint     │
               │  SDXL-Lightning  │      │   LTX-Video (video)  │
               │  (L40S GPU)      │      │   (L40S GPU)         │
               └──────────────────┘      └──────────────────────┘

                    All agent actions traced end-to-end via Langfuse
```

---

## Workflows

### Workflow A — Stylized Image Generation

1. **parse_brief** — Gemini extracts `style`, `subject`, `environment` from the creative brief
2. **generate_image** — Image Agent invokes `generate_image` MCP tool → Modal SDXL-Lightning endpoint
3. **qa_review** — QA Agent sends image to Gemini vision; scores 0–1 against threshold (0.7)
4. **retry loop** — If score < 0.7 and retries < 2, QA feedback is appended to prompt and image is regenerated
5. **assemble_output** — Returns image URL + model params + QA score + cost breakdown

### Workflow B — Image-to-Video

1. **validate_image** — Video Agent invokes `validate_image` MCP tool (checks dimensions, format)
2. **generate_video** — Video Agent invokes `generate_video` MCP tool → Modal Wan2.1 endpoint
3. **qa_review** — QA Agent assesses video quality and motion coherence via Gemini vision
4. **retry loop** — Same retry logic as Workflow A (max 2 retries)
5. **assemble_output** — Returns video URL + duration + QA score + cost breakdown

---

## Tech Stack

| Concern | Choice | Rationale |
|---|---|---|
| Agent Framework | **LangGraph** | Explicit state machines make the QA retry loop deterministic and debuggable; both existing projects in the team already use LangGraph |
| LLM Provider | **Google Gemini 2.0 Flash** | Free tier (no credit card), native multimodal vision for QA, generous rate limits |
| Image Model | **SDXL-Lightning** (Modal L40S) | ByteDance 4-step distilled UNet on SDXL base, Apache 2.0, ~2-5s warm inference, guidance_scale=0 |
| Video Model | **LTX-Video-0.9.7-distilled** (Modal L40S) | Lightricks distilled model, 7-step inference (~30-60s), Apache 2.0, 3-stage pipeline with latent upscaling |
| Tool Interface | **MCP (Model Context Protocol)** | Decouples agent logic from infrastructure; any agent can call any tool without knowing the underlying HTTP endpoint |
| Observability | **Langfuse** | Free cloud tier, native LangChain callback support, supports custom score events for GPU cost logging |
| REST API | **FastAPI** | Async-native, automatic OpenAPI docs, lightweight |
| Demo UI | **Gradio** | Fast to build, supports image/video display out of the box |
| Deployment | **GCP Cloud Run** | Serverless, Dockerfile-based, free tier, easy GitHub Actions integration |
| GPU Platform | **Modal** | Recommended in brief, $5 free credits, best DX for Python GPU workloads, handles cold starts with `@modal.enter` |

---

## Framework Choice — LangGraph

LangGraph was chosen over alternatives (CrewAI, OpenAI Agents SDK, Google ADK) for the following reasons:

**Why LangGraph:**
- **Explicit state machines** — the retry loop (QA fails → regenerate → QA again, max 2x) requires precise conditional edges that are hard to express reliably in prompt-based multi-agent systems
- **TypedDict state** — every piece of data flowing between agents (brief, image URL, QA score, retry count) is typed and inspectable at each step
- **Async-native** — all nodes are `async def`, which is critical for non-blocking I/O when calling Modal HTTP endpoints
- **LangChain tool compatibility** — `langchain-mcp-adapters` converts MCP tool schemas to LangChain `BaseTool` with zero boilerplate
- **Langfuse callback integration** — a single `CallbackHandler` passed to `.ainvoke()` automatically traces every node, LLM call, and tool invocation

**Trade-offs considered:**
- CrewAI: higher-level abstraction, less control over the retry state machine
- OpenAI Agents SDK: tightly coupled to OpenAI models; switching to Gemini requires workarounds
- Google ADK: newer, less community tooling, fewer integration examples

---

## Project Structure

```
creative-ops-agent/
├── .github/workflows/
│   ├── lint.yml              # ruff on every push
│   ├── test.yml              # pytest on every PR
│   └── deploy.yml            # Cloud Run + Modal deploy on merge to main
│
├── src/
│   ├── modal_apps/
│   │   ├── image_model.py    # FLUX.1-schnell Modal endpoint (legacy, kept for reference)
│   │   ├── image_model_2.py  # SDXL-Lightning Modal endpoint (L40S) — active
│   │   └── video_model.py    # LTX-Video-0.9.7-distilled Modal endpoint (L40S)
│   │
│   └── creative_ops/
│       ├── config.py          # Pydantic BaseSettings, reads .env
│       ├── mcp/
│       │   └── server.py      # MCP server: generate_image, generate_video, validate_image
│       ├── graphs/
│       │   ├── state.py       # WorkflowAState, WorkflowBState TypedDicts
│       │   ├── workflow_a.py  # Stylized image gen StateGraph
│       │   └── workflow_b.py  # Image-to-video StateGraph
│       ├── agents/
│       │   ├── orchestrator.py  # parse_brief_node, assemble_output_node
│       │   ├── image_agent.py   # generate_image_node
│       │   ├── video_agent.py   # validate_image_node, generate_video_node
│       │   └── qa_agent.py      # qa_review_node (Gemini vision)
│       ├── api/
│       │   ├── main.py          # FastAPI app + lifespan
│       │   └── routes.py        # POST /workflow/image, POST /workflow/video
│       └── observability/
│           └── langfuse_setup.py  # CallbackHandler factory + GPU cost logger
│
├── ui/
│   └── app.py               # Gradio demo, 2 tabs: Workflow A & B
│
├── tests/
│   ├── unit/
│   │   ├── test_workflow_a.py   # Mocked Modal + Gemini
│   │   └── test_workflow_b.py
│   └── integration/
│       └── test_api.py          # Live endpoint tests
│
├── Dockerfile               # Multi-stage, python:3.12-slim
├── pyproject.toml           # Pinned dependencies
├── .env.example             # All required secrets documented
├── README.md
└── IMPROVEMENTS.md          # FinOps, DB schema, service decomposition
```

---

## Setup

### Prerequisites

- Python 3.12+
- [Modal CLI](https://modal.com/docs/reference/cli) (`pip install modal`)
- [Google Gemini API key](https://aistudio.google.com/) (free, no credit card)
- [Langfuse account](https://cloud.langfuse.com/) (free cloud tier)
- GCP project with Cloud Run enabled (for deployment)

### 1. Clone and install

```bash
git clone https://github.com/your-username/creative-ops-agent
cd creative-ops-agent
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure environment

```bash
cp .env.example .env
# Fill in the values in .env
```

Required variables (see `.env.example` for full list):

| Variable | Description |
|---|---|
| `GEMINI_API_KEY` | Google AI Studio API key |
| `MODAL_TOKEN_ID` | Modal token ID (`modal token new`) |
| `MODAL_TOKEN_SECRET` | Modal token secret |
| `LANGFUSE_PUBLIC_KEY` | Langfuse project public key |
| `LANGFUSE_SECRET_KEY` | Langfuse project secret key |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` (default) |
| `GCP_PROJECT_ID` | GCP project for Cloud Run deployment |

### 3. Deploy Modal GPU endpoints

```bash
# Deploy image model (SDXL-Lightning on L40S)
modal deploy src/modal_apps/image_model_2.py

# Deploy video model (LTX-Video-0.9.7-distilled on L40S)
modal deploy src/modal_apps/video_model.py
```

After deployment, Modal prints the endpoint URLs. Copy these into your `.env`:

```
MODAL_IMAGE_ENDPOINT=https://your-workspace--sdxl-lightning-model-generate.modal.run
MODAL_VIDEO_ENDPOINT=https://your-workspace--video-model.modal.run
```

### 4. Run locally

```bash
# Start the FastAPI server
uvicorn creative_ops.api.main:app --reload --port 8000

# In another terminal, start the Gradio UI
python ui/app.py
```

API docs available at `http://localhost:8000/docs`

---

## Running Workflows

### Via REST API

**Workflow A — Stylized Image Generation:**
```bash
curl -X POST http://localhost:8000/workflow/image \
  -H "Content-Type: application/json" \
  -d '{"brief": "Generate a cyberpunk portrait of a samurai in a neon-lit Tokyo alley"}'
```

**Workflow B — Image-to-Video:**
```bash
curl -X POST http://localhost:8000/workflow/video \
  -H "Content-Type: application/json" \
  -d '{
    "image": "https://example.com/your-image.jpg",
    "motion_prompt": "Slow camera pan to the right with subtle particle effects"
  }'
```

### Response format (both workflows)

```json
{
  "output_url": "https://storage.googleapis.com/...",
  "model_used": "flux-1-schnell",
  "generation_params": { "steps": 4, "guidance_scale": 3.5, "seed": 42 },
  "qa_score": 0.85,
  "qa_feedback": "Strong composition, vivid neon lighting, subject clearly defined.",
  "cost_breakdown": {
    "llm_cost_usd": 0.0010,
    "gpu_cost_usd": 0.0120,
    "total_usd": 0.0130
  },
  "trace_url": "https://cloud.langfuse.com/trace/abc123"
}
```

---

## Running Tests

```bash
# Unit tests (no external calls, everything mocked)
pytest tests/unit/ -v

# Integration tests (requires .env with real keys)
pytest tests/integration/ -v
```

---

## Deployment

### GCP Cloud Run (automated via CI/CD)

Pushes to `main` trigger the GitHub Actions deploy workflow automatically. To deploy manually:

```bash
# Build and push Docker image
gcloud builds submit --tag gcr.io/$GCP_PROJECT_ID/creative-ops-agent

# Deploy to Cloud Run
gcloud run deploy creative-ops-agent \
  --image gcr.io/$GCP_PROJECT_ID/creative-ops-agent \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars GEMINI_API_KEY=$GEMINI_API_KEY,...
```

### Cold Start Strategy

Modal endpoints use `@modal.enter` to load model weights into GPU memory once per container lifecycle. Subsequent requests within the same container (warm) have no model loading overhead. The FastAPI routes handle Modal cold start latency (~15–30s for FLUX, ~45s for Wan2.1) by returning the result synchronously — for production, this should move to an async job queue (see `IMPROVEMENTS.md`).

---

## Observability

Every workflow run produces a single Langfuse trace containing:

- All LangGraph node executions with inputs/outputs and latency
- Every LLM call with token counts (input/output) and estimated cost
- Every MCP tool invocation with inputs, outputs, and latency
- GPU inference cost (logged as a custom `score` from Modal response metadata)
- Total workflow cost = LLM cost + GPU cost

Access your traces at [cloud.langfuse.com](https://cloud.langfuse.com) after running any workflow.

---

## CI/CD

| Workflow | Trigger | Action |
|---|---|---|
| `lint.yml` | Every push | `ruff check` + `ruff format --check` |
| `test.yml` | Every PR | `pytest tests/unit/` |
| `deploy.yml` | Merge to `main` | `modal deploy` both GPU apps + `gcloud run deploy` |

---

## Cost Estimates (per workflow run)

| Item | Workflow A | Workflow B |
|---|---|---|
| Gemini (parse + QA) | ~$0.001 | ~$0.001 |
| FLUX.1-schnell (A10G, ~8s) | ~$0.012 | — |
| LTX-Video (L40S, ~45s) | — | ~$0.026 |
| **Total (no retry)** | **~$0.013** | **~$0.027** |
| **Total (2 retries)** | **~$0.037** | **~$0.079** |

All costs are tracked per-run in Langfuse.
# creative-ops-agent
# creativeops-agent
# creativeops-agent
# creativeops-agent
# creative-ops-agent
