# Production Improvements

This document describes how CreativeOps Agent would evolve from its current MVP state to a production-ready, cost-efficient system at scale.

---

## 0. Cold Start Handling

### Current Behaviour

Modal GPU containers (L40S) spin down after ~5 minutes of inactivity. A cold start adds **~50–60 seconds** to the first request after an idle period. This was measured using per-node `[TIMING]` instrumentation added to the LangGraph nodes:

```
[TIMING] _tune_params (LLM):                  ~4s
[TIMING] modal_http_call (cold start + inf):   ~93s  ← bottleneck
[TIMING] modal_gpu_inference_only:             ~37s
cold_start overhead (measured):               ~56s
```

### Our Approach

The system **detects and surfaces cold starts** rather than hiding them:

1. **Detection** — every response includes `inference_time_ms` (GPU-only, measured inside Modal) and `modal_http_call_ms` (total HTTP round-trip measured in the agent node). `cold_start_ms = modal_http_call_ms - inference_time_ms`.

2. **Surfaced in API response** — `generation_params.cold_start_ms` and `generation_params.cold_start_detected` are returned in the workflow response so clients can display an appropriate message.

3. **UI warning** — the Gradio UI displays a notice when `cold_start_detected=True`: *"GPU container was cold — subsequent requests will be ~3× faster."*

4. **Documented SLA** — the README documents expected latency: cold ~90s, warm ~40s.

### Why Not `keep_warm=1`?

`keep_warm=1` keeps an L40S container running continuously: `$0.000542/s × 86400 = $46.8/day`. At demo/evaluation scale this is not cost-efficient. `keep_warm` is appropriate when daily GPU inference cost from actual requests exceeds the always-on cost (roughly 90,000+ requests per day at $0.05/request).

---

## 1. FinOps & Cost Optimization

### Budget Alerts and Per-Workflow Cost Caps

Every workflow run already produces a Langfuse trace with `llm_cost_usd`, `gpu_cost_usd`, and `total_usd` attached as scores. At production scale, this data enables:

- **Per-workflow budget caps**: A middleware layer checks the rolling 24-hour cost for a given `user_id` before invoking the LangGraph graph. If the user has exceeded their daily budget (e.g. $5/day), the API returns `429 Budget Exceeded` with a retry-after header.
- **Real-time budget alerts**: A Langfuse webhook (or a cron job querying the Langfuse API) aggregates `total_usd` scores by tag (`workflow_a`, `workflow_b`) and fires a PagerDuty/Slack alert when the daily total crosses a configurable threshold.
- **Hard stops on retry loops**: The QA retry loop currently runs up to `MAX_RETRIES=2`. In production, the retry decision function `_should_retry` would also check whether the cumulative GPU cost for this run exceeds a per-run cap (e.g. $0.10 for images, $0.60 for videos) and force `"done"` if the cap is hit.

### Cost-Based Routing Between Inference Providers

Rather than always routing to the same Modal endpoint, a `ProviderRouter` component would select the cheapest available provider for each model:

```
Image generation priority: Modal A10G → Replicate (FLUX API) → Fal.ai
Video generation priority: Modal A100 → Replicate (Wan2.1 API) → Fal.ai
```

Selection factors: provider's current queue depth (estimated latency), price per second (tracked in a config table), and whether the provider has reported errors in the last 5 minutes. If Modal is in a cold-start state and latency would exceed a time-budget SLA, the router falls back to a managed API (Replicate/Fal) at a slightly higher cost.

### Dashboarding on Trace Data

Langfuse exports trace data to a data warehouse (BigQuery recommended for GCP users). On top of that, a Metabase or Grafana dashboard would surface:

- Daily spend by workflow type and user cohort
- Cost per successful generation vs. cost per retry
- P95/P99 GPU inference time vs. target latency SLA
- QA pass rate by model and prompt complexity (identifies prompts that systemically fail QA and cost extra in retries)

---

## 2. Database Schema & Data Design

### Technology Choice

**PostgreSQL on Cloud SQL** (primary operational store) + **Google Cloud Storage** (asset storage) + **BigQuery** (analytics, fed by Cloud SQL replication).

PostgreSQL because: ACID transactions for cost records, JSONB columns for flexible metadata, and mature Django/SQLAlchemy ORM support. At 100M runs/year, table partitioning by `created_at` keeps query latency acceptable without sharding.

### Schema

```sql
-- Core workflow run record
CREATE TABLE workflow_runs (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id       TEXT NOT NULL,
    workflow_type TEXT NOT NULL CHECK (workflow_type IN ('image', 'video')),
    status        TEXT NOT NULL DEFAULT 'pending',  -- pending | running | success | failed
    input_brief   TEXT,
    input_image_key TEXT,          -- GCS object key for input image (workflow B)
    motion_prompt TEXT,
    retries_used  SMALLINT NOT NULL DEFAULT 0,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at  TIMESTAMPTZ,
    langfuse_trace_url TEXT
) PARTITION BY RANGE (created_at);

-- One record per generation attempt (including retries)
CREATE TABLE generation_events (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id          UUID NOT NULL REFERENCES workflow_runs(id) ON DELETE CASCADE,
    attempt_number  SMALLINT NOT NULL DEFAULT 1,
    model_id        TEXT NOT NULL,
    output_key      TEXT,          -- GCS object key for generated image/video
    params          JSONB,         -- width, height, steps, seed, etc.
    inference_ms    INTEGER,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- QA evaluation for each generation attempt
CREATE TABLE qa_results (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    generation_id   UUID NOT NULL REFERENCES generation_events(id) ON DELETE CASCADE,
    score           NUMERIC(4,3) NOT NULL,
    passed          BOOLEAN NOT NULL,
    feedback        TEXT,
    issues          JSONB,
    reviewed_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Cost ledger — one row per billable operation
CREATE TABLE cost_records (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id          UUID NOT NULL REFERENCES workflow_runs(id) ON DELETE CASCADE,
    cost_type       TEXT NOT NULL CHECK (cost_type IN ('llm', 'gpu', 'storage', 'egress')),
    provider        TEXT NOT NULL,  -- gemini, modal, gcs
    amount_usd      NUMERIC(12,8) NOT NULL,
    tokens_in       INTEGER,
    tokens_out      INTEGER,
    inference_ms    INTEGER,
    recorded_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_cost_records_run_id ON cost_records(run_id);
CREATE INDEX idx_workflow_runs_user_id ON workflow_runs(user_id, created_at DESC);
```

### Asset Storage & Serving

Generated images and videos are stored in **Google Cloud Storage** with the following strategy:

- Objects stored at `gs://{bucket}/{user_id}/{run_id}/{attempt}.{ext}`
- All generated assets served via **signed URLs** (15-minute expiry for API responses, 24-hour expiry for UI display)
- After 30 days, objects are automatically moved to `NEARLINE` storage class via a GCS lifecycle rule (10x cheaper, 6-second access time — acceptable for historical retrieval)
- After 1 year, moved to `COLDLINE` or deleted per user data retention policy

For high-traffic scenarios, a CDN (Cloud CDN or Cloudflare) sits in front of GCS for public/shared assets to avoid repeated egress costs.

---

## 3. Service Architecture & Scalability

### Decomposing the Monolith

The current single FastAPI app would be split into independent services:

```
API Gateway (Cloud Run)
    ├── Orchestrator Service  ← LangGraph graph execution, state management
    ├── Image Service        ← wraps Modal FLUX endpoint, handles retries
    ├── Video Service        ← wraps Modal Wan2.1 endpoint, handles retries
    └── QA Service           ← Gemini vision evaluation, configurable thresholds
```

Services communicate via **Google Cloud Pub/Sub** topics rather than direct HTTP calls. The orchestrator publishes a `GenerationRequested` event; the image/video service consumes it, generates the content, and publishes a `GenerationCompleted` event. This decoupling means:
- A slow video generation job doesn't block image generation jobs
- Each service scales independently based on its own queue depth
- Services can be replaced (e.g. swap Wan2.1 for a newer model) without touching the orchestrator

### Queueing Strategy

- **Cloud Pub/Sub** for async workflow execution (fire-and-forget from the client's perspective, result delivered via webhook or polling)
- **Client-facing API** immediately returns a `run_id`. Client polls `GET /workflow/{run_id}/status` or receives a webhook when complete
- Queue depth and age metrics are exported to Cloud Monitoring; Cloud Run autoscaling rules trigger additional instances when queue age exceeds 30s

### Caching

- **Prompt-to-image cache**: SHA256 hash of (model_id + prompt + seed + params) → GCS object key. If an identical generation has already been run, return the cached result immediately with near-zero cost. This is especially effective for popular prompts in consumer apps.
- **QA result cache**: If the same image (hash of base64) has already been QA-reviewed, return the cached QA score. Saves ~$0.001/review and reduces Gemini API latency.
- Implemented with **Redis on Memorystore** (50ms lookups, configurable TTL, 1-day default).

### Rate Limiting

Per-user rate limiting at the API Gateway level using a **token bucket algorithm** stored in Redis:
- Free tier: 5 image generations / hour, 2 video generations / hour
- Paid tier: configurable per plan
- Global rate limits against each inference provider to stay within their published limits

### Failover Across Inference Providers

The `ProviderRouter` (described in FinOps section) implements an **active-passive failover** pattern:

1. Primary request goes to Modal
2. If Modal returns `503` or times out after 30s: automatic retry on Replicate
3. If Replicate also fails: retry on Fal.ai
4. If all three fail: return a `503 Service Unavailable` with a `Retry-After` header

Provider health is tracked in a Redis sorted set updated every 30 seconds by a background health-check task. Failed providers are temporarily removed from the rotation (exponential backoff: 1min → 5min → 30min), avoiding cascading retries during extended outages.
