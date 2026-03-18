"""FLUX.1-schnell image generation endpoint hosted on Modal (A10G GPU).

Deploy:
    modal deploy src/modal_apps/image_model.py

The endpoint URL is printed after deployment. Copy it to MODAL_IMAGE_ENDPOINT in .env.

Cold-start strategy:
    Model weights are downloaded once into a Modal Volume on first build.
    The model is loaded into GPU memory in @modal.enter, which runs once per
    container lifecycle. Warm containers (reused within 5 minutes) have zero
    model-loading overhead. Expected cold start: ~15-20s. Warm latency: ~3-8s.
"""

import base64
import io
import time

import modal

# ── Modal app definition ──────────────────────────────────────────────────────
app = modal.App("flux-image-model")

# Persistent volume for HF model cache (avoids re-downloading on every cold start)
cache_volume = modal.Volume.from_name("flux-hf-cache", create_if_missing=True)

MODEL_ID = "black-forest-labs/FLUX.1-schnell"

# Container image with all ML dependencies
# HF_HUB_CACHE is set so Hugging Face automatically caches weights to the volume
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "fastapi[standard]",
        "torch==2.5.1",
        "diffusers==0.32.1",
        "transformers==4.48.3",
        "accelerate==1.3.0",
        "safetensors==0.4.5",
        "huggingface_hub==0.28.1",
        "Pillow==11.1.0",
        "sentencepiece",
    )
    .env({"HF_HUB_CACHE": "/cache"})
)

# GPU cost estimate: A10G = $0.000306/s (Modal pricing as of 2026)
L40S_COST_PER_SECOND = 0.000542


@app.cls(
    gpu="L40S",
    image=image,
    volumes={"/cache": cache_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=600,
)
class FluxImageModel:
    @modal.enter()
    def load_model(self) -> None:
        """Load model into GPU memory once per container lifecycle."""
        import os

        import torch
        from diffusers import FluxPipeline

        print("Loading FLUX.1-schnell into GPU memory...")
        self.pipe = FluxPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            token=os.environ.get("HF_TOKEN"),
        )
        self.pipe = self.pipe.to("cuda")
        # Memory optimization: keep CPU offload disabled for speed
        self.pipe.enable_attention_slicing()
        self.pipe.enable_sequential_cpu_offload()
        print("✓ FLUX.1-schnell ready")

    @modal.fastapi_endpoint(method="POST")
    def generate(self, request: dict) -> dict:
        """Generate an image from a text prompt.

        Request body:
            prompt (str): Text prompt for image generation
            width (int): Image width in pixels (default: 1024)
            height (int): Image height in pixels (default: 1024)
            num_inference_steps (int): Denoising steps (default: 4)
            guidance_scale (float): CFG scale (default: 0.0 for schnell)
            seed (int | None): Random seed for reproducibility

        Returns:
            image_base64 (str): Base64-encoded PNG image
            model_id (str): Model identifier
            inference_time_ms (int): Wall-clock inference time
            gpu_cost_usd (float): Estimated GPU cost for this generation
        """
        import torch

        prompt = request.get("prompt", "")
        width = int(request.get("width", 1024))
        height = int(request.get("height", 1024))
        steps = int(request.get("num_inference_steps", 4))
        guidance_scale = float(request.get("guidance_scale", 0.0))
        seed = request.get("seed", None)

        generator = torch.Generator("cuda").manual_seed(seed) if seed is not None else None

        start = time.perf_counter()
        result = self.pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
            output_type="pil",
        )
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        # Encode to base64
        img = result.images[0]
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        image_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        gpu_cost = round((elapsed_ms / 1000) * L40S_COST_PER_SECOND, 6)

        return {
            "image_base64": image_b64,
            "model_id": MODEL_ID,
            "width": width,
            "height": height,
            "num_inference_steps": steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "inference_time_ms": elapsed_ms,
            "gpu_cost_usd": gpu_cost,
        }
