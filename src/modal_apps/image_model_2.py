"""SDXL-Lightning image generation endpoint hosted on Modal (L40S GPU).

Deploy:
    modal deploy src/modal_apps/image_model_2.py

The endpoint URL is printed after deployment. Copy it to MODAL_IMAGE_ENDPOINT in .env.

Cold-start strategy:
    Model weights are downloaded once into a Modal Volume on first build.
    The UNet weights are loaded in @modal.enter, which runs once per container
    lifecycle. Warm containers have zero model-loading overhead.
    Expected cold start: ~20-30s. Warm latency: ~2-5s.

Model:
    ByteDance/SDXL-Lightning (4-step distilled UNet on SDXL base)
    4x faster than standard SDXL. guidance_scale must be 0.0 for distilled checkpoints.
"""

import base64
import io
import time

import modal

# ── Modal app definition ──────────────────────────────────────────────────────
app = modal.App("sdxl-lightning-model")

# Persistent volume for HF model cache (avoids re-downloading on every cold start)
cache_volume = modal.Volume.from_name("sdxl-lightning-cache", create_if_missing=True)

BASE_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
LIGHTNING_REPO = "ByteDance/SDXL-Lightning"
LIGHTNING_CKPT = "sdxl_lightning_4step_unet.safetensors"
MODEL_ID = "ByteDance/SDXL-Lightning"

# Container image with all ML dependencies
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

# GPU cost estimate: L40S = $0.000542/s (Modal pricing as of 2026)
L40S_COST_PER_SECOND = 0.000542


@app.cls(
    gpu="L40S",
    image=image,
    volumes={"/cache": cache_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=600,
)
class SDXLLightningModel:
    @modal.enter()
    def load_model(self) -> None:
        """Load SDXL-Lightning 4-step UNet into GPU memory once per container lifecycle."""
        import os

        import torch
        from diffusers import EulerDiscreteScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        hf_token = os.environ.get("HF_TOKEN")
        print("Loading SDXL-Lightning 4-step UNet...")

        # Load the distilled 4-step UNet on top of SDXL base
        unet = UNet2DConditionModel.from_config(
            BASE_MODEL_ID,
            subfolder="unet",
            token=hf_token,
        ).to("cuda", torch.float16)

        unet.load_state_dict(
            load_file(
                hf_hub_download(LIGHTNING_REPO, LIGHTNING_CKPT, token=hf_token),
                device="cuda",
            )
        )

        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            BASE_MODEL_ID,
            unet=unet,
            torch_dtype=torch.float16,
            variant="fp16",
            token=hf_token,
        ).to("cuda")

        # EulerDiscrete with trailing timestep spacing is required for Lightning
        self.pipe.scheduler = EulerDiscreteScheduler.from_config(
            self.pipe.scheduler.config,
            timestep_spacing="trailing",
        )

        self.pipe.enable_attention_slicing()
        print("✓ SDXL-Lightning ready")

    @modal.fastapi_endpoint(method="POST")
    def generate(self, request: dict) -> dict:
        """Generate an image from a text prompt.

        Request body:
            prompt (str): Text prompt for image generation
            width (int): Image width in pixels (default: 1024, multiple of 8)
            height (int): Image height in pixels (default: 1024, multiple of 8)
            num_inference_steps (int): Denoising steps (default: 4, max: 8)
            guidance_scale (float): CFG scale (must be 0.0 for distilled model)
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

        buf = io.BytesIO()
        result.images[0].save(buf, format="PNG")
        image_b64 = base64.b64encode(buf.getvalue()).decode()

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
