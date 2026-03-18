"""LTX-Video-0.9.7-distilled image-to-video endpoint hosted on Modal (L40S GPU).

Deploy:
    modal deploy src/modal_apps/video_model.py

The endpoint URL is printed after deployment. Copy it to MODAL_VIDEO_ENDPOINT in .env.

Cold-start strategy:
    LTX-Video weights (~26GB) are cached in a Modal Volume. The pipeline is loaded
    into GPU memory in @modal.enter. Expected cold start: ~30-60s. Warm: ~30-60s
    inference time for 97 frames (480x832) at 24fps.

Speed:
    13B distilled model, only 7 inference steps. L40S (48GB GDDR6) fits all weights with headroom.
    Estimated inference: ~30-60s per video (vs 17min for Wan2.1-14B at 50 steps).
"""

import base64
import io
import time

import modal

app = modal.App("ltxv-video-model")

# Persistent volume for HF model cache
cache_volume = modal.Volume.from_name("ltxv-hf-cache", create_if_missing=True)

MODEL_ID = "Lightricks/LTX-Video-0.9.7-distilled"
UPSAMPLER_ID = "Lightricks/ltxv-spatial-upscaler-0.9.7"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "fastapi[standard]",
        "torch==2.5.1",
        "torchvision",
        "transformers>=4.50.0",
        "accelerate>=1.3.0",
        "safetensors==0.4.5",
        "huggingface_hub>=0.28.1",
        "Pillow==11.1.0",
        "imageio==2.36.1",
        "imageio-ffmpeg==0.5.1",
        "av==16.1.0",
        "sentencepiece",
        "ftfy",
        "einops",
    )
    .run_commands("pip install git+https://github.com/huggingface/diffusers.git")
    .env({"HF_HUB_CACHE": "/cache"})
)

# L40S = $0.000583/s (Modal pricing as of 2026)
GPU_COST_PER_SECOND = 0.000583


@app.cls(
    gpu="L40S",
    image=image,
    volumes={"/cache": cache_volume},
    timeout=600,
    retries=0,
)
class LTXVideoModel:
    @modal.enter()
    def load_model(self) -> None:
        import torch
        from diffusers import LTXConditionPipeline, LTXLatentUpsamplePipeline
        from diffusers.utils import export_to_video

        self.export_to_video = export_to_video
        print("Loading LTX-Video-0.9.7-distilled...")
        self.pipe = LTXConditionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
        self.pipe_upsample = LTXLatentUpsamplePipeline.from_pretrained(
            UPSAMPLER_ID, vae=self.pipe.vae, torch_dtype=torch.bfloat16
        )
        self.pipe.to("cuda")
        self.pipe_upsample.to("cuda")
        self.pipe.vae.enable_tiling()
        print("✓ LTX-Video ready")

    @modal.fastapi_endpoint(method="POST")
    def generate(self, request: dict) -> dict:
        """Generate a video from an input image and motion prompt.

        Request body:
            image_base64 (str): Base64-encoded input image (PNG/JPEG)
            motion_prompt (str): Text describing desired motion/camera movement
            num_frames (int): Number of frames (default: 97, ideally k*8+1)
            fps (int): Frames per second (default: 24)
            height (int): Output height (default: 480)
            width (int): Output width (default: 832)
            negative_prompt (str): Negative prompt (optional)
            seed (int | None): Random seed

        Returns:
            video_base64 (str): Base64-encoded MP4 video
            model_id (str): Model identifier
            duration_seconds (float): Video duration
            inference_time_ms (int): Wall-clock inference time
            gpu_cost_usd (float): Estimated GPU cost
        """
        import tempfile

        import torch
        from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
        from diffusers.utils import load_video
        from PIL import Image

        # Decode input image
        img_bytes = base64.b64decode(request["image_base64"])
        input_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        motion_prompt = request.get("motion_prompt", "")
        negative_prompt = request.get(
            "negative_prompt",
            "worst quality, inconsistent motion, blurry, jittery, distorted",
        )
        num_frames = int(request.get("num_frames", 97))
        fps = int(request.get("fps", 24))
        expected_height = int(request.get("height", 480))
        expected_width = int(request.get("width", 832))
        seed = request.get("seed", None)

        # Snap num_frames to nearest k*8+1
        if (num_frames - 1) % 8 != 0:
            num_frames = ((num_frames // 8) * 8) + 1

        generator = torch.Generator().manual_seed(seed) if seed is not None else torch.Generator().manual_seed(0)

        # Compress image via video codec as model was trained on videos
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp_img_path = tmp.name
        self.export_to_video([input_image], tmp_img_path, fps=1)
        image_as_video = load_video(tmp_img_path)
        condition = LTXVideoCondition(video=image_as_video, frame_index=0)

        # Compute downscaled resolution (2/3 scale, must be divisible by vae ratio)
        vae_ratio = self.pipe.vae_spatial_compression_ratio
        downscale = 2 / 3
        dh = int(expected_height * downscale)
        dw = int(expected_width * downscale)
        dh = dh - (dh % vae_ratio)
        dw = dw - (dw % vae_ratio)

        start = time.perf_counter()

        # Stage 1: generate at lower resolution (7 steps)
        latents = self.pipe(
            conditions=[condition],
            prompt=motion_prompt,
            negative_prompt=negative_prompt,
            width=dw,
            height=dh,
            num_frames=num_frames,
            num_inference_steps=7,
            guidance_scale=1.0,
            decode_timestep=0.05,
            decode_noise_scale=0.025,
            generator=generator,
            output_type="latent",
        ).frames

        # Stage 2: upscale (2x)
        upscaled_latents = self.pipe_upsample(
            latents=latents,
            output_type="latent",
        ).frames

        # Stage 3: denoise at full resolution (4 effective steps)
        uh, uw = dh * 2, dw * 2
        video_frames = self.pipe(
            conditions=[condition],
            prompt=motion_prompt,
            negative_prompt=negative_prompt,
            width=uw,
            height=uh,
            num_frames=num_frames,
            denoise_strength=0.3,
            num_inference_steps=10,
            guidance_scale=1.0,
            latents=upscaled_latents,
            decode_timestep=0.05,
            decode_noise_scale=0.025,
            image_cond_noise_scale=0.025,
            generator=generator,
            output_type="pil",
        ).frames[0]

        elapsed_ms = int((time.perf_counter() - start) * 1000)

        # Stage 4: downscale to expected resolution
        video_frames = [frame.resize((expected_width, expected_height)) for frame in video_frames]

        # Export to MP4 then base64
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            out_path = tmp.name
        self.export_to_video(video_frames, out_path, fps=fps)

        with open(out_path, "rb") as f:
            video_b64 = base64.b64encode(f.read()).decode("utf-8")

        duration = num_frames / fps
        gpu_cost = round((elapsed_ms / 1000) * GPU_COST_PER_SECOND, 6)

        return {
            "video_base64": video_b64,
            "model_id": MODEL_ID,
            "num_frames": num_frames,
            "fps": fps,
            "duration_seconds": round(duration, 2),
            "height": expected_height,
            "width": expected_width,
            "seed": seed,
            "inference_time_ms": elapsed_ms,
            "gpu_cost_usd": gpu_cost,
        }
