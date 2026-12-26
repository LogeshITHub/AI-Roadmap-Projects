"""Project 07 (Part 2) - Real text-to-image generation with Hugging Face diffusers
===============================================================================
OPTIONAL project: needs internet, ~4 GB disk and ideally a GPU.
If you do not have a GPU or the download fails, skip it - the from-scratch
diffusion demo already teaches the core concepts.

Covers: StableDiffusionPipeline, prompt -> image, negative prompt,
num_inference_steps, guidance_scale (classifier-free guidance), seed.

Install:
  pip install diffusers transformers accelerate pillow torch

Run:
  python hf_image_generation.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"

# A small, fast model (prefer a GPU). If this fails, try "runwayml/stable-diffusion-v1-5"
MODEL_ID = "stabilityai/sd-turbo"


def main():
    try:
        import torch
        from diffusers import StableDiffusionPipeline
    except ImportError:
        print("Missing packages. Install with:")
        print("  pip install diffusers transformers accelerate pillow torch")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading {MODEL_ID} on {device} ... (first run downloads several GB)")

    try:
        pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype)
        pipe = pipe.to(device)
    except Exception as exc:
        print("Could not load the model:", exc)
        print("Check internet connection / model access on huggingface.co, or skip this part.")
        return

    prompt = "a futuristic city at sunset, digital art, highly detailed"
    negative_prompt = "blurry, low quality, distorted"

    generator = torch.Generator(device=device).manual_seed(42)
    # sd-turbo works with 1-4 steps; normal SD models need ~25-50 steps
    num_steps = 4 if "turbo" in MODEL_ID else 25
    guidance = 0.0 if "turbo" in MODEL_ID else 7.5

    print(f"prompt: {prompt}")
    print(f"steps={num_steps}, guidance_scale={guidance}")
    image = pipe(
        prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_steps,
        guidance_scale=guidance,
        generator=generator,
    ).images[0]

    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "generated_image.png"
    image.save(out)
    print("saved image:", out)
    print("\nTry: change the prompt, seed, steps and guidance_scale and compare results.")
    print("Note: guidance_scale (CFG) is the same 'classifier-free guidance' idea in real diffusion models.")


if __name__ == "__main__":
    main()
