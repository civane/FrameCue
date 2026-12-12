#!/usr/bin/env python3
"""Independent frozen image editor for the seven-clip anchor comparison."""
import argparse
import os
from pathlib import Path


MODEL_ID = "timbrooks/instruct-pix2pix"
REVISION = "31519b5cb02a7fd89b906d88731cd4d6a7bbf88d"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "weights/instruct-pix2pix"
# The same default safetensors variant used previously by from_pretrained.
MODEL_FILES = (
    "model_index.json", "feature_extractor/preprocessor_config.json",
    "scheduler/scheduler_config.json", "tokenizer/merges.txt", "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json", "tokenizer/vocab.json",
    "text_encoder/config.json", "text_encoder/model.safetensors",
    "safety_checker/config.json", "safety_checker/model.safetensors",
    "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
)


def download_editor(directory):
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_ID, revision=REVISION, local_dir=directory,
                      allow_patterns=list(MODEL_FILES), max_workers=2)
    for filename in MODEL_FILES:
        path = directory / filename
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing InstructPix2Pix component: {path}")
    print(f"{MODEL_ID}@{REVISION} ready in {directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompt", default="Redraw this frame in Studio Ghibli animation style with clean outlines and flat shading.")
    args = parser.parse_args()
    import torch
    from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionInstructPix2PixPipeline
    from PIL import Image, PngImagePlugin

    local = os.environ.get("NO_LORA_EDITOR_DIR")
    directory = Path(local) if local else DEFAULT_MODEL_DIR
    if not local:
        download_editor(directory)
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        str(directory), local_files_only=True, use_safetensors=True, torch_dtype=torch.float16
    ).to("cuda")
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    prompt = args.prompt
    with Image.open(args.source) as src:
        image = src.convert("RGB").resize((832, 480), Image.Resampling.LANCZOS)
    result = pipe(prompt=prompt, image=image, num_inference_steps=30, guidance_scale=7.5,
                  image_guidance_scale=1.5, generator=torch.Generator(device="cuda").manual_seed(42))
    if result.nsfw_content_detected and any(result.nsfw_content_detected):
        raise ValueError("No usable anchor returned for this input.")
    info = PngImagePlugin.PngInfo()
    for key, value in dict(model=MODEL_ID, revision=REVISION, prompt=prompt, seed="42",
                           steps="30", guidance="7.5", image_guidance="1.5").items():
        info.add_text(key, value)
    result.images[0].save(args.output, pnginfo=info)


if __name__ == "__main__":
    main()
