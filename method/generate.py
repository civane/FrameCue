"""Render the 41-frame dance plan with frozen Wan2.2 and local reference PNGs."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
DEFAULT_PLAN = ROOT / "plans/dance_ghibli_41f_reproduction.json"


def load_segments(plan, references, style):
    styles = json.loads((ROOT / "prompts/styles.json").read_text())
    if style is not None and style not in styles:
        raise ValueError(f"Unknown style {style}. Available: {', '.join(styles)}")
    if (plan["size"], plan["fps"], plan["initialization"]) != ([1280, 720], 16, "pure_noise"):
        raise ValueError("The baseline stitcher expects 1280x720, 16 fps, pure noise.")
    cursor, last = plan["range_inclusive"]
    segments = []
    for row in plan["segments"]:
        a, b = row["generate_from"], row["generate_to"]
        if min(a, b) != cursor or a == b or abs(a-b) % 4:
            raise ValueError(f"Invalid interval {a} to {b} after F{cursor}")
        cursor = max(a, b)
        files = [(references / name).resolve(strict=True) for name in row["endpoint_files"]]
        if len(files) != 2 or not all(path.is_file() for path in files):
            raise ValueError(f"Expected two reference images for {a} to {b}")
        prompt = row["wan_prompt"]
        if style is not None:
            if not prompt.startswith(styles["Ghibli"]):
                raise ValueError("--style expects the original Ghibli plan")
            prompt = styles[style] + prompt[len(styles["Ghibli"]):]
        segments.append((a, b, files, prompt))
    if not segments or cursor != last:
        raise ValueError("Segments do not cover the requested frame range")
    return segments


def render_segment(segment, plan, checkpoint, work):
    import torch
    from wan import wan22_edit
    from endpoint import EndpointVideo, MappedT5, encode_text_once
    from wan.utils.utils import cache_video

    a, b, refs, prompt = segment
    length = abs(a - b)
    work.mkdir()
    for slot, path in zip((0, length), refs):
        (work / f"ref_f{slot:02d}.png").symlink_to(path)
    with torch.inference_mode(), patch.object(wan22_edit, "T5EncoderModel", MappedT5), patch.object(EndpointVideo, "encode_text", encode_text_once):
        model = EndpointVideo(checkpoint, 0, preload_experts=False)
        model.reference_dir = work
        model.endpoint_source = "ref"
        model.reference_frames = (0, length)
        if model.config.sample_steps != plan["denoising_steps_per_segment"]:
            raise ValueError("Plan and Wan sampling step counts differ")
        # EndpointVideo.encode_source reads the two reference PNGs directly.
        video = model.generate(prompt, None, size=tuple(plan["size"]), frame_num=length+1,
                               seed=plan["seed_per_segment"], first_frame_only=True, init_video=None)
        if tuple(video.shape) != (3, length+1, 720, 1280) or not torch.isfinite(video).all():
            raise ValueError(f"Invalid generated frames for {a} to {b}")
        path = work / "part.mp4"
        if not cache_video(video[None], save_file=str(path), fps=plan["fps"]):
            raise RuntimeError(f"Video encoding failed for {a} to {b}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--refs", type=Path, required=True, help="Directory of local endpoint images")
    parser.add_argument("--style", help="Optional style from prompts/styles.json; supply matching endpoint images")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--segment", type=int, help="Render just this 1-based interval in playback order")
    parser.add_argument("--check", action="store_true", help="Check the plan and input files without loading CUDA")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    segments = load_segments(plan, args.refs, args.style)
    if args.segment is not None:
        if not 1 <= args.segment <= len(segments):
            parser.error("--segment is outside the plan")
        segments = [segments[args.segment - 1]]
    for a, b, refs, prompt in segments:
        print(f"F{a:02d} -> F{b:02d} | {refs[0].name}, {refs[1].name} | {prompt}", flush=True)
    if args.check:
        return
    if args.output is None or args.checkpoint is None:
        parser.error("Rendering requires --checkpoint and --output")
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    from download_weights import validate_checkpoint
    from stitch import encode, join, read
    validate_checkpoint(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        work = Path(temporary)
        full = None
        for index, segment in enumerate(segments):
            a, b = segment[:2]
            path = render_segment(segment, plan, args.checkpoint, work / f"segment_{index}")
            frames = read(path, abs(a-b)+1)
            if a > b:
                frames = frames[::-1]
            full = frames if full is None else join(full, frames)
        encoded = work / "output.mp4"
        expected = 1 + sum(abs(a-b) for a,b,_,_ in segments)
        encode(encoded, full, expected)
        os.link(encoded, args.output)


if __name__ == "__main__":
    main()
