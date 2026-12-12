"""Paired F0-only prompt controls for the archived dance-twirl Anime P1 pilot."""

import argparse
import fcntl
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare import STYLE, load, save, sha

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
ANCHOR_SHA = "32bbe8b483497c8dcaf4eccb757bda6a503bcb41684a345d938bf1bd6fb607f1"


def prompts():
    actions = {
        "ground": "She keeps at least one foot on the ground throughout the turn.",
        "jump": "She jumps, with both feet off the ground during the turn.",
    }
    static = "The camera stays still."
    pan = "The camera pans slowly to the left."
    detail = ("Pink-and-white ribbons cross on the back of her dark blue dress. "
              "A dark wooden planter filled with tall green grass stands beside a white wall.")
    cases = {}
    for action, sentence in actions.items():
        for direction in ("left", "right"):
            base = f"A dancer turns in place. {sentence} Her face turns first toward screen {direction}."
            cases[f"{action}-{direction}-static"] = f"{base} {static} {STYLE}"
            if (action, direction) == ("ground", "left"):
                cases["ground-left-pan"] = f"{base} {pan} {STYLE}"
                cases["ground-left-pan-detail"] = f"{base} {pan} {detail} {STYLE}"
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "run"))
    p.add_argument("--anchor", required=True, type=Path)
    cases = prompts()
    p.add_argument("--cases", choices=list(cases), nargs="+", default=list(cases))
    p.add_argument("--out", type=Path, default=Path("outputs/prompt-controls"))
    p.add_argument("--checkpoint", type=Path, default=REPO / "weights/Wan2.2-I2V-A14B")
    args = p.parse_args()
    anchor = args.anchor.resolve(strict=True)
    if sha(anchor) != ANCHOR_SHA:
        p.error("Expected the original dance-twirl Anime L1 F0 PNG (see README)")
    for name in args.cases:
        print(f"{name}: {cases[name]}", flush=True)
    if args.action == "check":
        return

    import torch
    from download_weights import validate_checkpoint
    from endpoint import EndpointVideo
    from media import read_frames
    from wan.utils.utils import cache_video

    checkpoint = args.checkpoint.resolve()
    validate_checkpoint(checkpoint)
    model = None
    for name in args.cases:
        spec = dict(prompt=cases[name], seed=42, frames=81, size=[832, 480], fps=16,
                    steps=40, cfg=5, reference_frames=[0], anchor_sha256=ANCHOR_SHA,
                    checkpoint=str(checkpoint), adapter=None, initialization="pure_noise")
        out = args.out / name
        out.mkdir(parents=True, exist_ok=True)
        video_path = out / "video.mp4"
        record_path = out / "run.json"
        with (out / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if video_path.exists():
                record = load(record_path)
                if record["spec"] != spec or sha(video_path) != record["sha256"]:
                    raise ValueError(f"Conflicting output in {out}. Choose a fresh --out.")
                continue
            with TemporaryDirectory(dir=out) as temp:
                work = Path(temp)
                ref = work / "ref_f00.png"
                ref.write_bytes(anchor.read_bytes())
                if sha(ref) != ANCHOR_SHA:
                    raise ValueError("Anchor changed during run")
                if model is None:
                    model = EndpointVideo(checkpoint, 0, preload_experts=False)
                    if model.config.sample_steps != spec["steps"]:
                        raise ValueError("Expected 40 denoising steps")
                model.reference_dir = work
                model.reference_frames = (0,)
                model.endpoint_source = "ref"
                video = model.generate(cases[name], None, (832, 480), 81, 42,
                                       first_frame_only=True, init_video=None)
                if video.shape != (3, 81, 480, 832) or not torch.isfinite(video).all():
                    raise ValueError(f"Invalid generated frames: {name}")
                tmp = work / "video.mp4"
                if not cache_video(video[None], save_file=str(tmp), fps=16):
                    raise RuntimeError(f"Cannot encode {name}")
                del video
                read_frames(tmp, 81, (832, 480))
                save(record_path, dict(spec=spec, sha256=sha(tmp)))
                tmp.replace(video_path)


if __name__ == "__main__":
    main()
